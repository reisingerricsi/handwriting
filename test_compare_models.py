import contextlib
import csv
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from compare_models import main, print_metrics, run_predictions, write_results


class CompareModelsTests(unittest.TestCase):
    def test_predictions_and_csv_preserve_order_and_text(self):
        samples = [(Path("a.png"), 'hello, "world"'), (Path("b.png"), "second line")]
        with patch("compare_models.time.perf_counter", side_effect=[10.0, 12.0]):
            predictions, seconds = run_predictions(samples, lambda p: p.stem, "model")
        self.assertEqual(predictions, ["a", "b"])
        self.assertEqual(seconds, 2.0)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results.csv"
            write_results(output, samples, predictions, ["one", "two"])
            with output.open(encoding="utf-8-sig", newline="") as file:
                rows = list(csv.reader(file))
        self.assertEqual(rows[1], ["a.png", 'hello, "world"', "a", "one"])
        self.assertEqual(rows[2], ["b.png", "second line", "b", "two"])

    def test_mismatched_predictions_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                write_results(Path(directory) / "results.csv", [(Path("a.png"), "a")], [], ["a"])

    def test_metrics_use_aggregate_edit_distance(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            print_metrics("CRNN", ["a", "a"], ["a", "abc"], 2.0)
        self.assertIn("CER=50.00%", output.getvalue())
        self.assertIn("WER=50.00%", output.getvalue())
        self.assertIn("1.000s/line", output.getvalue())

    def test_cli_compares_same_limited_test_lines(self):
        samples = [(Path("a.png"), "first"), (Path("b.png"), "second")]
        fake_torch = SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: False), device=lambda name: name
        )
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "crnn.pt"
            checkpoint.touch()
            output = Path(directory) / "results.csv"
            argv = [
                "compare_models.py", "--iam-root", directory, "--checkpoint", str(checkpoint),
                "--limit", "1", "--output", str(output),
            ]
            with patch.object(sys, "argv", argv), \
                 patch.dict(sys.modules, {"torch": fake_torch}), \
                 patch("compare_models.load_iam_lines", return_value=samples), \
                 patch("compare_models.split_samples", return_value=([], [], samples)), \
                 patch("compare_models.predict_crnn", return_value=(["first"], 1.0)) as crnn, \
                 patch("compare_models.predict_trocr", return_value=(["second"], 2.0)) as trocr, \
                 contextlib.redirect_stdout(io.StringIO()):
                main()
            self.assertEqual(crnn.call_args.args[0], samples[:1])
            self.assertEqual(trocr.call_args.args[0], samples[:1])
            with output.open(encoding="utf-8-sig", newline="") as file:
                self.assertEqual(list(csv.reader(file))[1], ["a.png", "first", "first", "second"])


if __name__ == "__main__":
    unittest.main()
