"""Compare a trained CRNN and pretrained TrOCR on the same IAM test lines."""

import argparse
import csv
import time
from pathlib import Path

from iam_dataset import cer, load_iam_lines, split_samples, wer

TROCR_MODEL = "microsoft/trocr-base-handwritten"


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def run_predictions(samples, predict, name):
    predictions = []
    start = time.perf_counter()
    for index, (path, _) in enumerate(samples, 1):
        predictions.append(predict(path))
        if index % 100 == 0 or index == len(samples):
            print(f"{name}: {index}/{len(samples)} lines", flush=True)
    return predictions, time.perf_counter() - start


def predict_crnn(samples, checkpoint, device):
    import torch

    from train_crnn import CHARSET, CRNN, decode_greedy, load_image

    model = CRNN(len(CHARSET) + 1).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.eval()

    def predict(path):
        image = load_image(path).unsqueeze(0).to(device)
        with torch.inference_mode():
            indices = model(image).argmax(-1)[0].cpu().tolist()
        return decode_greedy(indices)

    return run_predictions(samples, predict, "CRNN")


def predict_trocr(samples, model_name, device):
    import torch
    from PIL import Image
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    processor = TrOCRProcessor.from_pretrained(model_name)
    model = VisionEncoderDecoderModel.from_pretrained(model_name).to(device)
    model.eval()

    def predict(path):
        with Image.open(path) as image:
            pixels = processor(images=image.convert("RGB"), return_tensors="pt").pixel_values
        with torch.inference_mode():
            ids = model.generate(pixels.to(device), max_new_tokens=128)
        return processor.batch_decode(ids.cpu(), skip_special_tokens=True)[0]

    return run_predictions(samples, predict, "TrOCR")


def write_results(output, samples, crnn_predictions, trocr_predictions):
    if len(samples) != len(crnn_predictions) or len(samples) != len(trocr_predictions):
        raise ValueError("Each test line must have one prediction from each model")
    with open(output, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "reference", "crnn", "trocr"])
        for (path, reference), crnn_text, trocr_text in zip(
            samples, crnn_predictions, trocr_predictions
        ):
            writer.writerow([str(path), reference, crnn_text, trocr_text])


def print_metrics(name, predictions, references, seconds):
    print(
        f"{name}: CER={cer(predictions, references):.2%}, "
        f"WER={wer(predictions, references):.2%}, "
        f"time={seconds:.1f}s ({seconds / len(references):.3f}s/line)"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iam-root", required=True)
    parser.add_argument("--checkpoint", default="crnn.pt", help="trained CRNN weights")
    parser.add_argument("--model", default=TROCR_MODEL, help="TrOCR model name or saved directory")
    parser.add_argument("--limit", type=positive_int, help="compare only the first N test lines")
    parser.add_argument("--output", default="comparison.csv", help="per-line results CSV")
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_file():
        parser.error(f"CRNN checkpoint not found: {checkpoint}")
    _, _, test = split_samples(load_iam_lines(args.iam_root))
    if args.limit is not None:
        test = test[:args.limit]
    if not test:
        parser.error("IAM test split is empty; provide a complete dataset")

    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Comparing {len(test)} test lines on {device}.")
    print("Pretrained TrOCR was fine-tuned on IAM; test overlap may bias its score.")
    crnn_predictions, crnn_seconds = predict_crnn(test, checkpoint, device)
    trocr_predictions, trocr_seconds = predict_trocr(test, args.model, device)
    references = [text for _, text in test]
    print_metrics("CRNN", crnn_predictions, references, crnn_seconds)
    print_metrics("TrOCR", trocr_predictions, references, trocr_seconds)
    write_results(args.output, test, crnn_predictions, trocr_predictions)
    print(f"Per-line results saved to {args.output}")


if __name__ == "__main__":
    main()
