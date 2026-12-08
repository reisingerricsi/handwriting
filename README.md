# Handwriting recognition

Line-level handwriting recognition with neural networks, trained on the
[IAM Handwriting Database](https://fki.tic.unibe.ch/databases/iam-handwriting-database)
(free registration required).

Magyar nyelvű projektbemutató: [DOKUMENTACIO.md](DOKUMENTACIO.md).

## Setup

```bash
pip install -r requirements.txt
```

Download IAM `lines.tgz` and `ascii.tgz` and extract so you have:

```
<iam_root>/ascii/lines.txt
<iam_root>/lines/a01/a01-000u/a01-000u-00.png
```

Splits are made by form (80% train, 10% validation, 10% test, seed 42), so no page appears in two splits.

## Scripts

| Script | Purpose |
|---|---|
| `recognize.py` | TrOCR inference; `--lines` splits multi-line pages |
| `train_crnn.py` | Train a CNN + BiLSTM + CTC model from scratch |
| `predict_crnn.py` | Run a trained CRNN checkpoint on one image |
| `finetune_trocr.py` | Train TrOCR from scratch on IAM, or fine-tune pretrained weights |
| `compare_models.py` | Compare a CRNN checkpoint and TrOCR on the same IAM test lines |

```bash
python train_crnn.py --iam-root /path/to/iam --epochs 50
python predict_crnn.py line.png --checkpoint crnn.pt

python finetune_trocr.py --iam-root /path/to/iam --epochs 50
python recognize.py line.png --model trocr-iam
```

On Windows, if the line images are in `C:\path\to\iam\lines`, use
`--iam-root "C:\path\to\iam"` for each training command. The same root
must contain `ascii\lines.txt`.

Both trainers initialize their neural-network weights randomly. TrOCR still
downloads the architecture configuration, tokenizer, and image processor from
`microsoft/trocr-base-handwritten`; these are not pretrained model weights.
To fine-tune the pretrained TrOCR weights instead, pass `--pretrained`,
`--epochs 3`, and `--lr 5e-6`.

Both trainers report validation/test character and word error rates (CER/WER).
A GPU is strongly recommended. Training TrOCR from scratch is computationally
expensive and may require tuning the batch size, learning rate, and epochs.
The best checkpoint is selected by validation CER.

## Compare models

```bash
python compare_models.py --iam-root /path/to/iam --checkpoint crnn.pt --limit 100
```

Omit `--limit` to compare the entire test split. Both models recognize the same
lines one at a time; the script prints aggregate CER and WER (lower is better)
and elapsed seconds per line, including image processing and decoding but not
model loading. Predictions and references are saved in `comparison.csv`;
`--output` changes the path. `--model` can select another TrOCR model or a
local checkpoint.

The default `microsoft/trocr-base-handwritten` was fine-tuned on IAM. Its
training data may overlap this repository's randomly selected test forms, so
the comparison is not necessarily an independent test of the pretrained model.
The CRNN test split is held out only if the checkpoint was trained using this
repository's default split and the same IAM dataset.

## Multi-line pages

```bash
python recognize.py page.png --lines
```

Lines are found by horizontal gaps between ink, so use straight, plain-paper pages.
