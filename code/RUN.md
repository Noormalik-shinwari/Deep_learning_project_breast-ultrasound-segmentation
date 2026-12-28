# RUN.md — how to run the code in this folder

**Code sync, 2026-11-26:** this folder now matches the training workspace
that produced the measured pilot results. Two fixes vs the 25 Nov copy:
(1) `losses_metrics.py:signed_distance_map` had the sign backwards
(`phi = EDT(m) - EDT(~m)`, positive inside the lesion) — the exact bug
that froze the first E3 run at val Dice 0.15; it is now
`phi = EDT(~m) - EDT(m)` (negative inside, positive outside, Kervadec).
Do not use the old copy for E3. (2) `train.py` now defaults to base
width 16, 2 threads + channels_last, and early-stopping patience 8 —
the settings the measured numbers were produced with (base 32 would
give ~8M params, not the ~2M in the results). `evaluate.py` and
`run_all.sh` are included (they already exist in the training folder).

These are the exact commands for the code as copied on 26 Nov 2026.
The code expects the training-folder layout: it reads
`../data/images`, `../data/masks`, `../splits/splits.csv` relative to
the project root. **This package does not contain the BUSI images**
(they are ~hundreds of MB and belong to the dataset mirror). To run
anything, either (a) copy this `code/` folder into the training
project root (`~/workspace/breast-ultrasound-segmentation/`), or
(b) recreate the layout: a project root containing `code/`,
`data/images/`, `data/masks/`, `data/manifest.csv` and
`splits/splits.csv` (the split files are in `../data-audit/`).

## 0. Environment

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python -c "import torch; print(torch.__version__)"
```

The versions in `requirements.txt` are the versions actually
installed in the training environment (Python 3.12, CPU torch).
System Python on this machine does **not** have torch — use the venv.
`torchvision` is not required: no file in `code/` imports it.

## 1. Audit the dataset (reproduces `../data-audit/audit.json`)

Needs `data/busi.parquet` — download BUSI from the Hugging Face
mirror `MedOtter/BUSI` (parquet) or Kaggle, and place it at
`data/busi.parquet` before running.

```bash
python code/audit_dataset.py
```

Writes `data/images/`, `data/masks/`, `data/manifest.csv` and prints
the counts and lesion-area statistics. Compare the output with
`../data-audit/audit.json` — the counts must match (780; 437 / 210 /
133; 647 lesion images).

## 2. Build the frozen split (reproduces `../data-audit/splits.csv`)

```bash
python code/split_data.py
```

Writes `splits/splits.csv` and `splits/split_summary.json`.
Grouping: union-find over exact SHA-256 matches + perceptual-hash
distance ≤ 6, across classes; multi-class groups go to train;
stratified by (class, size tertile), seed 42, target 70/15/15.
**Run this once.** If the output differs from the frozen
`../data-audit/splits.csv`, stop and find out why before training —
do not train on a different split and compare the numbers with the
frozen one.

## 3. Train — E1, E2, E3

Fixed protocol: seed 42, 128×128 default, base width 16, batch 8,
Adam lr 1e-3, ReduceLROnPlateau (factor 0.5, patience 4), early stopping
(patience 8). Best checkpoint by val Dice.

```bash
# CPU pilot — 3 epochs, proves the pipeline works
python code/train.py --exp E1 --epochs 3

# Full pilot runs at 128x128
python code/train.py --exp E1 --epochs 25
python code/train.py --exp E2 --epochs 25
python code/train.py --exp E3 --epochs 25

# Resume an interrupted run (per-epoch checkpoint is saved)
python code/train.py --exp E3 --epochs 25 --resume

# Boundary-weight sweep, E3a/b (Week 7; select on VAL Dice/HD95 only)
python code/train.py --exp E3 --epochs 25 --gamma 0.01 --alpha 0.495 --beta 0.495
python code/train.py --exp E3 --epochs 25 --gamma 0.1  --alpha 0.45  --beta 0.45
python code/train.py --exp E3 --epochs 25 --gamma 1.0  --alpha 0.0   --beta 0.0
# NOTE: the sweep overwrites weights/E3_best.pth — copy each run's best
# checkpoint aside (e.g. weights/E3_g0.1_best.pth) before the next gamma.

# GPU runs at 256x256 (Colab / Kaggle — see README Step 2)
python code/train.py --exp E1 --epochs 50 --img-size 256 --batch 8
python code/train.py --exp E2 --epochs 50 --img-size 256 --batch 8
python code/train.py --exp E3 --epochs 50 --img-size 256 --batch 8
```

Or run everything in order with `bash code/run_all.sh` (E1, E2, E3, then
evaluation; skips experiments that are already complete).

What each experiment is (`train.py --exp` accepts only these three):

| Exp | Model | Loss |
|---|---|---|
| E1 | U-Net (base 16) | BCE + Dice (0.5 / 0.5) |
| E2 | Attention U-Net (base 16) | BCE + Dice (0.5 / 0.5) |
| E3 | Attention U-Net (base 16) | BCE + Dice + Boundary (0.4 / 0.4 / 0.2; `--gamma` overrides) |

Outputs per run: `results/<EXP>/history.csv` (epoch, train loss,
val Dice, lr, seconds), `results/<EXP>/train_meta.json`, and
`weights/<EXP>_best.pth` / `weights/<EXP>_last.pth`.

## 4. Evaluate — test set, once (Week 10)

```bash
python code/evaluate.py --exps E1 E2 E3
```

Loads `weights/<EXP>_best.pth`, runs it on the frozen test split
(n = 98) at threshold 0.5, and reports Dice, IoU, Boundary F1 and HD95
overall, per size tertile and per class, plus the 133-normal
false-positive check. Writes `results/<EXP>/test_per_image.csv`,
`results/<EXP>/test_metrics.json`, `results/summary.json`, and overlay
figures in `figures/<EXP>_overlays.png` (worst / median / best cases).
Evaluate **once**, in Week 10, and write the numbers into
`../results-template/results_template.csv`. (The measured pilot numbers
already in that file came from this script.)

## 5. What is NOT implemented yet (planned, Weeks 7–8)

- **E4a Focal Tversky loss:** add a `FocalTverskyLoss` class to
  `losses_metrics.py` (Abraham & Khan 2019) and a `--exp E4a` branch.
- **E4b Hausdorff loss:** add an HD-loss class to
  `losses_metrics.py` (Karimi & Salcudean 2020) and a `--exp E4b` branch.
- The boundary-weight sweep flags (`--alpha/--beta/--gamma`) now exist
  in `train.py` (§3) — the sweep runs themselves are still to be done.

## 6. Files in this folder

| File | What it does |
|---|---|
| `models.py` | U-Net and Attention U-Net (base channels 32), `count_params` |
| `losses_metrics.py` | DiceLoss, BCEDiceLoss, BCEDiceBoundaryLoss (Kervadec signed-distance map), `dice_score`, `iou_score`, `boundary_f1` (tol 2 px), `hd95`, `all_metrics` |
| `dataset.py` | `BUSIDataset` — loads PNGs, resizes, train-only augmentation (identical transform on image + mask), optional signed distance map |
| `train.py` | Training loop for E1–E3, `--base` (default 16), `--alpha/--beta/--gamma` for the E3 sweep (see §3) |
| `evaluate.py` | Test-set evaluation for E1–E3 + normals false-positive check (see §4) |
| `run_all.sh` | Runs E1, E2, E3 then evaluation, skipping completed experiments |
| `bench.py` | CPU throughput benchmark (threads × memory format) behind the 2-thread + channels_last default |
| `audit_dataset.py` | Step 1 audit (see §1) |
| `split_data.py` | Step 2 duplicate-grouped split (see §2) |
| `requirements.txt` | Pinned versions from the working training environment |
