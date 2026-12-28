# Breast Ultrasound Segmentation — 3-Month Research Package

**Topic:** Deep Learning-Based Small-Lesion Segmentation in Breast Ultrasound Images
Using Attention U-Net and Boundary-Aware Loss (BUSI dataset, PyTorch)

**Status — read this first:** this package contains the proposal's supporting
files (literature review, references, audited dataset numbers, frozen splits,
training code, experiment plan, results templates). **It does NOT contain
training results.** A training run is still in progress in a separate folder
(`~/workspace/breast-ultrasound-segmentation/`); no model has finished training
yet, so no Dice / IoU / HD95 numbers are reported anywhere in this package.
Results will be added to `results-template/` only once they are actually
measured. Do not quote any result from this package — there are none yet.

The proposal document itself (`.docx`) is built separately and is **not** in
this package.

## What is in this package

| File / folder | What it is |
|---|---|
| `literature-review.md` | Themed literature review (BUSI, U-Net / Attention U-Net, boundary loss, small lesions, recent SOTA) + the research-gap statement. Built only from the 19 papers in `references.md`. |
| `references.bib` | BibTeX for all 19 papers. Import into your proposal / thesis. |
| `references.md` | Numbered reference list (same 19), with DOI / arXiv link and a 1-line note on what each paper is used for. Links only — no PDFs downloaded. |
| `experiment-plan.md` | Week-by-week 3-month plan (Weeks 1–12), experiments E1–E4, pre-registered outcomes, realistic expected ranges. |
| `ethics-and-limitations.md` | Ethics, limitations, and the reproducibility checklist. |
| `data-audit/` | Real audited BUSI numbers: `audit.json`, `split_summary.json`, `splits.csv` (frozen split, 647 lesion images), `normals_fp_check.csv` (133 normals), plus `DATA_AUDIT.md` explaining them. |
| `code/` | Copies of the 6 training scripts (`models.py`, `losses_metrics.py`, `dataset.py`, `train.py`, `audit_dataset.py`, `split_data.py`), `requirements.txt`, and `RUN.md` with the exact commands. |
| `results-template/` | `results_template.csv` (empty — fill in only with measured numbers) and `experiment-log.md` (one log entry per run). |

## Key facts (all measured, not assumed)

- BUSI: **780 images — 437 benign, 210 malignant, 133 normal.** The original
  dataset paper's Table 1 lists 487 benign (which sums to 830); 437 is the
  corrected count, confirmed by counting the files in our own audit.
- Segmentation uses **647 lesion images** only. The 133 normal images have
  blank masks and are excluded from training; they are kept only for a
  false-positive check (see `data-audit/DATA_AUDIT.md`).
- Lesion-area fraction: mean **9.44%**, median **5.76%**, min 0.28%, max 56.3%.
  Size tertiles (pre-defined before training): small ≤ **3.17%**,
  medium ≤ **10.39%**, large > 10.39% of image area.
- Duplicates: 2 exact duplicate rows, 200 near-duplicate pairs (pHash ≤ 6),
  137 duplicate clusters, 304 images involved. Splits are duplicate-grouped,
  so no duplicate crosses train / val / test.
- Frozen split (seed 42): train **453** / val **96** / test **98** lesion
  images. The test set must stay untouched until final evaluation.
- Realistic expectations (from the literature, not from our runs):
  overall Dice **0.72–0.82**, IoU 0.60–0.72, HD95 7–16 px;
  small-lesion Dice **0.55–0.70**. Do **not** target Dice 0.92 (Sulaiman et
  al. 2024) or 0.96 (Singh et al. 2025) — both are flagged as outliers in
  `literature-review.md`.

## How to run the training — 3 steps

### Step 1 — Local CPU pilot (small, fast, proves the pipeline works)

```bash
cd breast-ultrasound-3month-package/code
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python train.py --exp E1 --epochs 3 --img-size 128 --batch 8
```

This runs U-Net + BCE+Dice for 3 epochs on CPU. If it finishes and writes
`results/E1/history.csv`, the pipeline works. Then run the real pilot:

```bash
python train.py --exp E1 --epochs 25
python train.py --exp E2 --epochs 25
python train.py --exp E3 --epochs 25
```

Note: `train.py` currently implements **E1–E3 only**. E4 (Focal Tversky /
Hausdorff controls) and the boundary-loss α-sweep are planned in
`experiment-plan.md` but are **not yet implemented** — see `code/RUN.md`.

### Step 2 — Free cloud GPU (for the 256×256 runs)

CPU training at 256×256 is very slow. For the full-size runs, use Google
Colab (free T4 GPU) or Kaggle (free GPU, 30 h/week):

1. Upload this `code/` folder and the `data-audit/splits.csv` file to Colab /
   Kaggle, plus the BUSI images/masks (download BUSI from the Hugging Face
   mirror `MedOtter/BUSI` or Kaggle — see `data-audit/DATA_AUDIT.md`).
2. In Colab: Runtime → Change runtime type → GPU (T4).
3. Run the same commands as Step 1, adding `--img-size 256`:
   `python train.py --exp E2 --epochs 50 --img-size 256 --batch 8`
4. Download the `weights/*_best.pth` files and `results/*/history.csv`
   after each run — Colab sessions are deleted when they end.

### Step 3 — Evaluate on the frozen test set and record results

There is **no evaluation script in `code/` yet** — this is a known gap (see
`code/RUN.md` for a short sketch using `losses_metrics.all_metrics`).
When you evaluate, use only the best checkpoint per experiment, the frozen
test split (`data-audit/splits.csv`, split = test, n = 98), and report
Dice / IoU / Boundary F1 / HD95 overall **and** per size tertile.
Write the numbers into `results-template/results_template.csv` and one entry
per run in `results-template/experiment-log.md`. Never edit the test split,
never re-tune on the test set, and never copy a number from a paper into
that file.

## Folder map

```text
breast-ultrasound-3month-package/
├── README.md                    (this file)
├── literature-review.md
├── references.bib
├── references.md
├── experiment-plan.md
├── ethics-and-limitations.md
├── data-audit/
│   ├── DATA_AUDIT.md
│   ├── audit.json               (measured audit)
│   ├── split_summary.json       (measured split summary)
│   ├── splits.csv               (frozen split, 647 rows)
│   └── normals_fp_check.csv     (133 normal images)
├── code/
│   ├── RUN.md
│   ├── requirements.txt
│   ├── models.py                (U-Net, Attention U-Net)
│   ├── losses_metrics.py        (BCE, Dice, BCE+Dice+Boundary, metrics)
│   ├── dataset.py
│   ├── train.py                 (E1–E3 only)
│   ├── audit_dataset.py
│   └── split_data.py
└── results-template/
    ├── results_template.csv     (empty — measured numbers only)
    └── experiment-log.md        (one entry per run)
```

## Sources

- Literature: 19 papers listed in `references.md` / `references.bib`, taken
  from the research report of 25 Nov 2026. No other papers were used.
- Dataset numbers: measured by `code/audit_dataset.py` and
  `code/split_data.py` on the BUSI mirror (see `data-audit/DATA_AUDIT.md`).
- The training folder (`~/workspace/breast-ultrasound-segmentation/`) was
  only read, never modified, while building this package.
