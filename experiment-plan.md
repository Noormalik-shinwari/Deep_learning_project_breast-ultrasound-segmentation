# Experiment Plan — 3 Months (Weeks 1–12)

**Fixed protocol for every experiment** (change nothing between E1–E4
except the named variable): 647 lesion images, frozen duplicate-grouped
split (train 453 / val 96 / test 98, seed 42, `data-audit/splits.csv`),
128×128 pilot then 256×256 on GPU, batch 8, Adam lr 1e-3, ReduceLROnPlateau
(factor 0.5, patience 4), early stopping (patience 10), augmentation on
train only (horizontal flip + small rotation/translation/brightness —
identical geometric transform on image and mask), threshold 0.5, mean
per-image Dice / IoU / Boundary F1 (tol 2 px) / HD95. All runs logged in
`results-template/experiment-log.md`; numbers only in
`results-template/results_template.csv` once measured.

**Pre-registered primary outcomes** (decided before any training, so no
cherry-picking): **small-tertile Dice and HD95** on the frozen test set.
Secondary: overall Dice / IoU / Boundary F1 / HD95, medium- and
large-tertile Dice, benign vs malignant Dice, missed-lesion rate
(fraction of test lesions with Dice = 0, and with Dice < 0.5), and the
false-positive rate on the 133 normal images. A result counts as an
improvement only if it moves a pre-registered outcome; a 0.02 overall-Dice
gain with wide confidence intervals does not.

**Realistic expected ranges** (from the literature, not from our runs):
overall Dice 0.72–0.82, IoU 0.60–0.72, HD95 7–16 px; small-tertile Dice
0.55–0.70.

**Measured pilot results (2026-11-25, CPU, 128x128 — now in `results-template/results_template.csv` and the proposal Section 6A):** E1 U-Net Dice 0.741 / small 0.726; E2 Attention U-Net Dice 0.743 / small 0.795; E3 AttU-Net+boundary Dice 0.734 / small 0.711. Boundary loss did NOT help (H2 not supported). Note the numbering: these are E1–E3 in the code, E2–E4 in the proposal/tracker. Caveat: the test set was evaluated in this pilot, ahead of Week 10, so 256x256 runs on the same test set are no longer blind — say so in the thesis. Boundary loss: roughly +0.01–0.03 overall Dice, larger HD95
gain, concentrated in the small tertile. If boundary loss does nothing on
overall Dice but improves HD95 / small-lesion recall / specificity, that
is a finding — report it, do not hide it.

## Experiments

| ID | Architecture | Loss | Status in `code/` |
|---|---|---|---|
| E1 | U-Net | BCE + Dice (α 0.5 / β 0.5) | Implemented in `train.py` |
| E2 | Attention U-Net | BCE + Dice (α 0.5 / β 0.5) | Implemented in `train.py` |
| E3 | Attention U-Net | BCE + Dice + Boundary (α 0.4 / β 0.4 / γ 0.2) | Implemented in `train.py` |
| E3a/b | Attention U-Net | BCE + Dice + Boundary, γ sweep 0.01 / 0.1 / 1.0 (α, β rebalanced to sum to 1) | **Flags implemented 2026-11-26** — `train.py --gamma/--alpha/--beta` (see `code/RUN.md` §3); sweep runs not yet done |
| E4a | Attention U-Net | Focal Tversky | **Not implemented** — add `FocalTverskyLoss` to `losses_metrics.py` (Abraham & Khan 2019 [5]) |
| E4b | Attention U-Net | Dice + Hausdorff-distance loss | **Not implemented** — add HD loss to `losses_metrics.py` (Karimi & Salcudean 2020 [6]) |

Note: `train.py --exp` currently accepts only E1, E2, E3, at 128×128 by
default (`--img-size 256` for GPU runs), base width 16 by default
(`--base 32` for the full U-Net width). E4 is planned work in
Weeks 7–8, not finished code — do not claim it exists. `evaluate.py`
was added to `code/` on 2026-11-26 (the script that produced the
measured pilot numbers).

## Month 1 — Protocol, audit, baselines (Weeks 1–4)

- **Week 1 — Data audit (done, verify it).** Re-run `audit_dataset.py`
  on your own copy of BUSI (Hugging Face mirror `MedOtter/BUSI` or
  Kaggle) and confirm the counts in `data-audit/audit.json`: 780 total
  (437 / 210 / 133), 647 lesion images, lesion-area mean 9.44% / median
  5.76%. Read `data-audit/DATA_AUDIT.md`. Write the dataset section of
  the proposal from these numbers, not from the original paper's table.
- **Week 2 — Splits and size bins (done, freeze them).** Confirm
  `data-audit/splits.csv` (train 453 / val 96 / test 98) and the tertile
  cuts (small ≤ 3.17%, medium ≤ 10.39%). Write the pre-registration note:
  primary outcomes, size bins, and the rule "test set untouched until
  Week 10". Do not re-split, do not move images between splits.
- **Week 3 — CPU pilot.** Follow `code/RUN.md` Step 1. Run E1 for
  3 epochs, then E1/E2 for 25 epochs at 128×128 on CPU. Goal: prove the
  pipeline, measure minutes-per-epoch, and fix any environment problem
  now — not in Week 9. Record everything in the experiment log.
- **Week 4 — Baselines at 128×128.** Complete E1 and E2 (25 epochs,
  best checkpoint by val Dice). Compare val Dice E2 vs E1. Write the
  Methods section (architecture, loss, augmentation, split, metrics).
  Deliverable: `results/E1/history.csv`, `results/E2/history.csv`,
  best weights, log entries. No test-set numbers yet.

## Month 2 — Boundary loss and controls (Weeks 5–8)

- **Week 5 — E3 at 128×128.** Run Attention U-Net + BCE+Dice+Boundary
  (γ 0.2, the default in `train.py`). Compare val Dice and val HD95
  against E2. If E3 is unstable (loss exploding, empty predictions),
  lower γ to 0.05 and log the change — do not silently change the loss.
- **Week 6 — GPU runs at 256×256.** Move E1, E2, E3 to a free Colab /
  Kaggle GPU (`--img-size 256 --epochs 50`). Download weights and
  histories after every run; Colab sessions are deleted when they end.
  This is the resolution the thesis reports — the 128×128 runs are
  pilots, not results.
- **Week 7 — α / γ sweep (E3a/b).** Extend `train.py` with loss-weight
  flags and run the boundary weight sweep γ ∈ {0.01, 0.1, 1.0} at
  128×128 (GPU if available), selecting on **val** Dice/HD95 only.
  Pick one γ for the final comparison and record why; the other γ
  values stay in the log as evidence, not hidden.
- **Week 8 — Controls (E4a/b).** Implement Focal Tversky loss and a
  Hausdorff-distance loss in `losses_metrics.py`, wire them into
  `train.py`, and run both at 128×128 (256×256 on GPU if time allows).
  If either control cannot be implemented reliably in the time left,
  drop it openly and say so in the thesis — a missing control that is
  declared is better than a broken one that is hidden.

## Month 3 — Evaluation, analysis, writing (Weeks 9–12)

- **Week 9 — Failure analysis on validation.** Look at the worst val
  cases for E2 vs E3: missed small lesions, boundary leakage, images
  with annotation overlays. Save 6–10 example overlays (prediction vs
  ground truth) for the thesis figures. Decide the external check:
  Dataset B (163 images) if downloadable, otherwise report it as
  future work — do not invent external numbers.
- **Week 10 — Final test evaluation (once only).** Evaluate the best
  checkpoint of each experiment on the frozen test set (n = 98) with
  the evaluation procedure in `code/RUN.md`. Fill in
  `results-template/results_template.csv` — overall and per-tertile,
  per-class, plus params and CPU inference time per image. Run the
  133-normal false-positive check (`data-audit/normals_fp_check.csv`).
  **After this week, no more training changes based on test results.**
- **Week 11 — Statistics and writing.** Bootstrap confidence intervals
  for the small-tertile Dice (n ≈ 33 test lesions — expect wide
  intervals; report them, do not over-claim a 0.02 gain). Write Results
  and Discussion: E1 vs E2 (attention effect), E2 vs E3 (boundary
  effect), E4 controls, comparison with CFFormer (0.8623) and the
  deduplicated nnU-Net baseline (0.71–0.75) — comparing your
  deduplicated numbers only with deduplicated numbers.
- **Week 12 — Thesis completion.** Write Conclusion, limitations and
  reproducibility appendix (seed 42, split file, α/γ values, exact
  commands from `code/RUN.md`, hardware used). Re-check every number
  in the thesis against `results_template.csv` and the experiment log.
  Buffer week: if a GPU run failed, repeat it now — do not fabricate
  a replacement number.

## Risks and mitigations

- **Boundary loss does nothing on overall Dice** → pre-registered
  HD95 + small-tertile Dice + specificity are co-primary; report the
  null honestly (the literature already shows this pattern).
- **Small-tertile test n is tiny (~33)** → wide CIs; pool across
  folds only if a second split was pre-planned; never pool after
  seeing the result.
- **GPU quota runs out** → the 128×128 CPU results are the fallback
  thesis; say so explicitly, with the resolution stated next to
  every number.
- **A reviewer cites EAMSHA-UNet / UGB-SegNet as "already done"** →
  answer from `literature-review.md` §6: different backbone,
  different boundary formulation, no size stratification, no
  Kervadec ablation.
