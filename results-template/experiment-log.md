# Experiment Log — one entry per run, including failed runs

Copy the template below for every run. Never delete a failed run's
entry. Numbers go in `results_template.csv` only after final test
evaluation (Week 10); this log records how each run was done.

## Template

- **Date:**
- **Experiment:** E1 / E2 / E3 / E3a / E3b / E4a / E4b
- **Model / loss (exact weights):**
- **Resolution / batch / epochs run / lr:**
- **Hardware:** (laptop CPU model / Colab T4 / Kaggle GPU)
- **Training time (min):**
- **Best val Dice:** (and epoch)
- **Weight file:** (e.g. `weights/E2_best.pth`)
- **History file:** (e.g. `results/E2/history.csv`)
- **Notes / problems:** (crashes, instability, changes made, why)
- **Test results:** (fill in Week 10 only — never before)

## Runs — CPU pilot, 2026-11-25 (test set evaluated early; see caveat in proposal Section 6A)

- **Date:** 2026-11-25
- **Experiment:** E1 (trained numbering; proposal/tracker E2) — U-Net + BCE+Dice
- **Model / loss (exact weights):** UNet / BCEDiceLoss
- **Resolution / batch / epochs run / lr:** 128x128 / 8 / 25 (max 25, early stop patience 8) / 1e-3 Adam, base width 16, seed 42
- **Hardware:** CPU-only VM (2 threads, channels_last)
- **Training time (min):** 19.8
- **Best val Dice:** 0.764 (epoch 19)
- **Weight file:** `weights/E1_best.pth` in breast-ultrasound-trained-model.zip
- **History file:** `results/E1/history.csv`
- **Notes / problems:** Baseline. No problems.
- **Test results (n=98, per-image mean):** Dice 0.740, IoU 0.644, Boundary F1 0.601, HD95 21.1 px; small Dice 0.726, medium 0.822, large 0.680. Normal-image FP rate 0.977 (n=133).

- **Date:** 2026-11-25
- **Experiment:** E2 (trained numbering; proposal/tracker E3) — Attention U-Net + BCE+Dice
- **Model / loss (exact weights):** AttentionUNet / BCEDiceLoss
- **Resolution / batch / epochs run / lr:** 128x128 / 8 / 25 (max 25, early stop patience 8) / 1e-3 Adam, base width 16, seed 42
- **Hardware:** CPU-only VM (2 threads, channels_last)
- **Training time (min):** 25.5
- **Best val Dice:** 0.750 (epoch 21)
- **Weight file:** `weights/E2_best.pth` in breast-ultrasound-trained-model.zip
- **History file:** `results/E2/history.csv`
- **Notes / problems:** Best model overall and on small lesions; small-lesion Boundary F1 0.858 vs 0.755 for E1.
- **Test results (n=98, per-image mean):** Dice 0.743, IoU 0.654, Boundary F1 0.629, HD95 18.4 px; small Dice 0.795, medium 0.766, large 0.673. Normal-image FP rate 0.955 (n=133).

- **Date:** 2026-11-25
- **Experiment:** E3 (trained numbering; proposal/tracker E4) — Attention U-Net + BCE+Dice+Boundary
- **Model / loss (exact weights):** AttentionUNet / BCEDiceBoundaryLoss
- **Resolution / batch / epochs run / lr:** 128x128 / 8 / 25 (max 25, early stop patience 8) / 1e-3 Adam, base width 16, seed 42
- **Hardware:** CPU-only VM (2 threads, channels_last)
- **Training time (min):** 25.0
- **Best val Dice:** 0.718 (epoch 21)
- **Weight file:** `weights/E3_best.pth` in breast-ultrasound-trained-model.zip
- **History file:** `results/E3/history.csv`
- **Notes / problems:** First run FAILED: boundary-loss distance-map sign inverted, val Dice frozen at 0.15. Sign fixed in losses_metrics.py (unit test: phi < 0 inside, > 0 outside), checkpoints deleted, retrained from scratch. Final run below is the retrained one. Boundary loss worse than E2 on every boundary metric — negative result, report honestly.
- **Test results (n=98, per-image mean):** Dice 0.734, IoU 0.636, Boundary F1 0.591, HD95 20.9 px; small Dice 0.711, medium 0.784, large 0.710. Normal-image FP rate 0.970 (n=133).

