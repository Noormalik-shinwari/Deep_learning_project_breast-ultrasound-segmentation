# Ethics and Limitations

## Ethics

- **No new patient data.** This study reuses BUSI, an existing public
  research dataset (Al-Dhabyani et al. 2020 [1]). No patient is contacted,
  no new images are collected, and no attempt is made to identify any
  individual from the images.
- **De-identification.** BUSI images contain no names or patient
  identifiers. Some images carry overlaid annotations (calipers, text,
  Doppler markings) from clinical acquisition; these are treated as image
  artefacts, never as identifying information, and are not used to infer
  anything about a patient.
- **No clinical claim.** The model is a research prototype. It is not a
  diagnostic device, not clinically validated, and must never be presented
  as a replacement for professional medical assessment. Every document in
  this package states this; the thesis must state it too.
- **Honest reporting.** All results are reported as measured, including
  null results and external-validation drops. Splits, seeds, loss weights
  and failed runs are documented in the experiment log. Fabricating,
  cherry-picking or copying a number from a paper into the results file
  is research misconduct.
- **Dataset licence and attribution.** Follow the access and usage terms
  of the BUSI source you download from (Hugging Face mirror
  `MedOtter/BUSI` or Kaggle) and cite Al-Dhabyani et al. (2020) [1] and
  the audit letter Pawłowska et al. (2023) [14] wherever the dataset is
  described.

## Limitations

- **Small dataset.** 647 lesion images is small for deep learning; the
  test set has only 98 images (~33 per size tertile), so small-tertile
  estimates have wide confidence intervals.
- **Single centre, single scanner family.** All BUSI images come from one
  hospital in Cairo on GE LOGIQ E9 scanners. Results do not establish
  generalisation to other hospitals, scanners or populations; the
  external check (Dataset B) is a spot-check, not proof.
- **Annotation quality.** Ground-truth masks are freehand annotations
  with uncertainty, especially at indistinct lesion boundaries; about
  295 images carry annotation overlays intersecting the lesion, and at
  least 7 show a biopsy needle (Pawłowska et al. [14]). This noise caps
  the achievable Dice.
- **Duplicates and label leakage.** About 19% of images are duplicates
  and 6 duplicate groups in our audit contain both benign and malignant
  images of the same lesion. The duplicate-grouped split prevents
  leakage, but the label noise itself remains in the training data.
- **No patient-level split.** BUSI has no patient IDs, so grouping is by
  duplicate image, not by patient. If the same patient contributed
  several non-duplicate images, they could still fall in different
  splits; this is documented, not solved.
- **Compute.** Training is CPU-first with occasional free cloud GPU.
  Resolution is capped at 256×256, epochs at 50, and no transformer,
  diffusion or foundation-model fine-tuning is attempted. A null or
  small boundary-loss effect may reflect limited tuning, not absence
  of an effect.
- **Metric limits.** Dice is size-sensitive and hides small-lesion
  failure; HD95 is sensitive to a single bad boundary pixel. That is
  why both are reported, per tertile, with missed-lesion rate.

## Reproducibility checklist

- [ ] Random seed fixed: **42** everywhere (`train.py`, `split_data.py`,
      `dataset.py` augmentation). Record any run that used another seed.
- [ ] Split frozen: `data-audit/splits.csv` (train 453 / val 96 /
      test 98). No image moved between splits after Week 2.
- [ ] Test set untouched until Week 10 final evaluation; no model
      selection or hyperparameter tuning on test.
- [ ] Size tertiles pre-defined before training: small ≤ 3.17%,
      medium ≤ 10.39%, large > 10.39% lesion-area fraction.
- [ ] Every run logged in `results-template/experiment-log.md` with
      experiment ID, loss weights, resolution, epochs, hardware,
      best val Dice, and weight-file name.
- [ ] Results in `results-template/results_template.csv` contain only
      measured numbers, with the split and resolution named next to
      each row.
- [ ] Code version recorded: the 6 `.py` files in `code/` are copies
      of the training-folder code as of 25 Nov 2026; any change made
      during the 3 months is noted in the log with the date.
- [ ] Hardware recorded per run (laptop CPU model / Colab T4 /
      Kaggle GPU) and training time in minutes.
- [ ] Failed runs kept in the log (including the reason), not deleted.
