# BUSI Data Audit — measured on the downloaded copy

Audit script: `code/audit_dataset.py` (reads the BUSI parquet mirror,
writes `data/manifest.csv`). Split script: `code/split_data.py`.
Both files in this folder are copies of the outputs of those scripts,
made on 25 November 2026. The training folder they came from
(`~/workspace/breast-ultrasound-segmentation/`) was only read, never
modified, while building this package.

**Note on paths:** the split summary in the training folder lives at
`splits/split_summary.json`, not `data/splits/split_summary.json`.
The copy here is the same file.

## Counts — verified by counting the files

| Class | Images | Masks present | Blank masks |
|---|---|---|---|
| Benign | 437 | 437 | 0 |
| Malignant | 210 | 210 | 0 |
| Normal | 133 | 133 | 133 (all blank) |
| **Total** | **780** | **780** | **133** |

Segmentation uses **647 lesion images** (437 + 210) only.

**Count correction:** the original dataset paper's Table 1 lists 487
benign images, which sums to 830, not 780 — an internal error in the
original paper. The corrected count (437) is used by Sulaiman et al.
(2024) and the Hugging Face mirror, and it is what our file count
confirms. Cite 437 and footnote the original-table error.

**Image–mask correspondence:** 0 size mismatches between images and
masks. Image sizes vary (most common sizes around 557×465 to 775×587);
all images are resized to a fixed resolution (128×128 pilot, 256×256
full runs) by `code/dataset.py`.

## Lesion-area distribution (647 lesion images, original resolution)

Lesion-area fraction = lesion pixels ÷ image pixels.

| Statistic | Value |
|---|---|
| Mean | 9.44% |
| Std | 9.88% |
| Median | 5.76% |
| 25th percentile | 2.24% |
| 75th percentile | 13.09% |
| Min | 0.28% |
| Max | 56.3% |

**Pre-defined size tertiles** (cut points computed from the full 647
before any training, and frozen for the whole thesis):

- Small: lesion fraction ≤ **3.17%**
- Medium: > 3.17% and ≤ **10.39%**
- Large: > **10.39%**

No paper found in the literature review reports this distribution for
BUSI — computing it is itself a small contribution of the thesis.

## Duplicates — why the split is duplicate-grouped

| Finding | Value |
|---|---|
| Exact duplicate rows (identical image bytes, SHA-256) | 2 |
| Near-duplicate pairs (perceptual hash Hamming distance ≤ 6) | 200 |
| Duplicate clusters (audit counting) | 137 |
| Images involved in duplicates | 304 of 780 (39%) |
| Duplicate groups in the split (union-find over exact + pHash ≤ 6, any class) | 606 groups in total, of which 142 contain more than one image |
| Multi-class groups (same lesion in both benign and malignant folders) | 6 |

Two counting methods give two numbers (137 clusters in the audit vs
142 multi-image groups in the split): the audit counts pHash clusters,
while the split script additionally merges exact-SHA matches and
cross-class pairs with union-find. Both agree on the substance — about
a fifth to two-fifths of BUSI is duplicated — and both are reported
here rather than reconciled by hand.

The 6 multi-class groups are direct evidence of the label leakage
reported by Pawłowska et al. (2023): e.g. `benign (433)` /
`malignant (145)` are the same lesion under two labels. These groups
were assigned whole to the **train** split, so the conflicting labels
never appear in validation or test.

**Consequence:** a random image-level split would put near-identical
images in both train and test and inflate Dice. The split below groups
duplicates, so no duplicate (or near-duplicate) crosses a split
boundary. Musah et al. (2025) show this honesty costs about 0.03–0.04
Dice — expect lower numbers than leaky papers, and say why.

## Frozen split (seed 42, target 70 / 15 / 15)

| Split | Images | Benign | Malignant | Small | Medium | Large |
|---|---|---|---|---|---|---|
| Train | 453 | 305 | 148 | 151 | 151 | 151 |
| Val | 96 | 66 | 30 | 32 | 33 | 31 |
| Test | 98 | 66 | 32 | 33 | 31 | 34 |
| **Total** | **647** | **437** | **210** | **216** | **215** | **216** |

The target was 453 / 97 / 97; the greedy per-stratum grouping landed
at 453 / 96 / 98 (±1 image) because whole duplicate groups cannot be
split. The file `splits.csv` in this folder is the frozen split — one
row per lesion image (`image_id, class, tertile, lesion_frac, split,
gid`). Do not re-split.

## Why normals are excluded from segmentation

The 133 normal images have no lesion, so their masks are entirely
blank. Including them in a mean Dice is meaningless (Dice is 1 for a
correct empty prediction, 0 or undefined otherwise, depending on the
implementation) and is one reason published BUSI Dice values diverge so
wildly. They are therefore excluded from training, validation and test
segmentation, and used only for a **false-positive check**: run the
trained model on the 133 normals (`normals_fp_check.csv` in this
folder) and report how many produce a non-empty predicted mask.
A model that segments well but fires on every normal image is not a
good model.
