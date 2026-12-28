# Literature Review — Small-Lesion Segmentation in Breast Ultrasound Images

**Scope:** 19 papers only — the papers listed in `references.md` /
`references.bib`, from the literature research report of 25 November 2026.
Reference numbers below are the numbers in `references.md`.
A warning that applies to the whole review: **BUSI Dice values are not
comparable across papers** unless the split, resolution, inclusion of normal
images, and Dice aggregation are identical. The same architecture reports
Dice 0.61–0.92 on BUSI depending on protocol. Only within-paper, same-split
comparisons are fair.

## 1. The BUSI dataset [1, 14, 15]

BUSI (Al-Dhabyani et al. 2020 [1]) contains 780 B-mode ultrasound images
from 600 women aged 25–75, collected in 2018 at Baheya Hospital, Cairo, on
GE LOGIQ E9 / E9 Agile scanners; average size about 500×500 px, no patient
IDs, and no official train/val/test split. The corrected class counts are
**437 benign, 210 malignant and 133 normal** (the original paper's Table 1
lists 487 benign, which sums to 830 — an internal error in the original).
Segmentation uses only the **647 lesion images**; the 133 normal images have
blank masks.

Pawłowska et al. (2023) [14] audited BUSI and found about 235 duplicated
images (~19%), 8 lesions appearing in both the benign and malignant folders,
about 70 axilla (non-breast) images, 295 images with overlaid annotations
(calipers, Doppler, text) intersecting the lesion, and at least 7 images with
a visible biopsy needle. Our own audit (see `data-audit/DATA_AUDIT.md`)
confirms the problem on the copy we downloaded: 2 exact duplicate rows,
200 near-duplicate pairs, 137 duplicate clusters, 304 images involved — and
6 duplicate groups that contain both benign and malignant images. Any study
that trains on raw BUSI with a random image-level split leaks duplicates
across train and test.

Musah et al. (2025) [15] quantify the cost of doing it honestly: with a
Residual Encoder U-Net in the nnU-Net framework, 5-fold Dice falls from
0.7514 on BUSI-Full to 0.7144–0.7211 on deduplicated versions, and a model
trained on BUSI scores only 0.4855 on the external BLU dataset. A thesis
that deduplicates honestly will therefore report lower numbers than the
leaky literature — and that is a feature of the design, not a failure.

## 2. U-Net and Attention U-Net [2, 3, 11, 12]

U-Net (Ronneberger et al. 2015 [2]) is the symmetric encoder–decoder with
skip connections that remains the backbone of almost every BUSI baseline,
including nnU-Net [9]. Attention U-Net (Oktay et al. 2018 [3]) adds
attention gates to the skip connections, learned from the decoder gating
signal, to suppress irrelevant background and highlight salient foreground
at "minimal computational overhead". It was evaluated on pancreas CT, not
ultrasound, and its gates improved recall (p = 0.005). The mechanism is
exactly the motivation for small lesions: a small lesion is a tiny
foreground signal in a noisy background, so a gate that suppresses
background should help — but on BUSI the evidence is mixed.

In the most useful same-protocol table found (CFFormer [13]), Attention
U-Net beats U-Net on BUSI by +2.9 Dice points (81.43 vs 78.51, IoU 72.69 vs
68.85, HD95 10.21 vs 18.48). In another protocol the same two models reverse
(FunKAN: Attention U-Net F1 70.22 vs U-Net 71.91), and a 2026 multi-task
study found adding attention gates changed Dice 0.810 → 0.813 (p = 0.50,
not significant). The attention benefit must therefore be **tested, not
assumed** — which is what experiments E1 vs E2 do.

Two BUSI-specific Attention U-Net papers show why a fixed protocol is
needed. Sulaiman et al. (2024) [11] report Dice **0.92** (accuracy 0.98,
precision 0.97, recall 0.90) with 4 attention gates — but give no IoU,
HD95, split or leakage discussion in the abstract, and no size
stratification. Anari et al. (2025) [12], with a heavier multi-encoder
attention model, report best Dice **0.6140** (IoU 0.5305) on the same
dataset. A 0.31 gap between two Attention U-Net-family papers on the same
data is protocol chaos, not a model difference. **Sulaiman's 0.92 is
flagged here as an outlier and is not a target for this thesis.**

## 3. Boundary-aware loss [4, 5, 6, 17, 18]

Conventional losses (binary cross-entropy, Dice) measure pixel agreement or
region overlap; they do not directly penalise contour error, so a model can
achieve acceptable overlap with an imprecise boundary — exactly the failure
that matters most for small lesions, where a 1-pixel error costs far more
Dice than on a large lesion.

Kervadec et al. (2019/2021) [4] formulate boundary loss as a non-symmetric
L2 distance between contours, rewritten as a regional integral of the
network softmax output against a precomputed signed distance map of the
ground-truth boundary. It is differentiable, cheap (the distance map is
computed once), and plugs into any architecture — but it **must be combined**
with a regional loss (Dice / generalised Dice / cross-entropy); alone it
admits trivial solutions. The weight α (constant or scheduled) matters and
is not prescribed for BUSI. On brain MRI (ISLES stroke, WMH white-matter
lesions, foreground up to 500× smaller than background), generalised Dice +
boundary loss improved Dice by up to 8% and Hausdorff distance by up to
10%, and "helped recovering small regions that were otherwise missed".
**Limitation:** it has never been tested on ultrasound, on BUSI, or on
breast lesions. Whether the gain transfers to BUSI's single, larger,
fuzzy-margined lesions is precisely the open question of this thesis.

Two other boundary losses are the controls for experiment E4. Karimi &
Salcudean (2020) [6] estimate Hausdorff distance directly as a loss and
report **18–45% HD reduction without degrading Dice** on prostate, liver
and pancreas (ultrasound, MRI, CT) — it optimises the very metric this
thesis reports (HD95), but it was not tested on BUSI and its estimators can
be unstable. Abraham & Khan (2019) [5] combine Focal Tversky loss with a
deeply supervised Attention U-Net: on BUS 2017 Dataset B, where lesions
cover only 4.84% of the image, Dice 0.804 vs 0.615 for Attention U-Net +
Dice loss — the closest existing precedent for a small-lesion loss with
Attention U-Net, but on Dataset B, not BUSI, with no boundary term and no
size-stratified reporting.

The closest recent BUSI papers use boundary supervision in a different
sense and must be distinguished. EAMSHA-UNet (Ma et al. 2026) [17] uses a
ResUNet backbone with Sobel edge guidance and progressive boundary
supervision (BUSI Dice 82.53%) — not Oktay gates, not Kervadec loss, no
size stratification. UGB-SegNet (Alam & Hsu 2026) [18] uses EfficientNet-B0
+ CBAM attention and a margin-upweighted boundary-aware composite loss
(BUSI Dice 81.30%, IoU 68.49%, HD95 15.63 px); its boundary ablation is
**+1.24 Dice points**, the best available prior estimate of the effect size
to expect from adding a boundary term. It is a **medRxiv preprint, not
peer-reviewed**, its attention is CBAM rather than Oktay gates, its
boundary term is not Kervadec's, and it reports no size bins. A boundary
supervision paper on BUSI cited in the research report (not in the
19-paper table) found Dice unchanged (0.7624 vs 0.7616, p = 0.27) but false
positives on normal images fell from 14/20 to 5/20 — a warning that
boundary supervision may improve specificity rather than Dice, which is
why this thesis pre-registers HD95, small-lesion Dice and the
false-positive rate as co-primary outcomes, not Dice alone.

## 4. Small lesions, class imbalance and size-stratified evaluation [5, 7, 16]

This is the thinnest part of the BUSI literature — and the gap. No paper
found reports the lesion-area distribution for BUSI, and no BUSI paper
found reports Dice by lesion-size bin. Our audit fills the first hole:
lesion-area fraction on the 647 lesion images has mean 9.44%, median
5.76%, minimum 0.28% and maximum 56.3% — a long tail of very small lesions
(see `data-audit/DATA_AUDIT.md`).

The model to copy for the evaluation design is XBusNet (Mallina & Shareef
2025) [16], the only breast-ultrasound segmentation paper found that
explicitly does size-stratified analysis and reports that the smallest
lesions show the largest gains (smallest bin 0–110 px). But it is on BLU
(256 scans), not BUSI, and it is a CLIP-ViT + U-Net vision–language model
far heavier than a laptop thesis. This thesis copies its **evaluation**,
not its model: pre-defined size tertiles, and Dice / IoU / HD95 /
detection recall reported per bin.

Byra et al. (2020) [7] motivate the same point from the size side: their
selective-kernel U-Net was designed for variation in breast mass size
(internal Dice 0.826 vs U-Net 0.778; benign 0.820, malignant 0.842), with a
Spearman correlation of 0.7 between performance and mass size, and an
external Dice drop to 0.646–0.780. Class imbalance adds a second axis:
benign:malignant is about 2:1 in the 647 images (437:210), and malignant
lesions are more irregular and typically harder — so results are also
reported separately by class, which most BUSI papers do not do.

## 5. Recent state of the art on BUSI [8, 9, 10, 13, 19]

Credible BUSI Dice for a well-tuned modern model in a **single** protocol
clusters at 0.78–0.86. The best credible result found is CFFormer (Li et
al. 2025) [13], a hybrid CNN–Transformer (BUSI Dice **0.8623**, IoU 0.7787,
HD95 7.48) — too heavy to reimplement here; it is the reference ceiling,
not a baseline to beat. TransUNet (Chen et al. 2021) [8] and nnU-Net
(Isensee et al. 2021) [9] are cited as context: transformers need
pretraining and GPU, and nnU-Net's 1000-epoch default is infeasible on a
laptop, though its self-configuring pipeline is the standard the fixed
protocol is modelled on. MedSAM (Ma et al. 2024) [10] is a promptable
foundation model (1.57M image–mask pairs, breast subset Dice ~0.88 in a
secondary review, not a BUSI-specific number); it needs a bounding-box
prompt, so it is not a fully automatic comparator, and fine-tuning it is
out of scope.

**Singh et al. (2025) [19], a ViT-conditioned diffusion framework claiming
BUSI Dice 0.96, is flagged as an outlier**: a 5-page submission to ISBI
2026, not peer-reviewed, with no code or split verification in the
abstract, and irreconcilable with deduplicated baselines (0.71–0.75 [15]).
It is cited here only so the proposal can show it was considered and
rejected as a target.

## 6. The research gap

**No paper found combines (a) Oktay Attention U-Net [3], (b) Kervadec
boundary loss [4], (c) on BUSI [1], (d) with lesion-size-stratified
evaluation for small lesions.** The closest papers — EAMSHA-UNet [17],
UGB-SegNet [18], the entropy-guided boundary paper noted in §3, and
Abraham & Khan [5] — differ in backbone, in boundary formulation, or in
dataset, and none reports size-stratified results on BUSI. The gap is
therefore real but narrow, and the contribution is methodological and
evaluative, not a new architecture.

**Thesis question.** *Does adding Kervadec boundary loss to a standard
Attention U-Net improve small-lesion segmentation on BUSI — measured not
by overall Dice alone, but by Dice / IoU / HD95 and missed-lesion rate
within lesion-size strata — under a deduplicated, leakage-free protocol,
and at what α, compared with Dice-only, Focal Tversky and Hausdorff-loss
controls?*

**Expected contribution.** (1) A leakage-free, duplicate-grouped BUSI
protocol with pre-defined size tertiles, published with the frozen split.
(2) A controlled ablation (same backbone, split, augmentation and seeds)
isolating the attention effect (E1 vs E2) and the boundary-loss effect
(E2 vs E3, α sweep), with Focal Tversky / Hausdorff controls (E4).
(3) The first size-stratified BUSI answer for this combination — including
a null result, if boundary loss helps HD95 / small-lesion recall but not
overall Dice. A negative result is a valid thesis result if it was
pre-registered; cherry-picking the split or α that gives 0.92 is not.

**Realistic expectations** (literature-derived, deduplicated, 647 lesions,
256×256, mean per-image Dice): overall Dice **0.72–0.82**, IoU 0.60–0.72,
HD95 7–16 px; small-lesion tertile Dice **0.55–0.70**. Boundary loss is
expected to add roughly +0.01–0.03 overall Dice (prior: +0.012 in [18];
up to +0.08 on brain lesions in [4], unlikely to replicate fully on BUSI)
and a larger HD95 gain, concentrated in the small tertile.
