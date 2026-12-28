# References

19 papers, taken only from the literature research report of 25 November 2026.
Links only — no PDFs were downloaded. DOIs and arXiv identifiers are copied
verbatim from that report. Authors are given by family name, as in the report;
forenames were not in the report and must be checked against the publisher /
arXiv page before the thesis is submitted (the same applies to the missing
article number for Anari et al. 2025).

1. Al-Dhabyani, Gomaa, Khaled & Fahmy (2020). Dataset of breast ultrasound
   images. *Data in Brief*, 28, 104863.
   DOI: https://doi.org/10.1016/j.dib.2019.104863
   — **The dataset paper.** Source of BUSI (780 images; corrected counts 437
   benign / 210 malignant / 133 normal). Cite in Dataset and Methods.

2. Ronneberger, Fischer & Brox (2015). U-Net: Convolutional Networks for
   Biomedical Image Segmentation. MICCAI 2015, LNCS 9351, 234–241.
   DOI: https://doi.org/10.1007/978-3-319-24574-4_28
   — **Foundational architecture.** The U-Net baseline (E1). Cite in
   Background and Methods.

3. Oktay, Schlemper, Le Folgoc, Lee, Heinrich, Misawa, Mori, McDonagh,
   Hammerla, Kainz, Glocker & Rueckert (2018). Attention U-Net: Learning
   Where to Look for the Pancreas. MIDL 2018.
   arXiv: https://arxiv.org/abs/1804.03999
   — **Foundational architecture.** Attention gates used in E2/E3. Cite in
   Background and Methods.

4. Kervadec, Bouchtiba, Desrosiers, Granger, Dolz & Ben Ayed (2021).
   Boundary loss for highly unbalanced segmentation. *Medical Image
   Analysis*, 67, 101851. (Conference version: MIDL 2019, PMLR 102, 285–296.)
   DOI: https://doi.org/10.1016/j.media.2020.101851 —
   arXiv: https://arxiv.org/abs/1812.07032v3 — Code:
   https://github.com/LIVIAETS/surface-loss
   — **The boundary-loss method used in E3.** Cite in Background, Methods
   (loss definition, α schedule) and Discussion.

5. Abraham & Khan (2019). A Novel Focal Tversky loss function with improved
   Attention U-Net for lesion segmentation. IEEE ISBI 2019.
   arXiv: https://arxiv.org/abs/1810.07842
   — **Closest loss-for-small-lesions + Attention U-Net precedent** (Dataset
   B, Dice 0.804) and the Focal Tversky control for E4. Cite in Background
   and Methods.

6. Karimi & Salcudean (2020). Reducing the Hausdorff Distance in Medical
   Image Segmentation with Convolutional Neural Networks. *IEEE Transactions
   on Medical Imaging*, 39(2), 499–513.
   arXiv: https://arxiv.org/abs/1904.10030
   — **Hausdorff-distance loss** (18–45% HD reduction), the second E4
   control and the justification for reporting HD95. Cite in Background
   and Methods.

7. Byra, Jarosik, Szubert, Galperin, Ojeda-Fournier, Olson, O'Boyle,
   Comstock & Andre (2020). Breast mass segmentation in ultrasound with
   selective kernel U-Net. *Biomedical Signal Processing and Control*, 61,
   102027. DOI: https://doi.org/10.1016/j.bspc.2020.102027
   — **Size matters in breast ultrasound.** Internal Dice 0.826, external
   0.646–0.780; performance correlates with mass size. Cite in Background
   (small-lesion motivation) and Discussion (external validity).

8. Chen, Lu, Yu, Luo, Adeli, Wang, Lu, Yuille & Zhou (2021). TransUNet:
   Transformers Make Strong Encoders for Medical Image Segmentation.
   MICCAI 2021. arXiv: https://arxiv.org/abs/2102.04306v1
   — **Transformer baseline / context.** Shows what heavier models achieve;
   out of scope to reimplement on a laptop. Cite in Related Work only.

9. Isensee, Jaeger, Kohl, Petersen & Maier-Hein (2021). nnU-Net: a
   self-configuring method for deep learning-based biomedical image
   segmentation. *Nature Methods*, 18, 203–211.
   DOI: https://doi.org/10.1038/s41592-020-01008-z
   — **Strongest standard baseline in the field.** Its 1000-epoch default
   is infeasible here; cite as the method the fixed protocol is modelled
   on, not as a model to beat. Cite in Related Work and Methods.

10. Ma, He, Li, Han, You & Wang (2024). Segment anything in medical images.
    *Nature Communications*, 15, 654.
    DOI: https://doi.org/10.1038/s41467-024-44824-z
    — **Foundation-model context (MedSAM).** Promptable, not fully
    automatic, and not BUSI-specific. Cite in Related Work / Discussion
    only; do not claim to compare against it without a prompt protocol.

11. Sulaiman, Anand, Gupta, Rajab, Alshahrani, Al Reshan, Shaikh & Hamdi
    (2024). Attention based UNet model for breast cancer segmentation using
    BUSI dataset. *Scientific Reports*, 14, 22422.
    DOI: https://doi.org/10.1038/s41598-024-72712-5
    — **BUSI Attention U-Net paper — but an OUTLIER (Dice 0.92).** Cite
    with the leakage / protocol caveat in the literature review; never
    use 0.92 as a target.

12. Anari, Sadeghi, Sheikhi, Ranjbarzadeh & Bendechache (2025). Explainable
    attention based breast tumor segmentation using a combination of UNet,
    ResNet, DenseNet, and EfficientNet models. *Scientific Reports*, 15.
    DOI: https://doi.org/10.1038/s41598-024-84504-y
    — **Counterpoint on the same dataset (best Dice 0.6140).** The 0.61 vs
    0.92 gap on BUSI is itself evidence of protocol chaos. Cite in the
    literature review when justifying a fixed protocol.

13. Li, Xu, He, Liu, Zhang, Wang, Qu & Qiu (2025). CFFormer: Cross
    CNN-Transformer Channel Attention and Spatial Feature Fusion for
    Improved Segmentation of Low Quality Medical Images. *Medical Image
    Analysis*. arXiv: https://arxiv.org/abs/2501.03629v1
    — **Best credible BUSI result found (Dice 0.8623, IoU 0.7787,
    HD95 7.48)** and the most useful same-protocol baseline table
    (U-Net 0.7851, Attention U-Net 0.8143). Cite as the reference ceiling.

14. Pawłowska, Karwat & Żołek (2023). Letter to the Editor. Re: "Dataset of
    breast ultrasound images". *Data in Brief*, 48, 109247.
    DOI: https://doi.org/10.1016/j.dib.2023.109247
    — **The BUSI audit** (~19% duplicates, cross-class label leakage,
    annotation overlays). The reason this thesis uses a duplicate-grouped
    split. Cite in Dataset and Methods, not just Related Work.

15. Musah, Kalaiwo, Akram, Abdulai, Adewole, Dako, Emegoakor, Anazodo,
    Adjei & Raymond (2025). Towards Trustworthy Breast Tumor Segmentation
    in Ultrasound using Monte Carlo Dropout and Deep Ensembles for
    Epistemic Uncertainty Estimation. arXiv:2508.17768.
    arXiv: https://arxiv.org/abs/2508.17768v1
    — **Quantifies the deduplication cost** (5-fold Dice 0.7514 full →
    0.714–0.721 deduplicated; out-of-distribution BUSI→BLU 0.4855).
    Cite in Dataset, Methods and Discussion.

16. Mallina & Shareef (2025). XBusNet: Text-Guided Breast Ultrasound
    Segmentation via Multimodal Vision–Language Learning. *Diagnostics*,
    15, 2849. DOI: https://doi.org/10.3390/diagnostics15222849
    — **The template for size-stratified evaluation** (smallest lesions
    show the largest gains) — but on BLU, not BUSI. Cite in Background
    and Methods (evaluation design).

17. Ma, Lin, Liang & Liu (2026). EAMSHA-UNet: A breast cancer ultrasound
    image segmentation model based on edge-aware multi-scale hybrid
    attention. *Biomedical Signal Processing and Control*, 120, 110160.
    DOI: https://doi.org/10.1016/j.bspc.2026.110160
    — **Closest boundary-aware BUSI paper (Dice 82.53%)** — but ResUNet +
    Sobel edge supervision, not Oktay Attention U-Net + Kervadec loss,
    and no size stratification. Cite in the gap analysis as the paper
    a reviewer will ask about first.

18. Alam & Hsu (2026). UGB-SegNet: Uncertainty-Guided Multi-Scale
    Attention and Boundary-Aware Learning for Breast Ultrasound Lesion
    Segmentation. medRxiv preprint (posted 5 Oct 2026).
    DOI: https://doi.org/10.64898/2026.10.03.26364633
    — **Closest boundary-ablation estimate** (boundary term +1.24 Dice
    points; Dice 81.30%, 5-fold mean 76.36 ± 1.66%). **Preprint, not
    peer-reviewed** — say so every time it is cited. Cite in the gap
    analysis and Discussion.

19. Singh, Dholey & Vinod (2025). A Dual-Mode ViT-Conditioned Diffusion
    Framework with an Adaptive Conditioning Bridge for Breast Cancer
    Segmentation. arXiv:2511.05989 (submitted to ISBI 2026).
    arXiv: https://arxiv.org/abs/2511.05989v1
    — **Diffusion claim (BUSI Dice 0.96) — OUTLIER, not peer-reviewed.**
    Cite only with the scepticism footnote, or omit from the proposal
    entirely. Never use 0.96 as a target.

## Verification note

Every DOI / arXiv link above was copied verbatim from the research report of
25 Nov 2026. Two papers named in that report's narrative — BEA-UNet
(Ye et al. 2025) and an entropy-guided boundary-supervision paper
(arXiv:2606.22308) — are **not** in its 19-paper table and are therefore
**not** in this reference list. If you want to cite either, obtain its full
bibliographic details from the publisher / arXiv first and add it as
reference 20; do not cite it from memory.
