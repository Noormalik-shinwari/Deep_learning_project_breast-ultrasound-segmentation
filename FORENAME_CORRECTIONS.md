# Reference forenames — checked and corrected (2026-11-26)

The forename check you were asked to do is done. Every author in
`references.bib` (22 entries: 19 core papers + DCSAU-Net, V-Net,
Generalised Dice) now has a full forename, verified on 2026-11-26
against Crossref publisher metadata (by DOI) and the arXiv API
(by arXiv ID). Nothing was guessed.

The corrected `references.bib` replaces the surnames-only copy in
both places:
- `breast-ultrasound-3month-package/references.bib`
- `breast-ultrasound-3month-proposal/references.bib`

The same corrections were applied to the reference lists inside
both Word files, so the .bib and the .docx files now agree:
- `breast-ultrasound-3month-proposal.docx`
- `literature-review-and-gap-analysis.docx`

## Six entries whose initials were wrong — now fixed

These were in the proposal-folder .bib and in both .docx files
with the wrong initials. The main package .bib had surnames only,
so it had no wrong initials to fix — it just had no forenames.

| Paper | Was (wrong) | Is (verified) | Source |
|---|---|---|---|
| UGB-SegNet (2026) | Alam, M. S. & Hsu, C.-H. | **Taukir Alam & Fang-Rong Hsu** | Crossref 10.64898/2026.10.03.26364633; confirmed on the medRxiv page |
| EAMSHA-UNet (2026) | Ma, Y., Lin, X., Liang, Y. & Liu, J. | **Lei Ma, Xiaolin Lin, Weiping Liang & Wangwang Liu** (Lin, X. was already right) | Crossref 10.1016/j.bspc.2026.110160 |
| XBusNet (2025) | Mallina, S. & Shareef, S. | **Raja Mallina & Bryar Shareef** | Crossref 10.3390/diagnostics15222849 |
| Trustworthy segmentation (2025) | Musah, M. A. et al. | **Toufiq Musah** et al. (all 10 authors now listed in full) | arXiv API 2508.17768 |
| Diffusion framework (2025) | Singh, A., Dholey, A. & Vinod, A. | **Prateek Singh, Moumita Dholey & P. K. Vinod** | arXiv API 2511.05989 |
| DCSAU-Net (2023) | Xu, Z., Ma, Y., He, R. & Duan, Y. | **Qing Xu, Zhicheng Ma, Na He & Wenting Duan**; full title restored: "DCSAU-Net: A deeper and more compact split-attention U-Net for medical image segmentation" | Crossref 10.1016/j.compbiomed.2023.106626 |

## Also completed in full (were "et al." or surnames only)

Oktay et al. (12 authors), Byra et al. (9), Chen et al. / TransUNet (9),
Sulaiman et al. (8), Anari et al. (5), Li et al. / CFFormer (8) and
Musah et al. (10) are now listed with every author's full forename.
Entries already correct in the proposal copy (Al-Dhabyani, Ronneberger,
Kervadec, Abraham, Karimi, Isensee, MedSAM, Pawłowska, Milletari,
Sudre) were re-checked against the same sources and left unchanged.

## Still only you can supply

- Cover fields: your department/university and supervisor.
- Your university's citation style (the .bib is style-neutral; the
  .docx reference list is in author–date form).
