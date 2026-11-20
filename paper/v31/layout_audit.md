# PARE v31: final layout and delivery audit

Date: 2026-11-21. The v30 directory remains unchanged.

## Figure 1 and method alignment

The author-approved c01 diagram is the official Figure 1. Its PDF, native draw.io, SVG and local-media sources are retained. Panel (a) shows the complete reference/proposal model; panel (b) subtracts, contracts and adds the reference-relative displacement; panel (c) depicts the quarter-length step; panel (d) plots the exact attainable-score envelope. The caption and Methods refer to these four roles. The previous energy-curve caption has been removed.

The direct pooled T/A/V route enters the relational readout. The text-state route enters the temporal readout after the AV residual updates and pooling. The two raw readouts are averaged before bounding. The reference bypass and the negative input of the subtraction lead to the correct final expression. Neither new training nor benchmark inference was performed.

## Type and arrows

- Figure 1 is placed at the full 183.46 mm text width, on page 3.
- Its native text measures 9.08-13.97 PDF points after actual manuscript scaling. Times New Roman regular and bold are embedded.
- The figure has no added external canvas margin. Native labels are inside the artwork page. The two raster objects are recorded video frames; diagram labels remain vector text.
- Model connectors and the reference bypass were inspected at enlarged size. Their routing and the subtraction/contraction/addition order agree with the Methods.
- Body, tables and captions retain the Elsevier 5p template's nominal 10, 9 and 8 TeX-point sizes, respectively. All manuscript fonts are embedded.
- Figures 2-8 are unchanged. Their smallest extracted glyphs range from 7.14 to 9.18 PDF points, including mathematical scripts; this is not a claim that every mathematical subscript is at least 9 points.

## Page-by-page inspection

| Pages | Content and finding |
| --- | --- |
| 1-2 | Title, abstract, introduction and related work; regular two-column reading order. |
| 3 | New Figure 1 between the method opening and correction-utility definition; caption remains adjacent and analysis continues below. |
| 4 | Proximal derivation and predictor construction; equations and numbering fit the columns. |
| 5-6 | Figures 2-3 with their corresponding construction and geometry analysis. |
| 7-8 | Training and experiment protocols, followed by the Results opening. No isolated subsection heading. |
| 9 | Table 1's two dataset panels and associated benchmark/control discussion. The previous lower-page gap is removed. |
| 10 | Figure 4 and Table 2, separated by architectural interpretation and the composition subsection. |
| 11 | Figure 5, correction-utility analysis and the recorded-case introduction. |
| 12 | Figure 6 with retained-decision analysis and the transition to architectural/localization evidence; the former large bottom gap is removed. |
| 13 | Figure 7 with its concluding interpretation, Figure 8, then the Chinese-sentiment extension analysis. |
| 14 | Table 3, paired sentiment comparison and Discussion. |
| 15-17 | Discussion, conclusion, declarations and references. The final bibliography page ends naturally; no empty extra page. |

Result pages 9-14 retain ordinary lower-page breathing room, at most approximately 47 PDF points to the template text-block boundary. Fonts and chart scales were not reduced to obtain this layout. Page previews and machine-readable measurements are in `qa/pages/` and `qa/layout_v31.json`.

## Release checks

The article has 17 pages, eight figures, three numbered tables and 42 references. Supplementary content remains the v30 evidence set. The release build recompiles the manuscript source ZIP, supplementary source ZIP and both entry points in the actual Overleaf ZIP after clean extraction; their extracted text must match the delivered PDFs. `verify_v31.py` checks numerical archives and table values against v30, confirms Figures 2-8 are unchanged, and checks that Figure 1 is the approved artwork. Caption DOCX is generated from the final manuscript source.

No overfull-box, missing-reference or missing-citation warning is allowed in the final build. Final counts and package checks are recorded in `qa/v31_verified.json`.

## External author actions

The GitHub repository remains private. This layout update does not grant reviewers access, deposit public data, submit the article, or resolve third-party still-image republication permission. Those existing upload checks remain in `UPLOAD_ORDER.md`.
