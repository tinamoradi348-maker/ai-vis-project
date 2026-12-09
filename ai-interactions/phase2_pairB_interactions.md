# AI interaction record – Phase II (AI-aided pair: Pair B)

**Tool:** Claude (Anthropic, Claude Opus 5.5 in the Claude desktop app), one chat session in Persian, 8–9 Dec 2026. **Member:** Reza Ghadiri.
**Structured log:** rows `P2-B…` in `AI_Vis_Record_Log.xlsx` (sheet *Log*).
Prompts are translated from Persian and shortened. The analysis code is in `phase2_pairB/phase2_pairB_analysis.ipynb`, the outputs in `phase2_pairB/outputs/`, and the findings in `phase2_pairB/findings.md`.

**How we used the AI in this phase.** We used Claude mainly as a **reviewer**, not as the author of the analysis. After each Colab run we gave it the output zip (CSVs and figures), our code, and our written findings. It recomputed the numbers from the CSVs and from the Phase I files (`split.csv`, `boxes.csv`, `predictions.csv`) and told us where the code or the text did not hold. We made the changes in the code and the text ourselves and ran the notebook again. This took three runs.

---

## Foundation work in this phase (shared, AI allowed)

| ID | Our request (translated) | What the AI produced | Our decision and why |
| --- | --- | --- | --- |
| P2-F1 | The Phase I checkpoint `resnet18_neu.pt` was lost from Google Drive; regenerate it. | Retrained ResNet-18 with the Phase I recipe (`notebooks/01_foundation_colab.ipynb`, seed 42, 10 epochs); see `README_weights.txt` on the team Drive. | Accepted. It matches Phase I on 270/270 clean test images. Later (P2-B3) we found that it does **not** match Phase I under noise, so we report this in the findings. |

## Phase II – Pair B (with AI)

| ID | Our request (translated) | What the AI produced | Our decision and why |
| --- | --- | --- | --- |
| P2-B1 | "This is my output for Phase II (Grad-CAM + t-SNE) and my findings. What is missing?" | Recomputed every number from the CSVs. Main points: (1) the correct-vs-wrong comparison of the inside-box share is a comparison of **classes**, because box size differs by class (pitted surface boxes cover 81% of the image, scratches 18%), so under noise 44 of 52 correct predictions are pitted surface; (2) under rotate_90, rolled-in scale attention does **not** drop, so "the filters cannot lock onto the defect" is not supported; (3) two t-SNE sentences did not match the plot; (4) under noise the new model predicts 96% pitted surface, Phase I predicted 69% patches; (5) no code in the zip, no image id in the CSV, the grid showed one image, and the two techniques were not combined. | Accepted. We decided to compare within each class and to normalize by box area. |
| P2-B2 | "Here is my code. What is wrong?" | Compared the code with the Phase I notebook. Found that the 270 "test" images were drawn at random from all 300 per class, so about 70% were **training** images, and nothing compared them with `predictions.csv`. Also: images and boxes came from another download instead of the project files; one unrelated `git clone`; the same noise pattern for every image (`default_rng(SEED)` inside the function); inside-box share depends on box area; image name not saved; a silent fallback to a centre square when no box is found. Confirmed what was correct: boxes are rotated with the image, preprocessing matches Phase I. | Accepted all. In the next version we read the test split from `split.csv`, read boxes from `boxes.csv`, used a per-image noise seed (`SEED + idx`, as in Phase I), added **box-area-normalized enrichment** (1.0 = chance), and computed Grad-CAM for both the predicted and the true class. |
| P2-B3 | "Check this new output." (second run) | Verified: all 270 images are the Phase I test split; clean predictions agree 270/270 with Phase I. Found two **stale images** from the first run still in the zip, and the example grid disagreed with the CSV (rolled-in scale shown as "patches", CSV says "crazing") because the grid resized with PIL before the transform and used the wrong noise index. Measured agreement with Phase I under perturbations: 87% blur, 89% rotate_90, 35% noise. Suggested a class × condition heatmap and summarized the new per-class results (noise near chance; under rotation and blur the predicted-class CAM stays on the defect while the true-class evidence falls to near zero). | Accepted. We cleared the output folder on every run, fixed the grid, and added the heatmap. |
| P2-B4 | "Check this version." (third run) | Verified that all 16 grid panels now match the CSV and that the CSVs are identical to the previous run. Suggested restoring the clean-agreement check in the code and a diverging colormap centred at 1.0. | Partly accepted. We kept the result of the agreement check in the findings (verified by the AI) but did not restore the code cell, and kept the colormap. |
| P2-B5 | "I wrote the findings, is it good?" (two rounds) | Checked each sentence against the CSVs. Found three wrong statements, **two of them caused by the AI's own earlier messages** (see failure patterns 1 and 2), and the t-SNE noise sentence. Suggested "suggesting" instead of "proving", "attention spreads across the image" instead of "attention moves to background grain", and adding that blur turns 39/45 crazing and rolled-in scale images into inclusion. | Accepted. All changes are in `findings.md`. |
| P2-B6 | "Put everything on GitHub." | Created `phase2_pairB/` with the notebook (our code, split into cells, unchanged), outputs, findings and a README, and pushed it. | Refined. The AI first wrote a wrong note about who did which track (failure pattern 3); corrected after we explained the roles. |

### How the AI changed our analytical decisions
- **The main metric.** Our first metric (share of Grad-CAM inside the box) made pitted surface look "focused" only because its boxes are large. The AI's check led to the box-area-normalized enrichment and the per-class heatmap, which are now the core of our Grad-CAM result.
- **The main finding changed.** Our first draft said rotation makes the model look in the wrong place. After the per-class check, the finding became the opposite: the model still looks at the defect but reads the rotated texture as evidence for another class. Grad-CAM for the true class (suggested by the AI in P2-B2) shows this directly.
- **What we kept from our own plan:** the choice of the two techniques, the conditions (clean, rotations, blur, noise), the example images, and the final wording of the findings.

---

## Failure patterns observed during AI-assisted analysis

| # | What happened | How it was caught | Lesson |
| --- | --- | --- | --- |
| 1 | **Wrong subset.** The AI told us that "123 images" have boxes of another class. That number is for the whole dataset; in the 270 test images it is 20 (and 191 have more than one box). We had copied it into our findings. | The AI recomputed it when it checked our findings text. | Ask for the subset behind every count. |
| 2 | **Generalizing from two examples.** The AI said confidence under rotate_90 is "about 0.3"; this came from the two grid images. The mean over all 45 rolled-in scale images is 0.55. | Same check as above. | Numbers taken from an example figure are not statistics; recompute from the CSV. |
| 3 | **Assuming instead of asking.** From our track label, the AI concluded that the roles had not been switched and twice wrote that into the README on GitHub. | We corrected it; it then fixed the README. | Tell the AI the team setup explicitly; check everything it writes about the process, not only about the data. |
| 4 | **Overconfident wording.** Its suggested summary called the rotation failure "proven" by two methods; Grad-CAM and t-SNE are evidence, not proof. | We softened it to "suggesting" (it also flagged our own "proving"). | Keep the strength of a claim in line with the method. |

## Emerging best practices
1. Give the AI the raw output files, not only the text: every useful correction came from it recomputing the CSVs.
2. Compare every new run with the previous one (the AI found stale files and a figure that disagreed with the CSV this way).
3. Check that the evaluation data is exactly the Phase I test split before reading any result.
4. Normalize spatial metrics by the size of the region before comparing classes.
5. Ask the AI where each of its own numbers comes from; two of its numbers were wrong.
