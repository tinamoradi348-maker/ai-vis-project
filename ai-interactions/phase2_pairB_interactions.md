# AI interaction record – Phase II, Pair B (with AI)

**Tool:** Claude (Anthropic; Claude Opus 5.5 in the Claude desktop app). **Member:** Reza Ghadiri.
**Structured log:** rows `P2-B…` in `AI_Vis_Record_Log.xlsx` (sheet *Log*).
Prompts are translated from Persian and shortened. Code: `phase2_pairB/phase2_pairB_ai.ipynb`.

The AI review of Pair A's without-AI pipeline, also done with Claude in Phase II, is a separate record: `phase2_pairA_ai_review.md`.

| ID | Our request (translated) | What the AI produced | Our decision and why |
| --- | --- | --- | --- |
| P2-B1 | Build Pair B's Phase II notebook from our Phase I questions (sink classes, blur and noise failures, rotation). | `02_phase2_pairB_v4.ipynb`: Grad-CAM *lift* for 26 conditions, including two new ones (grayscale noise, small rotations); the 10 nearest clean training images of every test image in the 512-d feature space, and a UMAP map; a self-contained interactive explorer with five linked views and AI-written "observations to verify". | Refined: kept the design. It had not been run yet. |
| P2-B2 | "Do the AI-aided part yourself." | Changed the setup so it runs in one click on Colab (clone the repo, weights from `/content`, images from the public Kaggle copy, empty output folder), added Grad-CAM lift for the **true** class so the result is comparable with Pair A, and a final cell that zips the outputs. | Accepted. The AI could not run it itself (PyTorch is blocked on the lab PC), so the run is on Colab. |
| P2-B3 | Run it and check the results. | Ran the notebook on Colab (T4) through the browser; the model was retrained because the checkpoint was not uploaded (89% agreement with Phase I). Recomputed every number in `findings.md` from `phase2_metrics.csv`, and made the slide figure. | Accepted after checking. Kept the AI-written explorer observations marked as "to verify". |

### How the AI changed our analysis
- **New questions, not only new plots.** The AI proposed two new conditions to test our own Phase I explanations. The grayscale-noise test showed that part of our Phase I noise failure came from how we added the noise (colour noise on grayscale steel).
- **A second technique for the same question.** Pair A used t-SNE pictures; the AI design counts the nearest training images in the full 512-d space, which gives a number (86% of errors sit among the predicted class) instead of a visual impression.

### Failure patterns seen in this track
1. **Untested code.** The AI-written notebook assumed a Google Drive layout and an image folder pattern that does not exist in the Kaggle copy; it would have stopped in the setup cell. Found when adapting it for the run.
2. **Instructions that drift from the code.** The notebook's own "how to run" and "next step" texts still described the old Drive setup after the code changed.
3. **Environment assumptions.** The download cell assumed a normal browser; in our setup the download did not arrive and the files had to be moved another way.
4. **AI interpretation shipped inside the tool.** The explorer writes "observations" in natural language. We kept them labelled as AI-written and verified the numbers separately.
