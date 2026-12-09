# Phase II – Pair A (without AI): inside ResNet-18

Grad-CAM measured against the defect bounding boxes, and t-SNE of the penultimate embeddings, on the 270 test images from `data/split.csv`.

## Files

| File | What it is |
| --- | --- |
| `phase2_pairA_analysis.ipynb` | The full analysis (Colab). Needs `resnet18_neu.pt` uploaded to `/content/`. |
| `findings.md` | Written findings. |
| `outputs/gradcam_metrics.csv` | One row per image and condition (270 × 5): prediction, confidence, box area, inside-box share and box-area-normalized enrichment for the predicted and the true class. |
| `outputs/tsne_embeddings.csv` | t-SNE coordinates for clean, rotate_90 and noise_30 (270 × 3). |
| `outputs/gradcam_class_condition_heatmap.png` | True-class enrichment by class and condition. |
| `outputs/gradcam_bbox_enrichment.png` | Predicted-class enrichment, correct vs wrong. |
| `outputs/gradcam_qualitative_grid.png` | Grad-CAM with boxes for 4 test images under 4 conditions. |
| `outputs/embedding_collapse_tsne.png` | Embedding projection for clean, rotate_90 and noise_30. |

## How to run

1. Open `phase2_pairA_analysis.ipynb` in Colab and upload `resnet18_neu.pt` to `/content/`.
2. Run all cells. The notebook clones this repository for `split.csv` and `boxes.csv`, downloads NEU-CLS from Kaggle, and writes the outputs to `/content/phase2_pairB/` (the folder name used during the run).

## First version (without AI)

`first_version_no_ai/` holds Pair A's first version exactly as it was run: `phase2_first_version.py`, its outputs and `findings_first_version.md`. No AI was used for it. The files still use the folder name `phase2_pairB` from the Colab run; we left them unchanged.

**Only edit after the fact:** the repository has to be in English, so on 9 Dec 2026 the one Persian line in Pair A's code (the `FileNotFoundError` message about uploading `resnet18_neu.pt`, in `phase2_pairA_analysis.ipynb` and `first_version_no_ai/phase2_first_version.py`) was translated to English. Claude made this edit at the team's request, because Pair A had no access at the time. No code, logic or output changed.

## Note on roles and AI use

Pair A worked **without AI** in Phase II, as planned in the main README. After the first run, Reza (Pair B) gave each run to Claude **as a reviewer**; the record is in `ai-interactions/phase2_pairA_ai_review.md` (log rows `P2-R1`–`P2-R6`). The review found these problems, and the team fixed them in the code and the text:

- the first run did not use the test split from `split.csv` (about 70% of its "test" images were training images);
- the inside-box share was confounded by box size (fixed with box-area-normalized enrichment and the per-class heatmap);
- the noise seed was the same for every image;
- leftover files from an earlier run were in the output folder;
- several sentences about the t-SNE plot did not match the plot.

So this folder's final version is **without-AI work corrected after an AI review**. For the AI4Vis comparison, the purely without-AI result is the first version.
