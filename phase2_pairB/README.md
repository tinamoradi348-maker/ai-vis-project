# Phase II – Pair B: inside ResNet-18

Grad-CAM measured against the defect bounding boxes, and t-SNE of the penultimate embeddings, on the 270 test images from `data/split.csv`.

## Files

| File | What it is |
| --- | --- |
| `phase2_pairB_analysis.ipynb` | The full analysis (Colab). Needs `resnet18_neu.pt` uploaded to `/content/`. |
| `findings.md` | Written findings. |
| `outputs/gradcam_metrics.csv` | One row per image and condition (270 × 5): prediction, confidence, box area, inside-box share and box-area-normalized enrichment for the predicted and the true class. |
| `outputs/tsne_embeddings.csv` | t-SNE coordinates for clean, rotate_90 and noise_30 (270 × 3). |
| `outputs/gradcam_class_condition_heatmap.png` | True-class enrichment by class and condition. |
| `outputs/gradcam_bbox_enrichment.png` | Predicted-class enrichment, correct vs wrong. |
| `outputs/gradcam_qualitative_grid.png` | Grad-CAM with boxes for 4 test images under 4 conditions. |
| `outputs/embedding_collapse_tsne.png` | Embedding projection for clean, rotate_90 and noise_30. |

## How to run

1. Open `phase2_pairB_analysis.ipynb` in Colab and upload `resnet18_neu.pt` to `/content/`.
2. Run all cells. The notebook clones this repository for `split.csv` and `boxes.csv`, downloads NEU-CLS from Kaggle, and writes the outputs to `/content/phase2_pairB/`.

## Note on roles and AI use

The plan in the main README was that Pair B works **with AI** in Phase II. The analysis code and the findings text in this folder were written without AI. A separate AI-aided Phase II notebook (`02_phase2_pairB_v4.ipynb`, on the team Drive) was prepared with Claude but is not part of this folder. Who did which part is explained in the final reflection; we report this rather than relabelling the tracks.

AI was used in one way in this folder: after each run, Pair B asked Claude to check the outputs against the CSVs. That review pointed out problems which Pair B then fixed in the code and text:

- the first run did not use the test split from `split.csv`;
- the inside-box share was confounded by box size (fixed with box-area-normalized enrichment and the per-class heatmap);
- the noise seed was the same for every image;
- leftover files from an earlier run were in the output folder;
- several sentences about the t-SNE plot did not match the plot.
