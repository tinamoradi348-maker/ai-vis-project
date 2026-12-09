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

As planned in the main README, Pair B worked **with AI (Claude)** in Phase II. The full interaction record is in `ai-interactions/`.

After each Colab run, Pair B gave Claude the outputs to check against the CSVs. That review found these problems, and Pair B fixed them in the code and the text:

- the first run did not use the test split from `split.csv`;
- the inside-box share was confounded by box size (fixed with box-area-normalized enrichment and the per-class heatmap);
- the noise seed was the same for every image;
- leftover files from an earlier run were in the output folder;
- several sentences about the t-SNE plot did not match the plot.
