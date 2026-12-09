# Phase II – Pair B (with AI): does the model look at the defect, and where do failed images land?

AI-aided track (Claude). The full record is in `ai-interactions/phase2_pairB_interactions.md` (log rows `P2-B…`).

Same 270 test images (`data/split.csv`), boxes (`data/boxes.csv`), weights (`resnet18_neu.pt`) and noise seeds as Phase I and Pair A, with a different set of techniques:

| Technique | Question |
| --- | --- |
| **Grad-CAM lift** = share of Grad-CAM inside the defect boxes ÷ share of the image the boxes cover (1 = chance), for the predicted class (`lift_all`) and the true class (`lift_true`) | When the model fails, does it still look at the defect? |
| **Feature-space neighbours**: for each test image, the classes of its 10 nearest clean training images in the 512-d embedding, plus a UMAP map | Does a perturbed image really move into another class's region, or does only the last layer flip? |
| **New conditions**: grayscale noise (one value per pixel) and small rotations (15°, 30°) | Is the noise failure caused by colour noise on grayscale steel? Is the rotation failure only at 90°? |

26 conditions × 270 images = 7,020 rows.

## How to run (Colab, ~10 min on a T4 GPU)

1. Open `phase2_pairB_ai.ipynb` in Colab (*File → Upload notebook*), set *Runtime → Change runtime type → T4 GPU*.
2. Upload `resnet18_neu.pt` to `/content/` (Files panel on the left).
3. *Runtime → Run all*. The last cell downloads `phase2_pairB_ai_outputs.zip`.

## Outputs

Results are added after the run.
