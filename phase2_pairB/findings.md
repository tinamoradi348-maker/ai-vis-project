### Phase II Findings — Pair B (with AI): attention and feature space

All numbers are computed from `outputs/phase2_metrics.csv` (270 test images from `data/split.csv` × 27 conditions = 7,290 rows).

#### 1. Model and sanity check
The Phase I checkpoint was not uploaded for this run, so the notebook retrained ResNet-18 with the Phase I recipe (seed 42, 10 epochs). All 270 clean test images are correct. Over the 24 conditions shared with Phase I, it gives the same prediction as Phase I for **89%** of 6,480 test predictions; agreement is lowest under noise (44–69%). Under `noise_30` this model sends **all** 270 images to *patches*, as Phase I did (69% *patches*), while Pair A's retrained model sent 87% to *pitted surface*. **Which class becomes the sink under noise depends on the training run**; that the model collapses into one class does not.

#### 2. Failed images really move into another class's region
For every image and condition we looked up the 10 nearest clean **training** images in the 512-d feature space. Of the 1,711 wrong predictions under perturbations, **86%** sit among training images of the class the model predicted, and only **4%** among training images of their true class. The errors are not a last-layer slip: the perturbation moves the whole representation into another class.

#### 3. Rotation: the model looks at the defect but reads another class
Under `rotation_90`, all 45 rolled-in scale images are wrong (15 crazing, 15 patches, 11 inclusion, 4 pitted surface). Grad-CAM for the predicted class still sits on the defect (median lift **1.48**), but the evidence for the true class drops to **0.30**, and **none** of their nearest training images are rolled-in scale. Small tilts barely matter: accuracy is **99%** at 15° and **93%** at 30°. The failure is specific to quarter turns, consistent with Phase I (rolled-in scale only runs in one direction in training) and with Pair A's Grad-CAM result, here reached with a different technique.

#### 4. Blur: fine texture is gone, and inclusion becomes the sink
Under `blur_3` accuracy is 35% and 66% of all predictions are *inclusion*. Crazing, patches and rolled-in scale are 0% correct, and their true-class lift is **0.00**. Scratches (93%) and inclusion (96%) survive: they are the classes with large, high-contrast shapes.

#### 5. Part of the noise failure was caused by our Phase I noise, not by noise as such
Phase I added noise independently to each RGB channel, which colours a grayscale steel image. With the same strength but one value per pixel (`noise_gray`), accuracy is **76 / 51 / 39%** at σ = 10 / 20 / 30, against **64 / 21 / 17%** with colour noise. At σ = 30, crazing goes from 0% to **89%** correct. Grayscale noise still pulls many images into *patches* (71% of predictions at σ = 30), so the model is noise-sensitive either way, but the Phase I numbers overstate it.

#### 6. Limits
- One retrained model; Section 1 shows that details such as the sink class vary between training runs.
- Statements about the feature space are based on the nearest neighbours in the full 512-d space; the UMAP map is only a 2-D picture of it.
- The interactive explorer (`outputs/phase2_explorer.html`) lists "observations to verify" that were written by the AI; the numbers in this file were checked against the CSV.
