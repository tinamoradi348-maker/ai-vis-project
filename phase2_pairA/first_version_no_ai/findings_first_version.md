### Phase II Findings — Pair B (Human-only Track)

#### 1. Model Weights Transparency
Because the original Phase I checkpoint was missing from Google Drive, we used the regenerated checkpoint (`resnet18_neu.pt`) trained with the exact recipe from `01_foundation_colab.ipynb` (seed 42, 10 epochs). It reproduces 270/270 (100%) of the clean test predictions from Phase I.

#### 2. Grad-CAM Spatial Attention: Correct vs. Wrong Predictions (`gradcam_bbox_correct_vs_wrong.png`)
To test our Phase I hypothesis that perturbations pull ResNet-18's attention away from actual defects toward background shortcuts, we measured the Grad-CAM attention mass inside the core defect region across 270 test images:
- **Clean & 180° Rotation (Baseline):** ResNet-18 gets 270/270 correct with virtually identical spatial focus (mean inside-focus ratio: `0.512` on clean vs. `0.516` on `rotate_180`; median `0.498` vs. `0.506`).
- **Gaussian Noise (`noise_30`) — Hypothesis Confirmed:** On the 52 correctly classified images, Grad-CAM remains tightly locked onto the defect (`mean = 0.747`, `median = 0.866`). On the 218 misclassified images, attention collapses to `mean = 0.297` (`median = 0.247`), showing that high-frequency noise distracts the filters onto background grain.
- **90° Rotation (`rotate_90`) — Hypothesis Confirmed:** Correct predictions (221 images) maintain a mean focus of `0.529`, whereas the 49 errors (dominated by `rolled-in_scale`) drop to `0.422` with a smaller active area (`0.192` vs. `0.269`), confirming that horizontally tuned filters fail to lock onto vertically oriented rolling marks (`gradcam_rolled_in_scale_grid.png`).
- **Gaussian Blur (`blur_3`) — Hypothesis Contradicted:** Contrary to our initial expectation, wrong predictions (184 images) show higher central focus (`0.541`) than correct ones (`0.312`). Smoothing erases fine high-frequency ridges in `crazing` and `rolled-in_scale`, causing the network to focus on broad, low-frequency smudges and misclassify them as `patches` or `pitted_surface`.

#### 3. Penultimate Embedding Collapse (`embedding_collapse_tsne.png`)
Projecting the 512-dimensional `global_pool` features with t-SNE confirms our representation-level hypothesis:
- On **clean** images, the six defect classes form six distinct, well-separated clusters.
- Under **`rotate_90`**, five clusters remain intact while `rolled-in_scale` detaches from its clean cluster and overlaps with neighboring classes.
- Under **`noise_30`**, cluster structure collapses almost completely, with samples from all classes funneling into the `patches` and `pitted_surface` regions of the embedding space.
