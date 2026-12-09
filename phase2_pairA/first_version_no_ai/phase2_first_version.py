# ==========================================
# Phase II Analysis - Pair B (Standalone Colab Version)
# Model: timm ResNet-18 (loaded from /content/resnet18_neu.pt)
# Techniques: Grad-CAM Saliency + Embedding Projection (t-SNE)
# ==========================================

!pip install -q timm kagglehub

import os
import glob
import shutil
import random
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image, ImageFilter

import timm
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.manifold import TSNE

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# 1. Locate uploaded weights in /content/
WEIGHTS_PATH = "/content/resnet18_neu.pt"
if not os.path.exists(WEIGHTS_PATH):
    cands = glob.glob("/content/**/resnet18_neu*.pt", recursive=True)
    if cands:
        WEIGHTS_PATH = cands[0]
    else:
        raise FileNotFoundError("لطفاً فایل resnet18_neu.pt را از پنل سمت چپ (آیکون پوشه -> Upload) در Colab آپلود کنید!")
print("Found weights at:", WEIGHTS_PATH)

# 2. Download NEU Surface Defect Dataset directly to Colab
if not os.path.exists("/content/neu_data"):
    !git clone -q https://github.com/abin24/Magnetic-tile-defect-datasets-.git /tmp/dummy 2>/dev/null || true
    import kagglehub
    try:
        path = kagglehub.dataset_download("kaustubhdikshit/neu-surface-defect-database")
        os.symlink(path, "/content/neu_data")
    except Exception:
        !wget -q https://github.com/Charmve/Surface-Defect-Detection/raw/master/NEU-CLS.zip -O /content/NEU-CLS.zip
        !unzip -q /content/NEU-CLS.zip -d /content/neu_data

DATA_DIR = "/content/neu_data"
OUT_DIR = "/content/phase2_pairB"
os.makedirs(OUT_DIR, exist_ok=True)

CLASSES = sorted([
    "crazing", "inclusion", "patches",
    "pitted_surface", "rolled-in_scale", "scratches"
])
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

# 3. Gather Test Split (45 images per class = 270 images)
def gather_test_split(data_dir):
    records = []
    # Map short prefixes used in NEU-CLS filenames (Cr, In, Pa, PS, RS, Sc)
    prefix_map = {
        "cr": "crazing",
        "in": "inclusion",
        "pa": "patches",
        "ps": "pitted_surface",
        "rs": "rolled-in_scale",
        "sc": "scratches"
    }
    all_imgs = glob.glob(os.path.join(data_dir, "**", "*.*"), recursive=True)
    all_imgs = [f for f in all_imgs if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    
    for f in sorted(set(all_imgs)):
        parent_cls = os.path.basename(os.path.dirname(f)).lower()
        fname = os.path.basename(f).lower()
        matched_cls = None
        if parent_cls in CLASS_TO_IDX:
            matched_cls = parent_cls
        else:
            for c in CLASSES:
                if fname.startswith(c):
                    matched_cls = c
                    break
            if matched_cls is None and len(fname) >= 2 and fname[:2] in prefix_map:
                matched_cls = prefix_map[fname[:2]]
        if matched_cls:
            records.append({"path": f, "label": matched_cls, "target": CLASS_TO_IDX[matched_cls]})

    df_all = pd.DataFrame(records).drop_duplicates(subset=["path"])
    # Keep 300 images per class (1800 total) if duplicates exist across train/val splits
    test_dfs = []
    for cls in CLASSES:
        sub = df_all[df_all["label"] == cls].drop_duplicates(subset=["path"])
        # Deduplicate by filename so train/validation copies aren't counted twice
        sub["bname"] = sub["path"].apply(os.path.basename)
        sub = sub.drop_duplicates(subset=["bname"]).sort_values("bname")
        sub = sub.sample(frac=1.0, random_state=SEED)
        test_dfs.append(sub.iloc[:45])
    return pd.concat(test_dfs).reset_index(drop=True)

df_test = gather_test_split(DATA_DIR)
print("Unique test images loaded:", len(df_test))

def apply_perturbation(pil_img, condition):
    if condition == "clean":
        return pil_img
    elif condition == "noise_30":
        arr = np.array(pil_img, dtype=np.float32)
        rng = np.random.default_rng(SEED)
        noise = rng.normal(0, 30.0, arr.shape)
        return Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))
    elif condition == "blur_3":
        return pil_img.filter(ImageFilter.GaussianBlur(radius=3.0))
    elif condition == "rotate_90":
        return pil_img.rotate(90, expand=False)
    elif condition == "rotate_180":
        return pil_img.rotate(180, expand=False)
    return pil_img

norm_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class NEUDataset(Dataset):
    def __init__(self, df, condition="clean"):
        self.df = df
        self.condition = condition

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["path"]).convert("RGB")
        img = apply_perturbation(img, self.condition)
        return norm_transform(img), row["target"], row["path"]

# 4. Load timm ResNet-18 Weights
model = timm.create_model("resnet18", pretrained=False, num_classes=len(CLASSES))
state = torch.load(WEIGHTS_PATH, map_location=device)
if isinstance(state, dict) and "model_state_dict" in state:
    model.load_state_dict(state["model_state_dict"])
elif isinstance(state, dict) and "state_dict" in state:
    model.load_state_dict(state["state_dict"])
else:
    model.load_state_dict(state)

model = model.to(device)
model.eval()
print("Successfully loaded timm ResNet-18 weights!")

# 5. Technique 1: Grad-CAM & Bounding-Box / Spatial Attention Analysis
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None
        target_layer.register_forward_hook(self._forward_hook)
        target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, inp, out):
        self.activations = out.detach()

    def _backward_hook(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def generate(self, input_tensor, class_idx=None):
        self.model.zero_grad()
        logits = self.model(input_tensor)
        probs = torch.softmax(logits, dim=1)
        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()
        logits[:, class_idx].sum().backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        if cam.max() > 0:
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        return cam, class_idx, probs[0, class_idx].item()

def parse_bbox_mask(img_path, condition="clean"):
    base_name = os.path.splitext(os.path.basename(img_path))[0]
    xml_candidates = glob.glob(os.path.join(DATA_DIR, "**", f"{base_name}.xml"), recursive=True)
    if not xml_candidates:
        return None
    tree = ET.parse(xml_candidates[0])
    root = tree.getroot()
    size = root.find("size")
    w = int(size.find("width").text)
    h = int(size.find("height").text)
    mask = np.zeros((h, w), dtype=np.float32)
    for obj in root.findall("object"):
        bnd = obj.find("bndbox")
        xmin = max(0, int(float(bnd.find("xmin").text)))
        ymin = max(0, int(float(bnd.find("ymin").text)))
        xmax = min(w, int(float(bnd.find("xmax").text)))
        ymax = min(h, int(float(bnd.find("ymax").text)))
        mask[ymin:ymax, xmin:xmax] = 1.0
    pil_mask = Image.fromarray((mask * 255).astype(np.uint8))
    if condition == "rotate_90":
        pil_mask = pil_mask.rotate(90, expand=False)
    elif condition == "rotate_180":
        pil_mask = pil_mask.rotate(180, expand=False)
    pil_mask = pil_mask.resize((224, 224), Image.NEAREST)
    return (np.array(pil_mask) > 127).astype(np.float32)

gradcam = GradCAM(model, model.layer4[-1])
conditions = ["clean", "rotate_90", "rotate_180", "blur_3", "noise_30"]
cam_records = []

for cond in conditions:
    ds = NEUDataset(df_test, cond)
    for idx in range(len(ds)):
        x, y_true, path = ds[idx]
        x_in = x.unsqueeze(0).to(device)
        cam, y_pred, conf = gradcam.generate(x_in)
        is_correct = int(y_pred == y_true)

        bbox_mask = parse_bbox_mask(path, cond)
        if bbox_mask is not None and bbox_mask.sum() > 0:
            inside_ratio = float((cam * bbox_mask).sum() / (cam.sum() + 1e-8))
            mask_type = "Ground-Truth BBox"
        else:
            center_mask = np.zeros((224, 224), dtype=np.float32)
            center_mask[32:192, 32:192] = 1.0
            inside_ratio = float((cam * center_mask).sum() / (cam.sum() + 1e-8))
            mask_type = "Core Region Proxy"

        cam_records.append({
            "condition": cond,
            "true_class": CLASSES[y_true],
            "pred_class": CLASSES[y_pred],
            "outcome": "Correct" if is_correct else "Wrong",
            "confidence": conf,
            "inside_focus_ratio": inside_ratio,
            "active_area": float((cam > 0.5).mean()),
            "mask_type": mask_type
        })

df_cam = pd.DataFrame(cam_records)
df_cam.to_csv(os.path.join(OUT_DIR, "gradcam_metrics.csv"), index=False)
print("\n=== Summary by Condition & Outcome ===")
print(df_cam.groupby(["condition", "outcome"])[["inside_focus_ratio", "active_area"]].agg(["count", "mean", "median"]))

# Plot 1: Grad-CAM Inside-Box Attention (Correct vs Wrong)
plt.figure(figsize=(9.5, 5))
sns.boxplot(
    data=df_cam, x="condition", y="inside_focus_ratio", hue="outcome",
    palette={"Correct": "#2b8cbe", "Wrong": "#e34a33"}
)
plt.title("ResNet-18 Grad-CAM Attention Inside Defect Region: Correct vs. Wrong")
plt.ylabel("Attention Mass Inside Bounding Box / Core Region")
plt.xlabel("Perturbation Condition")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "gradcam_bbox_correct_vs_wrong.png"), dpi=200)
plt.close()

# Plot 2: Visual Qualitative Grid for 'rolled-in_scale' Orientation Shortcut
sample_row = df_test[df_test["label"] == "rolled-in_scale"].iloc[0]
fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
for ax, cond in zip(axes, ["clean", "rotate_180", "rotate_90", "noise_30"]):
    raw = apply_perturbation(Image.open(sample_row["path"]).convert("RGB"), cond).resize((224, 224))
    t_in = norm_transform(raw).unsqueeze(0).to(device)
    cam, pred_idx, conf = gradcam.generate(t_in)
    ax.imshow(raw)
    ax.imshow(cam, cmap="jet", alpha=0.45)
    ax.set_title(f"{cond}\nPred: {CLASSES[pred_idx]} ({conf:.2f})", fontsize=9.5)
    ax.axis("off")
plt.suptitle("Grad-CAM Saliency: Orientation Shortcut on 'rolled-in_scale'", fontsize=11, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "gradcam_rolled_in_scale_grid.png"), dpi=200, bbox_inches="tight")
plt.close()

# 6. Technique 2: Penultimate Embedding Projection (t-SNE)
penultimate_feats = []
def hook_global_pool(module, inp, out):
    penultimate_feats.append(out.view(out.size(0), -1).detach().cpu().numpy())

handle = model.global_pool.register_forward_hook(hook_global_pool)

embed_records = []
all_vecs = []
for cond in ["clean", "rotate_90", "noise_30"]:
    loader = DataLoader(NEUDataset(df_test, cond), batch_size=64, shuffle=False)
    penultimate_feats.clear()
    preds_list, labels_list = [], []
    with torch.no_grad():
        for x, y, _ in loader:
            x = x.to(device)
            logits = model(x)
            preds_list.extend(logits.argmax(dim=1).cpu().numpy())
            labels_list.extend(y.numpy())
    vecs = np.concatenate(penultimate_feats, axis=0)
    all_vecs.append(vecs)
    for t_idx, p_idx in zip(labels_list, preds_list):
        embed_records.append({
            "condition": cond,
            "true_class": CLASSES[t_idx],
            "pred_class": CLASSES[p_idx]
        })

handle.remove()
X_emb = np.concatenate(all_vecs, axis=0)
df_emb = pd.DataFrame(embed_records)

tsne = TSNE(n_components=2, perplexity=30, random_state=SEED, init="pca", learning_rate="auto")
coords = tsne.fit_transform(X_emb)
df_emb["dim1"] = coords[:, 0]
df_emb["dim2"] = coords[:, 1]
df_emb.to_csv(os.path.join(OUT_DIR, "tsne_embeddings.csv"), index=False)

# Plot 3: Embedding Collapse Under Perturbations
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True, sharey=True)
palette = sns.color_palette("tab10", len(CLASSES))
for ax, cond in zip(axes, ["clean", "rotate_90", "noise_30"]):
    sub = df_emb[df_emb["condition"] == cond]
    sns.scatterplot(
        data=sub, x="dim1", y="dim2", hue="true_class",
        hue_order=CLASSES, palette=palette, s=28, alpha=0.85, ax=ax, legend=(cond == "noise_30")
    )
    ax.set_title(f"Penultimate Embeddings: {cond}")
axes[-1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", title="True Class")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "embedding_collapse_tsne.png"), dpi=200, bbox_inches="tight")
plt.close()

# Zip all results for easy download
shutil.make_archive("/content/phase2_pairB_outputs", "zip", OUT_DIR)
print("\nDONE! Download '/content/phase2_pairB_outputs.zip' from the left Files panel.")
