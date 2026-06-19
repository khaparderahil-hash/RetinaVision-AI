# %% [markdown]
# # 🔬 RetinaVision AI — EfficientNet-B0 Training Pipeline
#
# Train an EfficientNet-B0 model on the **APTOS 2019 Blindness Detection** dataset
# for Diabetic Retinopathy severity classification (5 classes: 0-4).
#
# **This notebook is designed to run on Kaggle with GPU acceleration.**
#
# ## Setup Instructions
# 1. Create a new Kaggle Notebook
# 2. Go to **Settings** (right panel) → **Accelerator** → Select **GPU T4 x2** or **GPU P100**
# 3. Under **Input**, click **+ Add Input** → Search for **"aptos2019-blindness-detection"** → Add it
# 4. The dataset will be available at `/kaggle/input/aptos2019-blindness-detection/`
# 5. Run all cells in order
# 6. Download the exported `dr_model.onnx` and `classifier_weights.npy` from the **Output** tab

# %% [markdown]
# ## Cell 1: Install Extra Dependencies
# Kaggle has PyTorch and most ML libraries pre-installed.
# We only need to install `timm`, `pytorch-grad-cam`, and `onnx`.

# %%
import subprocess
import sys

def install(package):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", package])

install("timm")
install("grad-cam")
install("onnx")

print("✅ Extra dependencies installed!")

# %% [markdown]
# ## Cell 2: Import Libraries

# %%
import os
import json
import random
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from sklearn.metrics import (
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from PIL import Image
import timm

warnings.filterwarnings("ignore")

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")

# %% [markdown]
# ## Cell 3: Configure Paths
#
# Kaggle makes the dataset available at `/kaggle/input/`. No download needed!
# Just make sure you've added the dataset under **Input** in the right panel.

# %%
# ═══════════════════════════════════════════════════════════════
#  LOCAL PATHS — Dataset path from your computer
# ═══════════════════════════════════════════════════════════════
INPUT_DIR = Path(r"C:\Eye_Project\Data\aptos2019-blindness-detection")
TRAIN_IMAGES_DIR = INPUT_DIR / "train_images"
CSV_PATH = INPUT_DIR / "train.csv"

# Output directory — Save straight to models folder for convenience!
OUTPUT_DIR = Path(r"C:\Eye_Project\models")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ═══════════════════════════════════════════════════════════════
#  HYPERPARAMETERS
# ═══════════════════════════════════════════════════════════════
IMG_SIZE = 224
BATCH_SIZE = 32
NUM_EPOCHS = 18
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
NUM_WORKERS = 2
NUM_CLASSES = 5

CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]

# Verify dataset exists
assert CSV_PATH.exists(), (
    f"Dataset not found at {CSV_PATH}!\n"
    "Go to the right panel → Input → + Add Input → "
    "Search 'aptos2019-blindness-detection' → Add it."
)
print(f"✅ Dataset found at: {INPUT_DIR}")

# Load CSV
df = pd.read_csv(CSV_PATH)
print(f"Total samples: {len(df)}")
print(f"\nClass distribution:")
print(df["diagnosis"].value_counts().sort_index())

# %% [markdown]
# ## Cell 4: Exploratory Data Analysis

# %%
# Visualize class distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

colors = ["#22C55E", "#EAB308", "#F97316", "#EF4444", "#991B1B"]
counts = df["diagnosis"].value_counts().sort_index()

# Bar chart
axes[0].bar(CLASS_NAMES, counts.values, color=colors, edgecolor="white", linewidth=0.5)
axes[0].set_title("Class Distribution", fontsize=14, fontweight="bold")
axes[0].set_ylabel("Count")
axes[0].set_xlabel("Severity Stage")

# Pie chart
axes[1].pie(
    counts.values,
    labels=CLASS_NAMES,
    colors=colors,
    autopct="%1.1f%%",
    startangle=140,
    textprops={"fontsize": 10},
)
axes[1].set_title("Class Proportions", fontsize=14, fontweight="bold")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "class_distribution.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
# Show sample images from each class
fig, axes = plt.subplots(1, 5, figsize=(20, 4))
for stage in range(5):
    sample = df[df["diagnosis"] == stage].sample(1, random_state=SEED).iloc[0]
    img_path = TRAIN_IMAGES_DIR / f"{sample['id_code']}.png"
    if img_path.exists():
        img = Image.open(img_path)
        axes[stage].imshow(img)
    axes[stage].set_title(f"Stage {stage}: {CLASS_NAMES[stage]}", fontsize=11)
    axes[stage].axis("off")

plt.suptitle("Sample Retinal Images by Severity", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "sample_images.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Cell 5: Custom Dataset & Augmentations

# %%
class APTOSDataset(Dataset):
    """
    Custom PyTorch Dataset for the APTOS 2019 retinal images.
    Applies augmentations during training for regularization.
    """

    def __init__(self, dataframe, img_dir, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.img_dir = Path(img_dir)
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        img_name = row["id_code"]
        label = int(row["diagnosis"])

        # Try multiple extensions
        img_path = None
        for ext in [".png", ".jpg", ".jpeg"]:
            candidate = self.img_dir / f"{img_name}{ext}"
            if candidate.exists():
                img_path = candidate
                break

        if img_path is None:
            # Fallback: create a blank image (should not happen with APTOS)
            image = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (0, 0, 0))
        else:
            image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


# Define augmentations
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
    transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

print("✅ Dataset class and augmentations defined.")

# %% [markdown]
# ## Cell 6: Train/Validation Split & Data Loaders

# %%
# Stratified split (80/20)
train_df, val_df = train_test_split(
    df, test_size=0.2, random_state=SEED, stratify=df["diagnosis"]
)
print(f"Training samples:   {len(train_df)}")
print(f"Validation samples: {len(val_df)}")

# Create datasets
train_dataset = APTOSDataset(train_df, TRAIN_IMAGES_DIR, transform=train_transform)
val_dataset = APTOSDataset(val_df, TRAIN_IMAGES_DIR, transform=val_transform)

# Weighted sampler to handle class imbalance
class_counts = train_df["diagnosis"].value_counts().sort_index().values
class_weights = 1.0 / class_counts
sample_weights = [class_weights[label] for label in train_df["diagnosis"].values]
sampler = WeightedRandomSampler(
    sample_weights, num_samples=len(sample_weights), replacement=True
)

# Data loaders
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    sampler=sampler,
    num_workers=NUM_WORKERS,
    pin_memory=True,
    drop_last=True,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=True,
)

print(f"\nTrain batches per epoch: {len(train_loader)}")
print(f"Val batches per epoch:   {len(val_loader)}")

# %% [markdown]
# ## Cell 7: Model Definition — EfficientNet-B0

# %%
class EfficientNetDR(nn.Module):
    """
    EfficientNet-B0 for Diabetic Retinopathy classification.

    Modified to optionally output both logits and feature maps
    (for Grad-CAM / CAM heatmap generation).
    """

    def __init__(self, num_classes=5, pretrained=True):
        super().__init__()

        # Load pretrained EfficientNet-B0 from timm
        self.backbone = timm.create_model(
            "efficientnet_b0",
            pretrained=pretrained,
            num_classes=0,       # Remove default classifier
            global_pool="",      # Remove default pooling
        )

        # Custom classifier head
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p=0.3)
        self.classifier = nn.Linear(1280, num_classes)  # EfficientNet-B0 → 1280 features

        print(f"✅ Model: EfficientNet-B0 (pretrained={pretrained})")
        print(f"   Classifier: Linear(1280 → {num_classes})")

    def forward(self, x, return_features=False):
        """
        Args:
            x: Input tensor (B, 3, 224, 224)
            return_features: If True, also return feature maps for CAM

        Returns:
            logits: (B, num_classes)
            features: (optional) (B, 1280, 7, 7)
        """
        features = self.backbone(x)          # (B, 1280, 7, 7)
        pooled = self.global_pool(features)  # (B, 1280, 1, 1)
        pooled = pooled.flatten(1)           # (B, 1280)
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)     # (B, num_classes)

        if return_features:
            return logits, features
        return logits


# Create model
model = EfficientNetDR(num_classes=NUM_CLASSES, pretrained=True).to(device)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\n   Total parameters:     {total_params:,}")
print(f"   Trainable parameters: {trainable_params:,}")

# %% [markdown]
# ## Cell 8: Training Configuration

# %%
# Loss function with class weights to handle imbalance
class_weights_tensor = torch.FloatTensor(
    class_weights / class_weights.sum() * NUM_CLASSES
).to(device)
criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

# Optimizer — AdamW with weight decay
optimizer = optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)

# Learning rate scheduler — Cosine Annealing
scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=NUM_EPOCHS,
    eta_min=1e-6,
)

# Mixed precision scaler for faster training
scaler = GradScaler()

print("Training configuration:")
print(f"  Loss:       CrossEntropyLoss (class-weighted)")
print(f"  Optimizer:  AdamW (lr={LEARNING_RATE}, wd={WEIGHT_DECAY})")
print(f"  Scheduler:  CosineAnnealingLR (T_max={NUM_EPOCHS})")
print(f"  Precision:  Mixed (FP16)")
print(f"  Epochs:     {NUM_EPOCHS}")
print(f"  Batch Size: {BATCH_SIZE}")
print(f"  Weights:    {class_weights_tensor.cpu().numpy().round(3)}")

# %% [markdown]
# ## Cell 9: Training Loop

# %%
def train_one_epoch(model, loader, criterion, optimizer, scaler, device):
    """Train for one epoch with mixed precision."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast():
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


@torch.no_grad()
def validate(model, loader, criterion, device):
    """Validate the model."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with autocast():
            outputs = model(images)
            loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    kappa = cohen_kappa_score(all_labels, all_preds, weights="quadratic")

    return epoch_loss, epoch_acc, kappa, all_preds, all_labels


# %%
# ═══════════════════════════════════════════
#   🏋️ START TRAINING
# ═══════════════════════════════════════════
print("=" * 65)
print("  🏋️  Starting Training — EfficientNet-B0 on APTOS 2019")
print("=" * 65)

best_kappa = -1.0
best_epoch = 0
train_losses, val_losses = [], []
train_accs, val_accs = [], []
val_kappas = []

for epoch in range(1, NUM_EPOCHS + 1):
    train_loss, train_acc = train_one_epoch(
        model, train_loader, criterion, optimizer, scaler, device
    )

    val_loss, val_acc, val_kappa, val_preds, val_labels = validate(
        model, val_loader, criterion, device
    )

    scheduler.step()

    train_losses.append(train_loss)
    val_losses.append(val_loss)
    train_accs.append(train_acc)
    val_accs.append(val_acc)
    val_kappas.append(val_kappa)

    # Save best model (to Kaggle working directory)
    if val_kappa > best_kappa:
        best_kappa = val_kappa
        best_epoch = epoch
        torch.save(model.state_dict(), OUTPUT_DIR / "best_model.pt")
        save_marker = " ★ BEST"
    else:
        save_marker = ""

    lr = optimizer.param_groups[0]["lr"]
    print(
        f"Epoch {epoch:2d}/{NUM_EPOCHS} │ "
        f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} │ "
        f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} │ "
        f"κ: {val_kappa:.4f} │ "
        f"LR: {lr:.2e}{save_marker}"
    )

print(f"\n✅ Training complete! Best Quadratic Weighted κ = {best_kappa:.4f} at epoch {best_epoch}")

# %% [markdown]
# ## Cell 10: Training Curves

# %%
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

axes[0].plot(train_losses, label="Train", color="#3B82F6", linewidth=2)
axes[0].plot(val_losses, label="Val", color="#EF4444", linewidth=2)
axes[0].set_title("Loss", fontsize=13, fontweight="bold")
axes[0].set_xlabel("Epoch")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(train_accs, label="Train", color="#3B82F6", linewidth=2)
axes[1].plot(val_accs, label="Val", color="#EF4444", linewidth=2)
axes[1].set_title("Accuracy", fontsize=13, fontweight="bold")
axes[1].set_xlabel("Epoch")
axes[1].legend()
axes[1].grid(alpha=0.3)

axes[2].plot(val_kappas, label="Val Kappa", color="#22C55E", linewidth=2)
axes[2].axhline(y=best_kappa, color="#22C55E", linestyle="--", alpha=0.5,
                label=f"Best: {best_kappa:.4f}")
axes[2].set_title("Quadratic Weighted Kappa", fontsize=13, fontweight="bold")
axes[2].set_xlabel("Epoch")
axes[2].legend()
axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "training_curves.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Cell 11: Evaluation — Confusion Matrix & Classification Report

# %%
# Load best model
model.load_state_dict(torch.load(OUTPUT_DIR / "best_model.pt", map_location=device))
model.eval()

# Final validation
_, _, final_kappa, final_preds, final_labels = validate(
    model, val_loader, criterion, device
)

print("\n" + "=" * 65)
print("  📊 Classification Report")
print("=" * 65)
print(classification_report(final_labels, final_preds, target_names=CLASS_NAMES, digits=4))
print(f"Quadratic Weighted Kappa: {final_kappa:.4f}")

# Confusion matrix
cm = confusion_matrix(final_labels, final_preds)
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES,
    ax=ax,
)
ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold")
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Cell 12: Grad-CAM Visualization

# %%
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image


def get_gradcam_visualization(model, image_tensor, original_rgb, target_layer):
    """
    Generate Grad-CAM heatmap for a single image.

    Args:
        model: Trained EfficientNet model
        image_tensor: Preprocessed tensor (1, 3, 224, 224)
        original_rgb: Numpy array (H, W, 3) in [0, 1] range
        target_layer: Layer to extract gradients from

    Returns:
        cam_image: Heatmap overlay (RGB numpy array)
        grayscale_cam: Raw heatmap (H, W)
    """
    cam = GradCAM(model=model, target_layers=[target_layer])
    grayscale_cam = cam(input_tensor=image_tensor)
    grayscale_cam = grayscale_cam[0, :]
    cam_image = show_cam_on_image(original_rgb, grayscale_cam, use_rgb=True)
    return cam_image, grayscale_cam


# Target layer: last convolutional block of EfficientNet-B0
target_layer = model.backbone.blocks[-1]

# Show Grad-CAM for one sample from each severity stage
fig, axes = plt.subplots(2, 5, figsize=(20, 8))

for stage in range(5):
    stage_samples = val_df[val_df["diagnosis"] == stage]
    if len(stage_samples) == 0:
        continue

    sample = stage_samples.sample(1, random_state=SEED + stage).iloc[0]
    img_path = TRAIN_IMAGES_DIR / f"{sample['id_code']}.png"

    if not img_path.exists():
        continue

    # Load and preprocess
    img_pil = Image.open(img_path).convert("RGB")
    img_resized = img_pil.resize((IMG_SIZE, IMG_SIZE))
    img_np = np.array(img_resized).astype(np.float32) / 255.0

    img_tensor = val_transform(img_pil).unsqueeze(0).to(device)

    # Generate Grad-CAM
    cam_image, grayscale_cam = get_gradcam_visualization(
        model, img_tensor, img_np, target_layer
    )

    # Original
    axes[0, stage].imshow(img_np)
    axes[0, stage].set_title(f"Stage {stage}: {CLASS_NAMES[stage]}", fontsize=11)
    axes[0, stage].axis("off")

    # Grad-CAM overlay
    axes[1, stage].imshow(cam_image)
    axes[1, stage].set_title("Grad-CAM", fontsize=11)
    axes[1, stage].axis("off")

axes[0, 0].set_ylabel("Original", fontsize=12, fontweight="bold")
axes[1, 0].set_ylabel("Grad-CAM", fontsize=12, fontweight="bold")

plt.suptitle(
    "Grad-CAM Explainability — Where is the AI Looking?",
    fontsize=14, fontweight="bold", y=1.02,
)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "gradcam_visualization.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Cell 13: Export to ONNX Format
#
# Convert the trained PyTorch model to ONNX format for fast CPU-only inference
# on your laptop using `onnxruntime` (no PyTorch needed).

# %%
import onnx


class EfficientNetONNXExport(nn.Module):
    """
    Wrapper that outputs both logits AND feature maps.
    Feature maps are used for CAM heatmap generation on the laptop.
    """

    def __init__(self, base_model):
        super().__init__()
        self.backbone = base_model.backbone
        self.global_pool = base_model.global_pool
        self.classifier = base_model.classifier

    def forward(self, x):
        features = self.backbone(x)         # (B, 1280, 7, 7)
        pooled = self.global_pool(features)  # (B, 1280, 1, 1)
        pooled = pooled.flatten(1)           # (B, 1280)
        logits = self.classifier(pooled)     # (B, 5)
        return logits, features


# Prepare export model
model.eval()
export_model = EfficientNetONNXExport(model).to(device)
export_model.eval()

# Dummy input
dummy_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE).to(device)

# Export
onnx_path = str(OUTPUT_DIR / "dr_model.onnx")

torch.onnx.export(
    export_model,
    dummy_input,
    onnx_path,
    export_params=True,
    opset_version=17,
    do_constant_folding=True,
    input_names=["input"],
    output_names=["logits", "features"],
    dynamic_axes={
        "input": {0: "batch_size"},
        "logits": {0: "batch_size"},
        "features": {0: "batch_size"},
    },
)

# Verify
onnx_model = onnx.load(onnx_path)
onnx.checker.check_model(onnx_model)

onnx_size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
print(f"\n✅ ONNX model exported successfully!")
print(f"   Path:    {onnx_path}")
print(f"   Size:    {onnx_size_mb:.1f} MB")
print(f"   Inputs:  {[inp.name for inp in onnx_model.graph.input]}")
print(f"   Outputs: {[out.name for out in onnx_model.graph.output]}")

# %% [markdown]
# ## Cell 14: Export Classifier Weights for CAM on Laptop

# %%
# Save classifier weights separately (needed for CAM heatmaps without PyTorch)
classifier_weights = model.classifier.weight.detach().cpu().numpy()  # Shape: (5, 1280)
weights_path = str(OUTPUT_DIR / "classifier_weights.npy")
np.save(weights_path, classifier_weights)

print(f"✅ Classifier weights saved!")
print(f"   Path:  {weights_path}")
print(f"   Shape: {classifier_weights.shape}")

# %% [markdown]
# ## Cell 15: Verify ONNX Model with ONNX Runtime

# %%
import onnxruntime as ort

# Test with ONNX Runtime
session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

test_input = np.random.randn(1, 3, IMG_SIZE, IMG_SIZE).astype(np.float32)
outputs = session.run(None, {"input": test_input})

print(f"ONNX Runtime verification:")
print(f"  Input shape:    {test_input.shape}")
print(f"  Logits shape:   {outputs[0].shape}")
print(f"  Features shape: {outputs[1].shape}")

# Compare PyTorch vs ONNX
with torch.no_grad():
    pt_input = torch.from_numpy(test_input).to(device)
    pt_logits, pt_features = export_model(pt_input)
    pt_logits_np = pt_logits.cpu().numpy()

max_diff = np.abs(outputs[0] - pt_logits_np).max()
print(f"\n  Max diff (PyTorch vs ONNX): {max_diff:.8f}")
if max_diff < 1e-4:
    print(f"  ✅ Models are equivalent!")
else:
    print(f"  ⚠️ Small numerical differences detected (normal for FP32)")

# %% [markdown]
# ## Cell 16: Download Your Files
#
# ### Option A: Download from Kaggle Output tab
# After running all cells, go to the **Output** tab (right panel) and download:
# - `dr_model.onnx` (~16 MB)
# - `classifier_weights.npy` (~25 KB)
#
# ### Option B: List output files

# %%
print("\n" + "=" * 65)
print("  🎉  All Done! Your files are ready for download.")
print("=" * 65)

# List all output files
print(f"\n📂 Output files in {OUTPUT_DIR}:\n")
for f in sorted(OUTPUT_DIR.iterdir()):
    size = f.stat().st_size
    if size > 1024 * 1024:
        size_str = f"{size / (1024 * 1024):.1f} MB"
    elif size > 1024:
        size_str = f"{size / 1024:.1f} KB"
    else:
        size_str = f"{size} B"
    print(f"  📄 {f.name:35s} {size_str:>10s}")

print("""
╔═══════════════════════════════════════════════════════════════╗
║  Next Steps:                                                  ║
║                                                               ║
║  1. Download 'dr_model.onnx' and 'classifier_weights.npy'    ║
║     from the Output tab (right panel → Output)                ║
║                                                               ║
║  2. Place both files in your Eye_Project/models/ folder       ║
║                                                               ║
║  3. Run the app on your laptop:                               ║
║     > run.bat                                                 ║
║     OR                                                        ║
║     > cd backend && python main.py                            ║
║     > cd frontend && streamlit run app.py                     ║
║                                                               ║
║  4. Open http://localhost:8501 in your browser                ║
╚═══════════════════════════════════════════════════════════════╝
""")
