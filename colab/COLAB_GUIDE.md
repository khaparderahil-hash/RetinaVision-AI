# 🔬 Kaggle Training Guide

Step-by-step instructions to train the EfficientNet-B0 model on Kaggle.

---

## Prerequisites

1. **Kaggle Account** — [kaggle.com](https://www.kaggle.com) (free)

That's it! Kaggle has PyTorch, GPU, and most ML libraries pre-installed.

---

## Step-by-Step Instructions

### 1. Create a New Kaggle Notebook

1. Go to [kaggle.com](https://www.kaggle.com) → **Code** → **+ New Notebook**

### 2. Add the APTOS 2019 Dataset

1. In the right panel, click **Input** → **+ Add Input**
2. Search for **"aptos2019-blindness-detection"**
3. Click **Add** on the competition dataset
4. It will be available at `/kaggle/input/aptos2019-blindness-detection/`

> **Note:** You may need to accept the competition rules first at  
> [kaggle.com/c/aptos2019-blindness-detection](https://www.kaggle.com/c/aptos2019-blindness-detection)  
> Click **Late Submission** or **Join Competition** → Accept Rules.

### 3. Enable GPU

1. In the right panel → **Settings** → **Accelerator**
2. Select **GPU T4 x2** (or **GPU P100**)
3. **Persistence:** Set to **Variables and Files** so you don't lose your work

### 4. Upload the Training Script

**Option A — Copy/paste cells:**
1. Open `colab/train_efficientnet.py` in any text editor
2. Each `# %%` marker represents a new notebook cell
3. Create cells in your Kaggle notebook and paste each section

**Option B — Upload as notebook:**
1. Open `train_efficientnet.py` in VS Code
2. VS Code recognizes `# %%` markers as cells
3. Right-click → **Export as Jupyter Notebook**
4. Upload the `.ipynb` to Kaggle

### 5. Run All Cells

Run each cell in order. Expected timing on Kaggle GPU:

| Cell | Description | Time |
|------|-------------|------|
| 1 | Install `timm`, `grad-cam`, `onnx` | ~1 min |
| 2-3 | Imports & path config | Instant |
| 4 | EDA — class distribution | ~10 sec |
| 5-6 | Dataset & data loaders | ~10 sec |
| 7 | Build EfficientNet-B0 model | ~10 sec |
| 8 | Configure optimizer/scheduler | Instant |
| 9 | **Train for 18 epochs** | **~30-60 min** |
| 10 | Plot training curves | Instant |
| 11 | Confusion matrix & report | ~2 min |
| 12 | Grad-CAM visualizations | ~1 min |
| 13 | **Export to ONNX** | ~30 sec |
| 14 | Export classifier weights | Instant |
| 15 | Verify ONNX model | ~10 sec |
| 16 | Summary & download links | Instant |

### 6. Download the Model Files

After all cells complete:

1. Go to the **Output** tab in the right panel
2. Download these **2 files**:
   - `dr_model.onnx` (~16 MB) — The AI model
   - `classifier_weights.npy` (~25 KB) — Weights for heatmap generation

### 7. Place Files on Your Laptop

Copy both files into your project:

```
Eye_Project/
└── models/
    ├── dr_model.onnx            ← Place here
    └── classifier_weights.npy   ← Place here
```

---

## Expected Results

| Metric | Expected Range |
|--------|---------------|
| Validation Accuracy | 75-82% |
| Quadratic Weighted Kappa | 0.78-0.88 |
| Training Time (T4) | 30-60 minutes |
| ONNX Model Size | ~16 MB |

---

## Troubleshooting

### "Dataset not found" error
- Make sure you added the dataset under **Input** in the right panel
- The path should be `/kaggle/input/aptos2019-blindness-detection/`

### "403 Forbidden" when adding dataset
- Go to the competition page and accept the rules first

### "CUDA out of memory"
- Reduce `BATCH_SIZE` from 32 to 16 in Cell 3
- Restart the notebook session

### "Low accuracy (<70%)"
- Increase `NUM_EPOCHS` to 25
- Try `LEARNING_RATE = 3e-4`

### Notebook disconnects during training
- Enable **Persistence: Variables and Files** in Settings
- Kaggle sessions last up to 12 hours with GPU

---

## What Happens Next?

Once you have the `.onnx` and `.npy` files in your `models/` folder:

1. The FastAPI backend automatically detects them
2. Switches from **Demo Mode** to **Live Mode**
3. No code changes needed — just drop the files in and restart!
