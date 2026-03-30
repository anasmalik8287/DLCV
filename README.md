# Image Retrieval System
## Deep Learning for Computer Vision — All 7 Tasks

### Stack
- **Python 3.10** | **TensorFlow/Keras** | **Flask** | **scikit-image** | **OpenCV**
- **CPU-only** (no GPU required)
- **Datasets**: CIFAR-10, MNIST, STL-10 (additional)

---

## Project Structure

```
image_retrieval/
│
├── data_loader.py          # Dataset loading (CIFAR-10, MNIST, STL-10)
├── task1_lbp.py            # Task 1: LBP Classical Retrieval
├── task2_nn_dnn.py         # Task 2: Shallow NN & Deep NN Autoencoders
├── task3_cnn.py            # Task 3: CNN-based Retrieval
├── task4_novel_features.py # Task 4: FSTD — Original Novel Feature
├── task5_hybrid.py         # Task 5: Hybrid CNN + FSTD Fusion
├── task6_color_features.py # Task 6: Intra/Inter Colour Features
├── feature_store.py        # Save/load feature indices
├── train_pipeline.py       # Master training script
├── app.py                  # Task 7: Flask Dashboard
├── quick_test.py           # Sanity test (no full training needed)
├── requirements.txt
└── templates/
    └── index.html          # Full interactive dashboard UI
```

---

## Setup

```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
# venv\Scripts\activate         # Windows

# 2. Install dependencies
pip install -r requirements.txt
```

---

## Running

### Step 1 — Quick sanity test (2 minutes, synthetic data)
```bash
python quick_test.py
```
This validates all 7 tasks work without downloading any dataset.

---

### Step 2 — Train all features (real datasets)
```bash
# CIFAR-10 (downloads automatically ~170MB)
python train_pipeline.py --dataset cifar10 --samples 3000

# MNIST (downloads automatically ~11MB)
python train_pipeline.py --dataset mnist --samples 3000

# STL-10 (downloads ~2.5GB — takes time)
python train_pipeline.py --dataset stl10 --samples 1000

# OR run all at once
python train_pipeline.py --all --samples 3000
```

Options:
- `--samples N`     : number of images to use (reduce for speed)
- `--force`         : retrain even if features exist
- `--epochs_nn N`   : NN/DNN training epochs (default 15)
- `--epochs_cnn N`  : CNN training epochs (default 20)

**CPU training time estimates** (3000 samples):
| Model  | Epochs | ~Time   |
|--------|--------|---------|
| LBP    | —      | 1 min   |
| NN     | 15     | 5 min   |
| DNN    | 15     | 8 min   |
| CNN    | 20     | 25 min  |
| FSTD   | —      | 3 min   |
| Color  | —      | 2 min   |

---

### Step 3 — Launch the dashboard
```bash
python app.py
```
Open: **http://localhost:5000**

---

## Dashboard Features (Task 7)
- Upload any query image (drag & drop supported)
- Select dataset: CIFAR-10 / MNIST / STL-10
- Select method: LBP / NN / DNN / CNN / FSTD / Hybrid / Color
- Adjust Top-K via slider (1–30)
- "Use random gallery image" for quick testing
- Results show: image, class name, similarity score, bar chart
- GREEN border = same class as query (MATCH)
- Analytics tab: full precision/recall/mAP comparison table
- About tab: methodology explanation for each task

---

## Novel Feature — FSTD (Task 4)

**Frequency-Spatial-Texture Descriptor** (original method):

```
f_FSTD = L2_norm( [F_bands || S || T || V] )
```

| Component | Description | Dims |
|-----------|-------------|------|
| F | FFT radial band energies | 4 |
| S | Weighted gradient orientation histogram | 8 |
| T | Per-channel RGB LBP histograms | 30 |
| V | 2×2 block colour variance pyramid | 4 |
| **Total** | | **~46** |

---

## Evaluation Metrics

```
Precision@K = Relevant Retrieved / K
Recall@K    = Relevant Retrieved / Total Relevant
mAP         = mean Average Precision over all queries
```

---

## STL-10 Justification (Task mandatory)

STL-10 contains 96×96 real-world images (higher resolution than CIFAR-10's 32×32),
making it a significantly more challenging benchmark. It tests:
1. Whether features generalise beyond low-resolution pixel statistics
2. How well retrieval methods scale to more natural, higher-detail imagery
3. Cross-dataset comparison (same 10-class structure as CIFAR-10 but visually harder)

---

## Report Notes

Tasks map directly to report sections:
- **Task 1** → Section 3.1: Classical methods, LBP analysis
- **Task 2** → Section 3.2: Learned vs handcrafted, NN vs CNN analysis  
- **Task 3** → Section 3.3: CNN spatial feature learning
- **Task 4** → Section 3.4: FSTD formulation and intuition (most critical)
- **Task 5** → Section 3.5: Fusion analysis, lambda search results
- **Task 6** → Section 3.6: Colour feature effectiveness per dataset
- **Task 7** → Section 4: System deployment, live demo screenshots
