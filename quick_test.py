"""
quick_test.py
Runs a fast sanity check of all tasks with tiny data (no GPU, no STL-10 download).
Use this to verify the pipeline works before the full train_pipeline.py run.

Usage:
    python quick_test.py
"""

import numpy as np
import sys

print("=" * 55)
print("  IMAGE RETRIEVAL — QUICK SANITY TEST")
print("=" * 55)

# Synthetic tiny dataset (200 images, 32x32x3)
N = 200
np.random.seed(42)
images_uint8 = np.random.randint(0, 255, (N, 32, 32, 3), dtype=np.uint8)
images_norm  = images_uint8.astype(np.float32) / 255.0
labels       = np.random.randint(0, 10, N)

# ── Task 1: LBP ───────────────────────────────────────────
print("\n[Test] Task 1 — LBP Feature Extraction")
from task1_lbp import build_lbp_index, evaluate_retrieval
lbp_feats = build_lbp_index(images_uint8, labels, multiscale=True)
assert lbp_feats.shape[0] == N, "LBP shape mismatch"
metrics = evaluate_retrieval(lbp_feats, labels, k=5, n_queries=30)
print(
    f"  LBP shape: {lbp_feats.shape}  |  "
    f"p={metrics.get('p', metrics['precision']):.4f} "
    f"r={metrics.get('r', metrics['recall']):.4f} "
    f"map={metrics.get('map', metrics['mAP']):.4f}"
)

# ── Task 2: NN ────────────────────────────────────────────
print("\n[Test] Task 2 — Shallow NN")
from task2_nn_dnn import train_and_extract
nn_feats, _, _ = train_and_extract(images_norm, labels, model_type='nn',
                                    encoding_dim=64, epochs=3, batch_size=64)
assert nn_feats.shape == (N, 64), f"NN shape mismatch: {nn_feats.shape}"
metrics_nn = evaluate_retrieval(nn_feats, labels, k=5, n_queries=30)
print(
    f"  NN shape: {nn_feats.shape}  |  "
    f"p={metrics_nn.get('p', metrics_nn['precision']):.4f} "
    f"r={metrics_nn.get('r', metrics_nn['recall']):.4f} "
    f"map={metrics_nn.get('map', metrics_nn['mAP']):.4f}"
)

# ── Task 2: DNN ───────────────────────────────────────────
print("\n[Test] Task 2 — Deep NN")
dnn_feats, _, _ = train_and_extract(images_norm, labels, model_type='dnn',
                                     encoding_dim=64, epochs=3, batch_size=64)
assert dnn_feats.shape == (N, 64)
metrics_dnn = evaluate_retrieval(dnn_feats, labels, k=5, n_queries=30)
print(
    f"  DNN shape: {dnn_feats.shape}  |  "
    f"p={metrics_dnn.get('p', metrics_dnn['precision']):.4f} "
    f"r={metrics_dnn.get('r', metrics_dnn['recall']):.4f} "
    f"map={metrics_dnn.get('map', metrics_dnn['mAP']):.4f}"
)

# ── Task 3: CNN ───────────────────────────────────────────
print("\n[Test] Task 3 — CNN")
from task3_cnn import train_cnn_and_extract
cnn_feats, _, _ = train_cnn_and_extract(images_norm, labels,
                                         encoding_dim=128, epochs=3, batch_size=32)
assert cnn_feats.shape[0] == N
metrics_cnn = evaluate_retrieval(cnn_feats, labels, k=5, n_queries=30)
print(
    f"  CNN shape: {cnn_feats.shape}  |  "
    f"p={metrics_cnn.get('p', metrics_cnn['precision']):.4f} "
    f"r={metrics_cnn.get('r', metrics_cnn['recall']):.4f} "
    f"map={metrics_cnn.get('map', metrics_cnn['mAP']):.4f}"
)

# ── Task 4: FSTD ──────────────────────────────────────────
print("\n[Test] Task 4 — FSTD Novel Features")
from task4_novel_features import extract_fstd_batch
fstd_feats = extract_fstd_batch(images_uint8)
assert fstd_feats.shape[0] == N
metrics_fstd = evaluate_retrieval(fstd_feats, labels, k=5, n_queries=30)
print(
    f"  FSTD shape: {fstd_feats.shape}  |  "
    f"p={metrics_fstd.get('p', metrics_fstd['precision']):.4f} "
    f"r={metrics_fstd.get('r', metrics_fstd['recall']):.4f} "
    f"map={metrics_fstd.get('map', metrics_fstd['mAP']):.4f}"
)

# ── Task 5: Hybrid ────────────────────────────────────────
print("\n[Test] Task 5 — Hybrid Fusion")
from task5_hybrid import fuse_concatenate, fuse_weighted
hybrid_concat = fuse_concatenate(cnn_feats, fstd_feats)
hybrid_weighted = fuse_weighted(cnn_feats, fstd_feats, lam=0.6)
assert hybrid_concat.shape[0] == N
metrics_hybrid = evaluate_retrieval(hybrid_concat, labels, k=5, n_queries=30)
print(
    f"  Hybrid concat shape: {hybrid_concat.shape}  |  "
    f"p={metrics_hybrid.get('p', metrics_hybrid['precision']):.4f} "
    f"r={metrics_hybrid.get('r', metrics_hybrid['recall']):.4f} "
    f"map={metrics_hybrid.get('map', metrics_hybrid['mAP']):.4f}"
)

# ── Task 6: Colour ────────────────────────────────────────
print("\n[Test] Task 6 — Colour Features")
from task6_color_features import extract_color_features_batch
color_feats = extract_color_features_batch(images_uint8, mode='full')
assert color_feats.shape[0] == N
metrics_color = evaluate_retrieval(color_feats, labels, k=5, n_queries=30)
print(
    f"  Color shape: {color_feats.shape}  |  "
    f"p={metrics_color.get('p', metrics_color['precision']):.4f} "
    f"r={metrics_color.get('r', metrics_color['recall']):.4f} "
    f"map={metrics_color.get('map', metrics_color['mAP']):.4f}"
)

# ── Summary ───────────────────────────────────────────────
print("\n" + "=" * 55)
print("  ALL TASKS PASSED ✓")
print("=" * 55)
print(f"\n  {'Method':<12} {'p':>10} {'r':>10} {'map':>10}")
print(f"  {'-'*48}")
for name, m in [('LBP', metrics), ('NN', metrics_nn), ('DNN', metrics_dnn),
                ('CNN', metrics_cnn), ('FSTD', metrics_fstd),
                ('Hybrid', metrics_hybrid), ('Color', metrics_color)]:
    print(
        f"  {name:<12} {m.get('p', m['precision']):>10.4f} "
        f"{m.get('r', m['recall']):>10.4f} {m.get('map', m['mAP']):>10.4f}"
    )

print("\n[Test] Next steps:")
print("  1. python train_pipeline.py --dataset cifar10 --samples 3000")
print("  2. python train_pipeline.py --dataset mnist   --samples 3000")
print("  3. python train_pipeline.py --dataset stl10   --samples 1000")
print("  4. python app.py")
