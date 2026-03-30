"""
task6_color_features.py
Task 6: Inter- and Intra-Color Feature Analysis

Intra-channel: fintra = [μR, σR, μG, σG, μB, σB, skew_R, skew_G, skew_B, ...]
Inter-channel: finter = [corr(R,G), corr(G,B), corr(R,B), cov(R,G), ...]

Extended with:
- HSV statistics (hue histogram, saturation mean/std)
- Colour moments (mean, std, skewness per channel)
- Spatial colour features (per-quadrant means)
"""

import numpy as np
from scipy.stats import skew, kurtosis, pearsonr
from task1_lbp import evaluate_retrieval
from sklearn.preprocessing import normalize


# ─────────────────────────────────────────────
# Intra-Channel Features
# ─────────────────────────────────────────────

def extract_intra_color(img):
    """
    Extended intra-channel features:
      Per channel (R, G, B): mean, std, skewness, kurtosis
      = 4 × 3 = 12 dimensions
    """
    if img.dtype != np.uint8:
        img = (img * 255).clip(0, 255).astype(np.uint8)

    features = []
    for c in range(3):  # R, G, B
        ch = img[:, :, c].astype(np.float32).ravel()
        features.extend([
            ch.mean(),
            ch.std(),
            float(skew(ch)),
            float(kurtosis(ch))
        ])
    return np.array(features, dtype=np.float32)


def extract_intra_hsv(img):
    """
    HSV intra-channel features:
      Hue histogram (8 bins), Saturation: mean/std, Value: mean/std
      = 8 + 2 + 2 = 12 dimensions
    """
    import cv2
    if img.dtype != np.uint8:
        img = (img * 255).clip(0, 255).astype(np.uint8)

    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    hue_hist, _ = np.histogram(H.ravel(), bins=8, range=(0, 180), density=True)
    sat_feats = [S.mean() / 255.0, S.std() / 255.0]
    val_feats = [V.mean() / 255.0, V.std() / 255.0]

    return np.concatenate([
        hue_hist.astype(np.float32),
        np.array(sat_feats, dtype=np.float32),
        np.array(val_feats, dtype=np.float32)
    ])


# ─────────────────────────────────────────────
# Inter-Channel Features
# ─────────────────────────────────────────────

def extract_inter_color(img):
    """
    Inter-channel features:
      Pearson correlations: corr(R,G), corr(G,B), corr(R,B)  — 3 dims
      Cross-channel covariance (normalised): cov(R,G), cov(G,B), cov(R,B) — 3 dims
      Cross-channel energy ratio: E(R)/E(G+B), E(G)/E(R+B), E(B)/E(R+G) — 3 dims
      = 9 dimensions
    """
    if img.dtype != np.uint8:
        img = (img * 255).clip(0, 255).astype(np.uint8)

    R = img[:, :, 0].astype(np.float32).ravel()
    G = img[:, :, 1].astype(np.float32).ravel()
    B = img[:, :, 2].astype(np.float32).ravel()

    def safe_corr(a, b):
        if a.std() < 1e-6 or b.std() < 1e-6:
            return 0.0
        return float(pearsonr(a, b)[0])

    def safe_cov(a, b):
        sa, sb = a.std(), b.std()
        if sa < 1e-6 or sb < 1e-6:
            return 0.0
        return float(np.cov(a, b)[0, 1] / (sa * sb))

    corr_rg = safe_corr(R, G)
    corr_gb = safe_corr(G, B)
    corr_rb = safe_corr(R, B)

    cov_rg = safe_cov(R, G)
    cov_gb = safe_cov(G, B)
    cov_rb = safe_cov(R, B)

    eR = np.sum(R**2)
    eG = np.sum(G**2)
    eB = np.sum(B**2)
    total = eR + eG + eB + 1e-8
    energy_ratio = [eR / total, eG / total, eB / total]

    return np.array([corr_rg, corr_gb, corr_rb,
                     cov_rg, cov_gb, cov_rb,
                     *energy_ratio], dtype=np.float32)


# ─────────────────────────────────────────────
# Spatial Colour Features
# ─────────────────────────────────────────────

def extract_spatial_color(img, grid=(4, 4)):
    """
    Per-grid-cell mean colour features.
    Captures spatial distribution of colour — not just global stats.
    Dims: grid[0] * grid[1] * 3
    """
    if img.dtype != np.uint8:
        img = (img * 255).clip(0, 255).astype(np.uint8)

    H, W, _ = img.shape
    bh, bw = H // grid[0], W // grid[1]
    features = []
    for i in range(grid[0]):
        for j in range(grid[1]):
            block = img[i*bh:(i+1)*bh, j*bw:(j+1)*bw, :]
            means = block.mean(axis=(0, 1)) / 255.0  # 3 values
            features.extend(means.tolist())
    return np.array(features, dtype=np.float32)


# ─────────────────────────────────────────────
# Combined Colour Feature Extractor
# ─────────────────────────────────────────────

def extract_full_color_features(img):
    """
    Full colour feature descriptor combining all components:
      intra_rgb (12) + intra_hsv (12) + inter (9) + spatial (48) = 81 dims
    """
    intra_rgb = extract_intra_color(img)     # 12
    intra_hsv = extract_intra_hsv(img)       # 12
    inter = extract_inter_color(img)         # 9
    spatial = extract_spatial_color(img)     # 48

    desc = np.concatenate([intra_rgb, intra_hsv, inter, spatial])
    norm = np.linalg.norm(desc)
    if norm > 1e-8:
        desc = desc / norm
    return desc


def extract_color_features_batch(images, mode='full'):
    """
    Extract colour features for a batch.
    mode: 'intra', 'inter', 'spatial', 'full'
    """
    print(f"[Color] Extracting colour features (mode={mode})...")
    funcs = {
        'intra': lambda x: extract_intra_color(x),
        'inter': lambda x: extract_inter_color(x),
        'spatial': lambda x: extract_spatial_color(x),
        'full': lambda x: extract_full_color_features(x)
    }
    fn = funcs[mode]
    features = np.array([fn(img) for img in images])
    print(f"[Color] Feature shape: {features.shape}")
    return features


# ─────────────────────────────────────────────
# Combined with LBP / CNN
# ─────────────────────────────────────────────

def combine_color_with_lbp(color_feats, lbp_feats):
    """Combine colour and LBP features (both L2-normalised)."""
    f1 = normalize(color_feats, norm='l2')
    f2 = normalize(lbp_feats, norm='l2')
    return np.concatenate([f1, f2], axis=1).astype(np.float32)


def combine_color_with_cnn(color_feats, cnn_feats):
    """Combine colour and CNN features (both L2-normalised)."""
    f1 = normalize(color_feats, norm='l2')
    f2 = normalize(cnn_feats, norm='l2')
    return np.concatenate([f1, f2], axis=1).astype(np.float32)


# ─────────────────────────────────────────────
# Evaluation Suite for Task 6
# ─────────────────────────────────────────────

def evaluate_color_suite(images, labels, lbp_feats=None,
                         cnn_feats=None, k=10, n_queries=200):
    """
    Run full colour feature evaluation suite.
    Returns dict of all method results.
    """
    results = {}

    for mode in ['intra', 'inter', 'full']:
        print(f"\n[Color] Evaluating colour-only ({mode})...")
        feats = extract_color_features_batch(images, mode=mode)
        results[f'color_{mode}'] = evaluate_retrieval(feats, labels, k=k, n_queries=n_queries)

    if lbp_feats is not None:
        print("\n[Color] Evaluating Color + LBP...")
        full_color = extract_color_features_batch(images, mode='full')
        combined = combine_color_with_lbp(full_color, lbp_feats)
        results['color_lbp'] = evaluate_retrieval(combined, labels, k=k, n_queries=n_queries)

    if cnn_feats is not None:
        print("\n[Color] Evaluating Color + CNN...")
        full_color = extract_color_features_batch(images, mode='full')
        combined = combine_color_with_cnn(full_color, cnn_feats)
        results['color_cnn'] = evaluate_retrieval(combined, labels, k=k, n_queries=n_queries)

    print("\n[Color] Suite Results:")
    print(f"  {'Method':<18} {'p':>10} {'r':>10} {'map':>10}")
    print("  " + "-"*50)
    for method, m in results.items():
        print(
            f"  {method:<18} {m.get('p', m['precision']):>10.4f} "
            f"{m.get('r', m['recall']):>10.4f} {m.get('map', m['mAP']):>10.4f}"
        )

    return results
