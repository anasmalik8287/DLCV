"""
task5_hybrid.py
Task 5: Hybrid Retrieval Model
fi = [fCNN || fProposed]          (concatenation)
fi = λ·fCNN + (1-λ)·fProposed    (weighted fusion)

Analyses whether fusion improves retrieval over individual methods.
"""

import numpy as np
from task1_lbp import evaluate_retrieval
from scipy.spatial.distance import cdist
from sklearn.preprocessing import normalize


# ─────────────────────────────────────────────
# Feature Fusion Strategies
# ─────────────────────────────────────────────

def fuse_concatenate(feat_cnn, feat_proposed):
    """
    Concatenation fusion: fi = [fCNN || fProposed]
    Both feature sets L2-normalised before concat to equalise scales.
    """
    f1 = normalize(feat_cnn, norm='l2')
    f2 = normalize(feat_proposed, norm='l2')
    fused = np.concatenate([f1, f2], axis=1)
    return fused.astype(np.float32)


def fuse_weighted(feat_cnn, feat_proposed, lam=0.5):
    """
    Weighted fusion: fi = λ·fCNN + (1-λ)·fProposed
    Features projected to same dimension via PCA if needed.
    Both L2-normalised first.

    Args:
        lam: weight for CNN features [0, 1]
    """
    f1 = normalize(feat_cnn, norm='l2')
    f2 = normalize(feat_proposed, norm='l2')

    # Match dimensions via zero-padding or PCA truncation
    d1, d2 = f1.shape[1], f2.shape[1]
    if d1 != d2:
        d_min = min(d1, d2)
        f1 = f1[:, :d_min]
        f2 = f2[:, :d_min]

    fused = lam * f1 + (1 - lam) * f2
    return fused.astype(np.float32)


def fuse_pca_concat(feat_cnn, feat_proposed, n_components=128):
    """
    PCA-reduced concatenation: reduce each to n_components, then concat.
    Reduces dimensionality while preserving variance.
    """
    from sklearn.decomposition import PCA

    pca1 = PCA(n_components=min(n_components, feat_cnn.shape[1]))
    pca2 = PCA(n_components=min(n_components, feat_proposed.shape[1]))

    f1 = pca1.fit_transform(normalize(feat_cnn, norm='l2'))
    f2 = pca2.fit_transform(normalize(feat_proposed, norm='l2'))
    fused = np.concatenate([f1, f2], axis=1)
    return fused.astype(np.float32)


# ─────────────────────────────────────────────
# Lambda Search
# ─────────────────────────────────────────────

def find_best_lambda(feat_cnn, feat_proposed, labels,
                     lambdas=None, k=10, n_queries=100):
    """
    Grid search over λ to find best weighted fusion weight.
    Returns best_lambda, all results dict.
    """
    if lambdas is None:
        lambdas = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    print("[Hybrid] Searching for best lambda...")
    results = {}
    best_map = -1
    best_lam = 0.5

    for lam in lambdas:
        fused = fuse_weighted(feat_cnn, feat_proposed, lam)
        metrics = evaluate_retrieval(fused, labels, k=k, n_queries=n_queries)
        results[lam] = metrics
        print(
            f"  λ={lam:.1f} → map={metrics.get('map', metrics['mAP']):.4f}  "
            f"p={metrics.get('p', metrics['precision']):.4f}  r={metrics.get('r', metrics['recall']):.4f}"
        )
        if metrics['mAP'] > best_map:
            best_map = metrics['mAP']
            best_lam = lam

    print(f"[Hybrid] Best λ={best_lam} with mAP={best_map:.4f}")
    return best_lam, results


# ─────────────────────────────────────────────
# Full Hybrid Evaluation
# ─────────────────────────────────────────────

def evaluate_hybrid(feat_cnn, feat_proposed, labels,
                    k=10, n_queries=200):
    """
    Evaluate all fusion strategies and compare.
    Returns dict of method → metrics.
    """
    results = {}

    print("\n[Hybrid] Evaluating CONCATENATION fusion...")
    f_concat = fuse_concatenate(feat_cnn, feat_proposed)
    results['concat'] = evaluate_retrieval(f_concat, labels, k=k, n_queries=n_queries)

    print("\n[Hybrid] Evaluating WEIGHTED fusion (λ=0.5)...")
    f_weighted = fuse_weighted(feat_cnn, feat_proposed, lam=0.5)
    results['weighted_0.5'] = evaluate_retrieval(f_weighted, labels, k=k, n_queries=n_queries)

    print("\n[Hybrid] Evaluating PCA-CONCAT fusion...")
    f_pca = fuse_pca_concat(feat_cnn, feat_proposed)
    results['pca_concat'] = evaluate_retrieval(f_pca, labels, k=k, n_queries=n_queries)

    # Individual baselines for comparison
    print("\n[Hybrid] CNN baseline...")
    results['cnn_only'] = evaluate_retrieval(
        normalize(feat_cnn, norm='l2'), labels, k=k, n_queries=n_queries)

    print("\n[Hybrid] FSTD baseline...")
    results['fstd_only'] = evaluate_retrieval(
        normalize(feat_proposed, norm='l2'), labels, k=k, n_queries=n_queries)

    print("\n[Hybrid] Results summary:")
    print(f"  {'Method':<20} {'p':>10} {'r':>10} {'map':>10}")
    print("  " + "-"*52)
    for method, m in results.items():
        print(
            f"  {method:<20} {m.get('p', m['precision']):>10.4f} "
            f"{m.get('r', m['recall']):>10.4f} {m.get('map', m['mAP']):>10.4f}"
        )

    return results


def get_hybrid_features(feat_cnn, feat_proposed, strategy='concat', lam=0.5):
    """Get fused features for use in retrieval."""
    if strategy == 'concat':
        return fuse_concatenate(feat_cnn, feat_proposed)
    elif strategy == 'weighted':
        return fuse_weighted(feat_cnn, feat_proposed, lam)
    elif strategy == 'pca_concat':
        return fuse_pca_concat(feat_cnn, feat_proposed)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
