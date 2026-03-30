"""
task1_lbp.py
Task 1: Classical Retrieval using Local Binary Patterns (LBP)
Feature: fi = LBP(Ii)
"""

import numpy as np
from skimage.feature import local_binary_pattern
from scipy.spatial.distance import cdist
import cv2


# ─────────────────────────────────────────────
# LBP Feature Extraction
# ─────────────────────────────────────────────

def extract_lbp_features(images, radius=1, n_points=8, method='uniform'):
    """
    Extract LBP histogram features from a batch of images.
    Args:
        images : np.ndarray  shape (N, H, W, 3), uint8 or float [0,1]
        radius : LBP radius
        n_points: sampling points on circle
        method  : LBP method ('uniform', 'default', 'ror', 'var')
    Returns:
        features: np.ndarray shape (N, n_bins)
    """
    n_bins = n_points + 2 if method == 'uniform' else 2 ** n_points
    features = []

    for img in images:
        # Convert to uint8 if float
        if img.dtype != np.uint8:
            img = (img * 255).astype(np.uint8)

        # Convert to grayscale for LBP
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

        lbp = local_binary_pattern(gray, n_points, radius, method=method)
        hist, _ = np.histogram(lbp.ravel(), bins=n_bins,
                               range=(0, n_bins), density=True)
        features.append(hist)

    return np.array(features, dtype=np.float32)


def extract_lbp_multiscale(images):
    """
    Multi-scale LBP: concatenate features at 3 scales.
    Improves robustness to texture scale variation.
    """
    f1 = extract_lbp_features(images, radius=1, n_points=8)
    f2 = extract_lbp_features(images, radius=2, n_points=16)
    f3 = extract_lbp_features(images, radius=3, n_points=24)
    return np.concatenate([f1, f2, f3], axis=1)


# ─────────────────────────────────────────────
# Retrieval System
# ─────────────────────────────────────────────

def retrieve_topk(query_feat, gallery_feats, gallery_labels, query_label,
                  k=10, metric='euclidean'):
    """
    Retrieve top-K similar images from gallery.
    Returns: (indices, distances, labels)
    """
    dists = cdist(query_feat.reshape(1, -1), gallery_feats, metric=metric)[0]
    sorted_idx = np.argsort(dists)
    # Exclude the query itself if it's in the gallery
    sorted_idx = sorted_idx[sorted_idx != np.where(
        np.all(gallery_feats == query_feat, axis=1))[0][0] 
        if len(np.where(np.all(gallery_feats == query_feat, axis=1))[0]) > 0 
        else -1][:k]
    top_idx = sorted_idx[:k]
    return top_idx, dists[top_idx], gallery_labels[top_idx]


def retrieve_topk_safe(query_feat, gallery_feats, gallery_labels, k=10, metric='euclidean'):
    """Safe retrieval — no self-exclusion needed (used when query not in gallery)."""
    dists = cdist(query_feat.reshape(1, -1), gallery_feats, metric=metric)[0]
    top_idx = np.argsort(dists)[:k]
    return top_idx, dists[top_idx], gallery_labels[top_idx]


# ─────────────────────────────────────────────
# Evaluation Metrics
# ─────────────────────────────────────────────

def compute_precision_recall(retrieved_labels, true_label, total_relevant):
    """
    Compute precision and recall for a single query.
    """
    relevant_retrieved = np.sum(retrieved_labels == true_label)
    precision = relevant_retrieved / len(retrieved_labels) if len(retrieved_labels) > 0 else 0
    recall = relevant_retrieved / total_relevant if total_relevant > 0 else 0
    return precision, recall


def compute_average_precision(retrieved_labels, true_label):
    """
    Compute Average Precision (AP) for a single query.
    """
    hits = 0
    sum_precision = 0
    for i, label in enumerate(retrieved_labels):
        if label == true_label:
            hits += 1
            sum_precision += hits / (i + 1)
    if hits == 0:
        return 0.0
    return sum_precision / hits


def evaluate_retrieval(features, labels, k=10, metric='euclidean', n_queries=200):
    """
    Evaluate retrieval over n_queries random queries.
    Returns: dict with mean precision, recall, mAP
    """
    n = len(features)
    indices = np.random.choice(n, min(n_queries, n), replace=False)

    precisions, recalls, aps = [], [], []

    for idx in indices:
        query_feat = features[idx]
        true_label = labels[idx]
        total_relevant = np.sum(labels == true_label) - 1  # exclude self

        dists = cdist(query_feat.reshape(1, -1), features, metric=metric)[0]
        dists[idx] = np.inf  # exclude self
        top_idx = np.argsort(dists)[:k]
        retrieved_labels = labels[top_idx]

        p, r = compute_precision_recall(retrieved_labels, true_label, total_relevant)
        ap = compute_average_precision(retrieved_labels, true_label)

        precisions.append(p)
        recalls.append(r)
        aps.append(ap)

    precisions_np = np.array(precisions, dtype=np.float32)
    recalls_np = np.array(recalls, dtype=np.float32)
    aps_np = np.array(aps, dtype=np.float32)

    return {
        # Backwards-compatible keys
        'precision': float(np.mean(precisions_np)),  # precision@k (mean over queries)
        'recall': float(np.mean(recalls_np)),        # recall@k (per query, averaged)
        'mAP': float(np.mean(aps_np)),              # mean average precision over queries
        # Requested aliases for clearer dashboard labels
        'p': float(np.mean(precisions_np)),         # p = precision@k (mean)
        'map': float(np.mean(aps_np)),             # map = mAP
        'r': float(np.mean(recalls_np)),           # r = recall@k (mean)
        # Extra stats to explain "mean looks good but single query is low"
        'p_median': float(np.median(precisions_np)),
        'p_min': float(np.min(precisions_np)) if precisions_np.size else 0.0,
        'p_max': float(np.max(precisions_np)) if precisions_np.size else 0.0,
        'r_median': float(np.median(recalls_np)),
        'r_min': float(np.min(recalls_np)) if recalls_np.size else 0.0,
        'r_max': float(np.max(recalls_np)) if recalls_np.size else 0.0,
    }


# ─────────────────────────────────────────────
# Main training entry
# ─────────────────────────────────────────────

def build_lbp_index(images, labels, multiscale=True):
    """Build and return LBP feature index."""
    print("[LBP] Extracting features...")
    if multiscale:
        feats = extract_lbp_multiscale(images)
    else:
        feats = extract_lbp_features(images)
    print(f"[LBP] Feature shape: {feats.shape}")
    return feats
