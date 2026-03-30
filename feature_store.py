"""
feature_store.py
Manages saving, loading, and caching of all feature sets.
Avoids recomputing expensive features on each run.
"""

import os
import numpy as np
import pickle


STORE_DIR = './feature_store'
os.makedirs(STORE_DIR, exist_ok=True)


def save_features(name, features, labels, dataset):
    """Save features and labels to disk."""
    path = os.path.join(STORE_DIR, f'{dataset}_{name}.npz')
    np.savez_compressed(path, features=features, labels=labels)
    print(f"[Store] Saved {name} features for {dataset}: {features.shape} → {path}")


def load_features(name, dataset):
    """Load features from disk. Returns (features, labels) or None."""
    path = os.path.join(STORE_DIR, f'{dataset}_{name}.npz')
    if os.path.exists(path):
        data = np.load(path)
        print(f"[Store] Loaded {name} features for {dataset}: {data['features'].shape}")
        return data['features'], data['labels']
    return None, None


def save_images(dataset, images, labels):
    """Save raw images for Flask app to display."""
    path = os.path.join(STORE_DIR, f'{dataset}_images.npz')
    np.savez_compressed(path, images=images, labels=labels)
    print(f"[Store] Saved {dataset} images: {images.shape}")


def load_images(dataset):
    """Load raw images."""
    path = os.path.join(STORE_DIR, f'{dataset}_images.npz')
    if os.path.exists(path):
        data = np.load(path)
        return data['images'], data['labels']
    return None, None


def save_metrics(all_metrics, dataset):
    """Save evaluation metrics dict."""
    path = os.path.join(STORE_DIR, f'{dataset}_metrics.pkl')
    with open(path, 'wb') as f:
        pickle.dump(all_metrics, f)
    print(f"[Store] Saved metrics for {dataset}")


def load_metrics(dataset):
    """Load metrics dict."""
    path = os.path.join(STORE_DIR, f'{dataset}_metrics.pkl')
    if os.path.exists(path):
        with open(path, 'rb') as f:
            return pickle.load(f)
    return {}


def features_exist(name, dataset):
    path = os.path.join(STORE_DIR, f'{dataset}_{name}.npz')
    return os.path.exists(path)
