"""
app.py
Task 7: Flask Dashboard for Image Retrieval System
"""

import os
import io
import base64
import json
import argparse
import numpy as np
import cv2
from PIL import Image
from flask import Flask, render_template, request, jsonify
from scipy.spatial.distance import cdist
from sklearn.preprocessing import normalize
from tensorflow import keras

from feature_store import load_features, load_images, load_metrics, STORE_DIR
from task1_lbp import extract_lbp_multiscale
from task3_cnn import build_pretrained_extractor
from task4_novel_features import extract_fstd
from task5_hybrid import fuse_concatenate
from task6_color_features import extract_full_color_features


app = Flask(__name__)

# ─────────────────────────────────────────────
# Global feature store (in-memory cache)
# ─────────────────────────────────────────────

DATASETS = ['cifar10', 'mnist', 'stl10']
CLASS_NAMES = {
    'cifar10': ['airplane','automobile','bird','cat','deer',
                'dog','frog','horse','ship','truck'],
    'mnist':   [str(i) for i in range(10)],
    'stl10':   ['airplane','bird','car','cat','deer',
                'dog','horse','monkey','ship','truck']
}

_cache = {}  # dataset -> method -> (features, labels, images)
_metrics_cache = {}
_encoder_cache = {}  # (dataset, method) -> keras model

# Trained encoder models saved during train_pipeline.py
MODEL_DIR = os.path.join(STORE_DIR, 'models')
os.makedirs(MODEL_DIR, exist_ok=True)


def get_cache(dataset):
    if dataset not in _cache:
        _cache[dataset] = {}
        images, labels = load_images(dataset)
        if images is None:
            return None
        _cache[dataset]['_images'] = images
        _cache[dataset]['_labels'] = labels

        for method in ['lbp', 'nn', 'dnn', 'cnn', 'fstd', 'hybrid', 'color']:
            feats, lbls = load_features(method, dataset)
            if feats is not None:
                _cache[dataset][method] = feats

        _metrics_cache[dataset] = load_metrics(dataset)

    return _cache.get(dataset)


def encode_image_b64(img_array):
    """Convert numpy image (H,W,3) uint8 to base64 PNG string."""
    if img_array.dtype != np.uint8:
        img_array = (img_array * 255).clip(0, 255).astype(np.uint8)
    # Scale up small images for display
    if img_array.shape[0] <= 32:
        img_array = cv2.resize(img_array, (128, 128), interpolation=cv2.INTER_NEAREST)
    pil_img = Image.fromarray(img_array)
    buf = io.BytesIO()
    pil_img.save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode('utf-8')


def preprocess_query_image(file_bytes):
    """Preprocess uploaded query image to 32x32x3 float32."""
    pil = Image.open(io.BytesIO(file_bytes)).convert('RGB')
    pil = pil.resize((32, 32), Image.LANCZOS)
    arr = np.array(pil, dtype=np.uint8)
    norm = arr.astype(np.float32) / 255.0
    return arr, norm


def extract_query_features(img_uint8, img_norm, method, dataset):
    """Extract features from a query image for a given method."""
    if method == 'lbp':
        return extract_lbp_multiscale(np.array([img_uint8]))[0]

    if method in ('nn', 'dnn'):
        # Autoencoder encoder expects flattened pixel vectors.
        encoder = _get_trained_encoder(dataset, method)
        if encoder is None:
            # Fallback: use pretrained CNN as a proxy (may reduce quality).
            extractor = _get_cnn_extractor()
            return extractor.predict(img_norm[np.newaxis], verbose=0)[0]

        input_dim = int(np.prod(img_norm.shape))
        x_flat = img_norm.reshape(1, input_dim).astype(np.float32)
        return encoder.predict(x_flat, verbose=0)[0]

    if method == 'cnn':
        encoder = _get_trained_encoder(dataset, 'cnn')
        if encoder is None:
            # Fallback: use pretrained CNN extractor.
            encoder = _get_cnn_extractor()
        return encoder.predict(img_norm[np.newaxis], verbose=0)[0]

    if method == 'fstd':
        return extract_fstd(img_uint8)

    if method == 'color':
        return extract_full_color_features(img_uint8)

    if method == 'hybrid':
        # CNN + FSTD
        cnn_feat = extract_query_features(img_uint8, img_norm, 'cnn', dataset)
        fstd_feat = extract_fstd(img_uint8)
        cnn_n = normalize(cnn_feat.reshape(1, -1), norm='l2')[0]
        fstd_n = normalize(fstd_feat.reshape(1, -1), norm='l2')[0]
        # Match gallery hybrid dims
        return np.concatenate([cnn_n, fstd_n])

    raise ValueError(f"Unknown method: {method}")


_cnn_extractor = None
def _get_cnn_extractor():
    global _cnn_extractor
    if _cnn_extractor is None:
        print("[App] Loading CNN pretrained extractor...")
        _cnn_extractor = build_pretrained_extractor(input_shape=(32, 32, 3), encoding_dim=256)
    return _cnn_extractor


def _get_trained_encoder(dataset, method):
    """
    Load trained encoder from disk (saved during train_pipeline.py).
    Returns a Keras model or None if not found.
    """
    key = (dataset, method)
    if key in _encoder_cache:
        return _encoder_cache[key]

    model_path = os.path.join(MODEL_DIR, f'{dataset}_{method}_encoder.keras')
    if not os.path.exists(model_path):
        _encoder_cache[key] = None
        return None

    print(f"[App] Loading trained encoder: {dataset}/{method} ...")
    model = keras.models.load_model(model_path, compile=False)
    _encoder_cache[key] = model
    return model


# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html', datasets=DATASETS)


@app.route('/api/metrics')
def api_metrics():
    dataset = request.args.get('dataset', 'cifar10')
    metrics = _metrics_cache.get(dataset) or load_metrics(dataset)
    if not metrics:
        return jsonify({'error': f'No metrics found for {dataset}. Run train_pipeline.py first.'}), 404
    return jsonify(metrics)


@app.route('/api/datasets')
def api_datasets():
    available = []
    for ds in DATASETS:
        cache = get_cache(ds)
        if cache:
            available.append({
                'name': ds,
                'n_images': len(cache['_images']),
                'methods': [m for m in cache if not m.startswith('_')]
            })
    return jsonify(available)


@app.route('/api/retrieve', methods=['POST'])
def api_retrieve():
    """
    Retrieve top-K similar images.
    Form data: (image file OR query_index), dataset, method, k
    """
    query_index = request.form.get('query_index', None)
    target_label = request.form.get('target_label', None)

    if 'image' not in request.files and query_index is None:
        return jsonify({'error': 'No image uploaded and no query_index provided'}), 400

    file = request.files['image'] if 'image' in request.files else None
    dataset = request.form.get('dataset', 'cifar10')
    method = request.form.get('method', 'cnn')
    k = int(request.form.get('k', 10))

    # Load gallery
    cache = get_cache(dataset)
    if cache is None:
        return jsonify({'error': f'Dataset {dataset} not trained. Run train_pipeline.py first.'}), 404

    if method not in cache:
        return jsonify({'error': f'Method {method} not available for {dataset}'}), 404

    gallery_feats = cache[method]
    gallery_labels = cache['_labels']
    gallery_images = cache['_images']

    # -----------------------------
    # Query feature handling
    # -----------------------------
    # If query_index is provided, we use the *exact* precomputed feature vector
    # for that gallery image. This avoids mismatches between the trained
    # encoders and any "proxy" feature extractor used for uploaded images.
    if query_index is not None:
        try:
            q_idx = int(query_index)
        except ValueError:
            return jsonify({'error': 'query_index must be an integer'}), 400

        if q_idx < 0 or q_idx >= len(gallery_labels):
            return jsonify({'error': f'query_index out of range: {q_idx}'}), 400

        query_feat = gallery_feats[q_idx]
        query_label = int(gallery_labels[q_idx])
        query_b64 = encode_image_b64(gallery_images[q_idx])

        dists = cdist(query_feat.reshape(1, -1), gallery_feats, metric='euclidean')[0]
        # Exclude self from results for a cleaner "retrieval" view.
        dists[q_idx] = np.inf

        # Optional selected/target label (used for matching+metrics).
        # Note: we do NOT filter retrieval candidates by this label, otherwise
        # precision becomes artificially 100%.
        filter_label = None
        if target_label is not None and str(target_label).strip() != '':
            try:
                filter_label = int(target_label)
            except ValueError:
                return jsonify({'error': 'target_label must be an integer'}), 400

        candidates = np.arange(len(gallery_labels))
        candidates = candidates[candidates != q_idx]

        k_use = min(k, len(candidates)) if len(candidates) > 0 else 0
        # Rank candidates by distance (true overall retrieval).
        ranked = candidates[np.argsort(dists[candidates])]
        top_idx = ranked[:k_use]

        class_names = CLASS_NAMES.get(dataset, [str(i) for i in range(10)])

        results = []
        for rank, idx in enumerate(top_idx):
            results.append({
                'rank': rank + 1,
                'index': int(idx),
                'label': int(gallery_labels[idx]),
                'class_name': class_names[int(gallery_labels[idx])],
                'distance': float(dists[idx]),
                'similarity': float(1.0 / (1.0 + dists[idx])),
                'image_b64': encode_image_b64(gallery_images[idx])
            })

        match_label = filter_label if filter_label is not None else query_label
        matched_count = sum(1 for r in results if r['label'] == match_label)
        precision = matched_count / k_use if k_use > 0 else 0.0

        total_relevant = int(np.sum(gallery_labels == match_label))
        # Exclude the query item from the relevant pool only when it shares the match label.
        if match_label == query_label:
            total_relevant = max(total_relevant - 1, 0)
        recall = matched_count / total_relevant if total_relevant > 0 else 0.0

        # Single-query AP using retrieved order.
        hits = 0
        sum_precision = 0.0
        for i, r in enumerate(results):
            if r['label'] == match_label:
                hits += 1
                sum_precision += hits / (i + 1)
        ap = (sum_precision / hits) if hits > 0 else 0.0

        # Fast terminal logging for quick analysis/debugging.
        print(
            f"[Query Metrics] dataset={dataset} method={method} k={k_use} "
            f"q_label={query_label} target={filter_label} match_label={match_label} "
            f"p={precision:.4f} r={recall:.4f} map={ap:.4f} matched={matched_count}/{k_use}"
        )

        return jsonify({
            'query_label': query_label,
            'query_image': query_b64,
            'results': results,
            'target_label': filter_label,
            'metrics': {
                'precision': round(precision, 4),
                'recall': round(recall, 4),
                'p': round(precision, 4),
                'r': round(recall, 4),
                'matched_count': int(matched_count),
                'ap': round(ap, 4),
                'map': round(ap, 4),
                'k': k_use,
                'method': method,
                'dataset': dataset
            }
        })

    # Otherwise: use uploaded image for proxy feature extraction.
    # Preprocess query
    img_bytes = file.read()
    img_uint8, img_norm = preprocess_query_image(img_bytes)

    # Extract query features
    try:
        query_feat = extract_query_features(img_uint8, img_norm, method, dataset)
    except Exception as e:
        return jsonify({'error': f'Feature extraction failed: {str(e)}'}), 500

    # Handle dimension mismatch
    d_gallery = gallery_feats.shape[1]
    d_query = query_feat.shape[0]
    if d_query != d_gallery:
        if d_query > d_gallery:
            query_feat = query_feat[:d_gallery]
        else:
            query_feat = np.pad(query_feat, (0, d_gallery - d_query))

    # Compute distances
    dists = cdist(query_feat.reshape(1, -1), gallery_feats, metric='euclidean')[0]
    top_idx = np.argsort(dists)[:k]

    class_names = CLASS_NAMES.get(dataset, [str(i) for i in range(10)])

    # Build response
    results = []
    for rank, idx in enumerate(top_idx):
        results.append({
            'rank': rank + 1,
            'index': int(idx),
            'label': int(gallery_labels[idx]),
            'class_name': class_names[int(gallery_labels[idx])],
            'distance': float(dists[idx]),
            'similarity': float(1.0 / (1.0 + dists[idx])),
            'image_b64': encode_image_b64(gallery_images[idx])
        })

    # Compute quick precision (label match)
    query_label = _infer_query_label(img_uint8, gallery_feats, gallery_labels, query_feat, k=20)
    relevant_retrieved = sum(1 for r in results if r['label'] == query_label)
    matched_count = relevant_retrieved
    precision = relevant_retrieved / k if k > 0 else 0.0
    total_relevant = int(np.sum(gallery_labels == query_label))
    recall = relevant_retrieved / total_relevant if total_relevant > 0 else 0.0

    # Average Precision (AP) for this single query, using retrieved order.
    hits = 0
    sum_precision = 0.0
    for i, r in enumerate(results):
        if r['label'] == query_label:
            hits += 1
            sum_precision += hits / (i + 1)
    ap = (sum_precision / hits) if hits > 0 else 0.0

    query_b64 = encode_image_b64(img_uint8)

    # Fast terminal logging for quick analysis/debugging.
    print(
        f"[Query Metrics] dataset={dataset} method={method} k={k} "
        f"q_label={query_label} p={precision:.4f} r={recall:.4f} map={ap:.4f}"
    )

    return jsonify({
        'query_image': query_b64,
        'results': results,
        'metrics': {
            'precision': round(precision, 4),
            'recall': round(recall, 4),
            # Aliases requested for dashboard readability
            'p': round(precision, 4),
            'r': round(recall, 4),
            'matched_count': int(matched_count),
            # map for a single query is typically represented as AP; we expose it as `map` here.
            'ap': round(ap, 4),
            'map': round(ap, 4),
            'k': k,
            'method': method,
            'dataset': dataset
        }
    })


def _infer_query_label(img_uint8, gallery_feats, gallery_labels, query_feat, k=20):
    """Infer query label by majority vote from top-K nearest neighbours."""
    dists = cdist(query_feat.reshape(1, -1), gallery_feats, metric='euclidean')[0]
    top_idx = np.argsort(dists)[:k]
    top_labels = gallery_labels[top_idx]
    counts = np.bincount(top_labels)
    return int(np.argmax(counts))


@app.route('/api/random_query')
def random_query():
    """Return a random gallery image as a query example."""
    dataset = request.args.get('dataset', 'cifar10')
    label_param = request.args.get('label', None)
    cache = get_cache(dataset)
    if cache is None:
        return jsonify({'error': 'Dataset not loaded'}), 404

    gallery_images = cache['_images']
    gallery_labels = cache['_labels']

    # If label is provided, pick a random index from that class only.
    if label_param is not None and str(label_param).strip() != '':
        try:
            label = int(label_param)
        except ValueError:
            return jsonify({'error': 'label must be an integer'}), 400

        candidates = np.where(gallery_labels == label)[0]
        if len(candidates) == 0:
            return jsonify({'error': f'No samples found for label={label} in {dataset}'}), 404

        idx = int(np.random.choice(candidates))
    else:
        idx = int(np.random.randint(len(gallery_images)))
        label = int(gallery_labels[idx])

    img = gallery_images[idx]
    class_names = CLASS_NAMES.get(dataset, [])

    return jsonify({
        'query_index': int(idx),
        'index': int(idx),  # backwards compat
        'label': label,
        'class_name': class_names[label] if label < len(class_names) else str(label),
        'image_b64': encode_image_b64(img)
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Flask Image Retrieval Dashboard')
    parser.add_argument('--port', type=int, default=5000, help='Port to bind the Flask server')
    parser.add_argument('--no-debug', action='store_true', help='Disable Flask debug mode')
    args = parser.parse_args()

    debug_enabled = not args.no_debug

    print("\n[App] Pre-loading datasets...")
    for ds in DATASETS:
        get_cache(ds)
    print(f"[App] Starting Flask server on http://localhost:{args.port} (debug={debug_enabled})")
    app.run(debug=debug_enabled, port=args.port, use_reloader=False)
