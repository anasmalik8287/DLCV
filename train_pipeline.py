"""
train_pipeline.py
Master pipeline: trains all models and extracts all features.
Run this ONCE before starting the Flask app.

Usage:
    python train_pipeline.py --dataset cifar10 --samples 3000
    python train_pipeline.py --dataset mnist --samples 3000
    python train_pipeline.py --dataset stl10 --samples 1000
    python train_pipeline.py --all --samples 3000
"""

import argparse
import numpy as np
import os

from data_loader import get_dataset
from task1_lbp import build_lbp_index, evaluate_retrieval
from task2_nn_dnn import train_and_extract
from task3_cnn import train_cnn_and_extract
from task4_novel_features import extract_fstd_batch
from task5_hybrid import evaluate_hybrid, get_hybrid_features
from task6_color_features import extract_color_features_batch, evaluate_color_suite
from feature_store import (save_features, load_features, save_images,
                            features_exist, save_metrics)


def run_pipeline(dataset_name='cifar10', max_samples=3000,
                 epochs_nn=15, epochs_cnn=20, force_retrain=False):
    print(f"\n{'='*60}")
    print(f"  IMAGE RETRIEVAL PIPELINE — {dataset_name.upper()}")
    print(f"{'='*60}\n")

    # ── Load dataset ──────────────────────────────────────────
    images, labels, images_norm, class_names = get_dataset(dataset_name, max_samples)
    save_images(dataset_name, images, labels)

    model_dir = os.path.join('./feature_store', 'models')
    os.makedirs(model_dir, exist_ok=True)

    all_metrics = {}
    k = 10
    n_queries = 150

    # ── Task 1: LBP ───────────────────────────────────────────
    print("\n[Pipeline] ── Task 1: LBP ──────────────────────────")
    if force_retrain or not features_exist('lbp', dataset_name):
        lbp_feats = build_lbp_index(images, labels, multiscale=True)
        save_features('lbp', lbp_feats, labels, dataset_name)
    else:
        lbp_feats, _ = load_features('lbp', dataset_name)

    metrics_lbp = evaluate_retrieval(lbp_feats, labels, k=k, n_queries=n_queries)
    all_metrics['LBP'] = metrics_lbp
    print(f"[Pipeline] LBP p={metrics_lbp.get('p', metrics_lbp['precision']):.4f} "
          f"r={metrics_lbp.get('r', metrics_lbp['recall']):.4f} "
          f"map={metrics_lbp.get('map', metrics_lbp['mAP']):.4f}")

    # ── Task 2: NN ────────────────────────────────────────────
    print("\n[Pipeline] ── Task 2: Shallow NN ───────────────────")
    if force_retrain or not features_exist('nn', dataset_name):
        nn_encoder_path = os.path.join(model_dir, f'{dataset_name}_nn_encoder.keras')
        nn_feats, _, _ = train_and_extract(
            images_norm, labels, model_type='nn',
            encoding_dim=128, epochs=epochs_nn, batch_size=256,
            save_path=nn_encoder_path)
        save_features('nn', nn_feats, labels, dataset_name)
    else:
        nn_feats, _ = load_features('nn', dataset_name)

    metrics_nn = evaluate_retrieval(nn_feats, labels, k=k, n_queries=n_queries)
    all_metrics['NN'] = metrics_nn
    print(f"[Pipeline] NN p={metrics_nn.get('p', metrics_nn['precision']):.4f} "
          f"r={metrics_nn.get('r', metrics_nn['recall']):.4f} "
          f"map={metrics_nn.get('map', metrics_nn['mAP']):.4f}")

    # ── Task 2: DNN ───────────────────────────────────────────
    print("\n[Pipeline] ── Task 2: Deep NN ───────────────────────")
    if force_retrain or not features_exist('dnn', dataset_name):
        dnn_encoder_path = os.path.join(model_dir, f'{dataset_name}_dnn_encoder.keras')
        dnn_feats, _, _ = train_and_extract(
            images_norm, labels, model_type='dnn',
            encoding_dim=128, epochs=epochs_nn, batch_size=256,
            save_path=dnn_encoder_path)
        save_features('dnn', dnn_feats, labels, dataset_name)
    else:
        dnn_feats, _ = load_features('dnn', dataset_name)

    metrics_dnn = evaluate_retrieval(dnn_feats, labels, k=k, n_queries=n_queries)
    all_metrics['DNN'] = metrics_dnn
    print(f"[Pipeline] DNN p={metrics_dnn.get('p', metrics_dnn['precision']):.4f} "
          f"r={metrics_dnn.get('r', metrics_dnn['recall']):.4f} "
          f"map={metrics_dnn.get('map', metrics_dnn['mAP']):.4f}")

    # ── Task 3: CNN ───────────────────────────────────────────
    print("\n[Pipeline] ── Task 3: CNN ────────────────────────────")
    if force_retrain or not features_exist('cnn', dataset_name):
        cnn_encoder_path = os.path.join(model_dir, f'{dataset_name}_cnn_encoder.keras')
        cnn_feats, _, _ = train_cnn_and_extract(
            images_norm, labels,
            encoding_dim=256, epochs=epochs_cnn,
            batch_size=64, use_pretrained=True,  # improves feature quality vs reconstruction-only
            save_path=cnn_encoder_path)
        save_features('cnn', cnn_feats, labels, dataset_name)
    else:
        cnn_feats, _ = load_features('cnn', dataset_name)

    metrics_cnn = evaluate_retrieval(cnn_feats, labels, k=k, n_queries=n_queries)
    all_metrics['CNN'] = metrics_cnn
    print(f"[Pipeline] CNN p={metrics_cnn.get('p', metrics_cnn['precision']):.4f} "
          f"r={metrics_cnn.get('r', metrics_cnn['recall']):.4f} "
          f"map={metrics_cnn.get('map', metrics_cnn['mAP']):.4f}")

    # ── Task 4: FSTD (Novel) ──────────────────────────────────
    print("\n[Pipeline] ── Task 4: FSTD Novel Features ───────────")
    if force_retrain or not features_exist('fstd', dataset_name):
        fstd_feats = extract_fstd_batch(images)
        save_features('fstd', fstd_feats, labels, dataset_name)
    else:
        fstd_feats, _ = load_features('fstd', dataset_name)

    metrics_fstd = evaluate_retrieval(fstd_feats, labels, k=k, n_queries=n_queries)
    all_metrics['FSTD'] = metrics_fstd
    print(f"[Pipeline] FSTD p={metrics_fstd.get('p', metrics_fstd['precision']):.4f} "
          f"r={metrics_fstd.get('r', metrics_fstd['recall']):.4f} "
          f"map={metrics_fstd.get('map', metrics_fstd['mAP']):.4f}")

    # ── Task 5: Hybrid ────────────────────────────────────────
    print("\n[Pipeline] ── Task 5: Hybrid CNN + FSTD ─────────────")
    if force_retrain or not features_exist('hybrid', dataset_name):
        hybrid_results = evaluate_hybrid(cnn_feats, fstd_feats, labels,
                                         k=k, n_queries=n_queries)
        hybrid_feats = get_hybrid_features(cnn_feats, fstd_feats, strategy='concat')
        save_features('hybrid', hybrid_feats, labels, dataset_name)
        all_metrics['Hybrid'] = hybrid_results['concat']
    else:
        hybrid_feats, _ = load_features('hybrid', dataset_name)
        metrics_hybrid = evaluate_retrieval(hybrid_feats, labels, k=k, n_queries=n_queries)
        all_metrics['Hybrid'] = metrics_hybrid
    metrics_hybrid_final = all_metrics['Hybrid']
    print(f"[Pipeline] Hybrid p={metrics_hybrid_final.get('p', metrics_hybrid_final['precision']):.4f} "
          f"r={metrics_hybrid_final.get('r', metrics_hybrid_final['recall']):.4f} "
          f"map={metrics_hybrid_final.get('map', metrics_hybrid_final['mAP']):.4f}")

    # ── Task 6: Colour Features ────────────────────────────────
    print("\n[Pipeline] ── Task 6: Colour Features ───────────────")
    if force_retrain or not features_exist('color', dataset_name):
        color_feats = extract_color_features_batch(images, mode='full')
        save_features('color', color_feats, labels, dataset_name)
    else:
        color_feats, _ = load_features('color', dataset_name)

    metrics_color = evaluate_retrieval(color_feats, labels, k=k, n_queries=n_queries)
    all_metrics['Color'] = metrics_color
    print(f"[Pipeline] Color p={metrics_color.get('p', metrics_color['precision']):.4f} "
          f"r={metrics_color.get('r', metrics_color['recall']):.4f} "
          f"map={metrics_color.get('map', metrics_color['mAP']):.4f}")

    # ── Save all metrics ──────────────────────────────────────
    save_metrics(all_metrics, dataset_name)

    # ── Summary ───────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  FINAL SUMMARY — {dataset_name.upper()}")
    print(f"{'='*60}")
    print(f"  {'Method':<12} {'p':>10} {'r':>10} {'map':>10}")
    print(f"  {'-'*48}")
    for method, m in all_metrics.items():
        print(f"  {method:<12} {m.get('p', m['precision']):>10.4f} "
              f"{m.get('r', m['recall']):>10.4f} {m.get('map', m['mAP']):>10.4f}")
    print(f"{'='*60}\n")

    return all_metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Image Retrieval Training Pipeline')
    parser.add_argument('--dataset', type=str, default='cifar10',
                        choices=['cifar10', 'mnist', 'stl10'])
    parser.add_argument('--all', action='store_true', help='Run all datasets')
    parser.add_argument('--samples', type=int, default=3000)
    parser.add_argument('--force', action='store_true', help='Force retrain all')
    parser.add_argument('--epochs_nn', type=int, default=15)
    parser.add_argument('--epochs_cnn', type=int, default=20)
    args = parser.parse_args()

    datasets = ['cifar10', 'mnist', 'stl10'] if args.all else [args.dataset]
    for ds in datasets:
        run_pipeline(
            dataset_name=ds,
            max_samples=args.samples,
            epochs_nn=args.epochs_nn,
            epochs_cnn=args.epochs_cnn,
            force_retrain=args.force
        )
    print("\n[Pipeline] All done! Run: python app.py")
