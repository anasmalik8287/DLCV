"""
data_loader.py
Handles loading and preprocessing of CIFAR-10, MNIST, and STL-10 datasets.
STL-10 justification: STL-10 contains 96x96 high-resolution real-world images
across 10 classes, making it a challenging benchmark that tests generalization
of retrieval systems beyond low-resolution datasets.
"""

import numpy as np
import os
import pickle
import tarfile
import urllib.request
from tensorflow.keras.datasets import cifar10, mnist
from tensorflow.keras.utils import to_categorical


def load_cifar10(max_samples=5000):
    """Load and preprocess CIFAR-10."""
    print("[DataLoader] Loading CIFAR-10...")
    (x_train, y_train), (x_test, y_test) = cifar10.load_data()
    x = np.concatenate([x_train, x_test], axis=0)
    y = np.concatenate([y_train, y_test], axis=0).flatten()
    x = x[:max_samples]
    y = y[:max_samples]
    x_norm = x.astype(np.float32) / 255.0
    class_names = ['airplane','automobile','bird','cat','deer',
                   'dog','frog','horse','ship','truck']
    print(f"[DataLoader] CIFAR-10 loaded: {x.shape}, labels: {y.shape}")
    return x, y, x_norm, class_names


def load_mnist(max_samples=5000):
    """Load and preprocess MNIST — resized to 32x32x3 for consistency."""
    print("[DataLoader] Loading MNIST...")
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    x = np.concatenate([x_train, x_test], axis=0)
    y = np.concatenate([y_train, y_test], axis=0)
    x = x[:max_samples]
    y = y[:max_samples]
    # Expand to 3-channel 32x32
    import cv2
    x_resized = np.array([cv2.resize(img, (32, 32)) for img in x])
    x_resized = np.stack([x_resized]*3, axis=-1)  # grayscale -> 3ch
    x_norm = x_resized.astype(np.float32) / 255.0
    class_names = [str(i) for i in range(10)]
    print(f"[DataLoader] MNIST loaded: {x_resized.shape}, labels: {y.shape}")
    return x_resized, y, x_norm, class_names


def load_stl10(data_dir='./data/stl10', max_samples=2000):
    """
    Load STL-10 dataset. Downloads if not present.
    STL-10: 96x96 RGB images, 10 classes — justification in report.
    Resized to 32x32 for uniform pipeline.
    """
    import cv2
    os.makedirs(data_dir, exist_ok=True)
    bin_path = os.path.join(data_dir, 'stl10_binary', 'train_X.bin')
    label_path = os.path.join(data_dir, 'stl10_binary', 'train_y.bin')

    if not os.path.exists(bin_path):
        print("[DataLoader] Downloading STL-10 (~2.5GB)... This may take a while.")
        url = 'http://ai.stanford.edu/~acoates/stl10/stl10_binary.tar.gz'
        tar_path = os.path.join(data_dir, 'stl10_binary.tar.gz')
        urllib.request.urlretrieve(url, tar_path)
        with tarfile.open(tar_path) as tar:
            tar.extractall(data_dir)
        print("[DataLoader] STL-10 downloaded and extracted.")

    print("[DataLoader] Loading STL-10 from binary...")
    with open(bin_path, 'rb') as f:
        data = np.fromfile(f, dtype=np.uint8)
    images = data.reshape(-1, 3, 96, 96).transpose(0, 2, 3, 1)

    with open(label_path, 'rb') as f:
        labels = np.fromfile(f, dtype=np.uint8) - 1  # 0-indexed

    images = images[:max_samples]
    labels = labels[:max_samples]

    # Resize to 32x32 for uniform pipeline
    x_resized = np.array([cv2.resize(img, (32, 32)) for img in images])
    x_norm = x_resized.astype(np.float32) / 255.0

    class_names = ['airplane','bird','car','cat','deer',
                   'dog','horse','monkey','ship','truck']
    print(f"[DataLoader] STL-10 loaded: {x_resized.shape}, labels: {labels.shape}")
    return x_resized, labels, x_norm, class_names


def get_dataset(name='cifar10', max_samples=5000):
    """Unified dataset getter."""
    if name == 'cifar10':
        return load_cifar10(max_samples)
    elif name == 'mnist':
        return load_mnist(max_samples)
    elif name == 'stl10':
        return load_stl10(max_samples=max_samples)
    else:
        raise ValueError(f"Unknown dataset: {name}")
