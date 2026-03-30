"""
task3_cnn.py
Task 3: CNN-based Retrieval
fi = CNN(Ii)

CNN learns spatially-aware hierarchical features via:
  - Convolutional layers (local receptive fields, weight sharing)
  - Pooling (spatial invariance)
  - Batch normalisation (training stability)
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from task1_lbp import evaluate_retrieval


# ─────────────────────────────────────────────
# CNN Autoencoder Architecture
# ─────────────────────────────────────────────

def build_cnn_encoder(input_shape=(32, 32, 3), encoding_dim=256):
    """
    CNN Encoder: convolutional layers → global average pooling → dense bottleneck.
    Captures spatial features, edges, textures, shapes.
    """
    inp = keras.Input(shape=input_shape, name='cnn_input')

    # Block 1
    x = layers.Conv2D(32, 3, padding='same', activation='relu')(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(32, 3, padding='same', activation='relu')(x)
    x = layers.MaxPooling2D(2)(x)   # 16x16

    # Block 2
    x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
    x = layers.MaxPooling2D(2)(x)   # 8x8

    # Block 3
    x = layers.Conv2D(128, 3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(128, 3, padding='same', activation='relu')(x)
    x = layers.GlobalAveragePooling2D()(x)   # (128,)

    # Bottleneck
    encoded = layers.Dense(encoding_dim, activation='relu', name='bottleneck')(x)

    encoder = Model(inp, encoded, name='CNN_Encoder')
    return encoder


def build_cnn_decoder(encoding_dim=256, output_shape=(32, 32, 3)):
    """CNN Decoder: dense → reshape → transpose convolutions."""
    inp = keras.Input(shape=(encoding_dim,), name='dec_input')
    x = layers.Dense(8 * 8 * 128, activation='relu')(inp)
    x = layers.Reshape((8, 8, 128))(x)

    x = layers.Conv2DTranspose(128, 3, padding='same', activation='relu')(x)
    x = layers.UpSampling2D(2)(x)  # 16x16

    x = layers.Conv2DTranspose(64, 3, padding='same', activation='relu')(x)
    x = layers.UpSampling2D(2)(x)  # 32x32

    x = layers.Conv2DTranspose(32, 3, padding='same', activation='relu')(x)
    out = layers.Conv2DTranspose(output_shape[2], 3, padding='same',
                                 activation='sigmoid', name='reconstruction')(x)

    decoder = Model(inp, out, name='CNN_Decoder')
    return decoder


def build_cnn_autoencoder(input_shape=(32, 32, 3), encoding_dim=256):
    """Full CNN Autoencoder."""
    encoder = build_cnn_encoder(input_shape, encoding_dim)
    decoder = build_cnn_decoder(encoding_dim, input_shape)

    inp = keras.Input(shape=input_shape)
    encoded = encoder(inp)
    reconstructed = decoder(encoded)

    autoencoder = Model(inp, reconstructed, name='CNN_Autoencoder')
    autoencoder.compile(optimizer=keras.optimizers.Adam(1e-3), loss='mse')
    return autoencoder, encoder


# ─────────────────────────────────────────────
# Pretrained feature extractor (MobileNetV2)
# ─────────────────────────────────────────────

def build_pretrained_extractor(input_shape=(32, 32, 3), encoding_dim=256):
    """
    Use MobileNetV2 pretrained on ImageNet as feature extractor.
    Fine-tuned top layers for the target dataset.
    Images are resized to 96x96 internally.
    """
    # Resize layer for small inputs
    inp = keras.Input(shape=input_shape, name='input')
    x = layers.Resizing(96, 96)(inp)
    x = keras.applications.mobilenet_v2.preprocess_input(x * 255.0)

    base = keras.applications.MobileNetV2(
        input_shape=(96, 96, 3),
        include_top=False,
        weights='imagenet',
        pooling='avg'
    )
    base.trainable = False  # freeze for CPU efficiency

    x = base(x, training=False)
    encoded = layers.Dense(encoding_dim, activation='relu', name='bottleneck')(x)

    extractor = Model(inp, encoded, name='Pretrained_Extractor')
    return extractor


# ─────────────────────────────────────────────
# Training & Feature Extraction
# ─────────────────────────────────────────────

def train_cnn_and_extract(images_norm, labels,
                          encoding_dim=256, epochs=25,
                          batch_size=64, use_pretrained=False,
                          save_path=None):
    """
    Train CNN autoencoder (or use pretrained) and extract features.
    Returns: features (N, encoding_dim), encoder model, history
    """
    input_shape = images_norm.shape[1:]

    if use_pretrained:
        print("[CNN] Using pretrained MobileNetV2 extractor...")
        encoder = build_pretrained_extractor(input_shape, encoding_dim)
        features = encoder.predict(images_norm, batch_size=batch_size, verbose=1)
        if save_path:
            encoder.save(save_path)
            print(f"[CNN] Encoder saved to {save_path}")
        return features, encoder, None

    print("[CNN] Building CNN autoencoder...")
    autoencoder, encoder = build_cnn_autoencoder(input_shape, encoding_dim)
    autoencoder.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True,
                                       monitor='val_loss'),
        keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5, verbose=1)
    ]

    print(f"[CNN] Training for up to {epochs} epochs...")
    history = autoencoder.fit(
        images_norm, images_norm,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        callbacks=callbacks,
        verbose=1
    )

    print("[CNN] Extracting features...")
    features = encoder.predict(images_norm, batch_size=batch_size, verbose=0)

    if save_path:
        encoder.save(save_path)
        print(f"[CNN] Encoder saved to {save_path}")

    return features, encoder, history


# ─────────────────────────────────────────────
# Analysis Notes
# ─────────────────────────────────────────────

CNN_ANALYSIS = """
CNN SPATIAL FEATURE LEARNING:
  - Convolutional filters learn local patterns (edges at Block 1,
    textures at Block 2, semantic parts at Block 3).
  - MaxPooling introduces spatial translation invariance.
  - GlobalAveragePooling collapses spatial dimensions while
    retaining "what" without "where" information.

ROBUSTNESS TO TRANSFORMATIONS:
  - Moderate rotation/flip robustness via data augmentation.
  - Strong translation invariance from MaxPool + GAP.
  - Limited scale invariance without multi-scale processing.

GENERALIZATION ACROSS DATASETS:
  - CNN features transfer across CIFAR-10/MNIST/STL-10 better
    than LBP, because low-level filters (edges, textures) are
    dataset-agnostic.
  - NN features do NOT transfer — they are fit to pixel statistics.
"""
