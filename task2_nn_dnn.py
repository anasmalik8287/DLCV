"""
task2_nn_dnn.py
Task 2: Retrieval using Shallow NN and Deep NN
fi = NN(Ii)  /  fi = DNN(Ii)

Critical analysis:
- NN: Single hidden layer, limited representational power
- DNN: Multiple layers, can learn hierarchical features
- Both lack spatial invariance → CNN addresses this in Task 3
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from task1_lbp import evaluate_retrieval


# ─────────────────────────────────────────────
# Autoencoder-based feature learning
# ─────────────────────────────────────────────

def build_nn_autoencoder(input_dim, encoding_dim=128):
    """
    Shallow NN Autoencoder: 1 hidden encoder layer.
    fi = NN(Ii) — flattened input, single hidden layer bottleneck.
    """
    inp = keras.Input(shape=(input_dim,), name='input')
    # Encoder
    x = layers.Dense(512, activation='relu', name='enc_hidden')(inp)
    encoded = layers.Dense(encoding_dim, activation='relu', name='bottleneck')(x)
    # Decoder
    x = layers.Dense(512, activation='relu', name='dec_hidden')(encoded)
    out = layers.Dense(input_dim, activation='sigmoid', name='output')(x)

    autoencoder = Model(inp, out, name='NN_Autoencoder')
    encoder = Model(inp, encoded, name='NN_Encoder')
    autoencoder.compile(optimizer='adam', loss='mse')
    return autoencoder, encoder


def build_dnn_autoencoder(input_dim, encoding_dim=128):
    """
    Deep NN Autoencoder: 3 hidden encoder layers — deeper hierarchy.
    fi = DNN(Ii) — learns progressively abstract representations.
    """
    inp = keras.Input(shape=(input_dim,), name='input')
    # Deep Encoder
    x = layers.Dense(1024, activation='relu', name='enc1')(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(512, activation='relu', name='enc2')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation='relu', name='enc3')(x)
    encoded = layers.Dense(encoding_dim, activation='relu', name='bottleneck')(x)
    # Deep Decoder
    x = layers.Dense(256, activation='relu', name='dec3')(encoded)
    x = layers.Dense(512, activation='relu', name='dec2')(x)
    x = layers.Dense(1024, activation='relu', name='dec1')(x)
    out = layers.Dense(input_dim, activation='sigmoid', name='output')(x)

    autoencoder = Model(inp, out, name='DNN_Autoencoder')
    encoder = Model(inp, encoded, name='DNN_Encoder')
    autoencoder.compile(optimizer='adam', loss='mse')
    return autoencoder, encoder


# ─────────────────────────────────────────────
# Training & Feature Extraction
# ─────────────────────────────────────────────

def train_and_extract(images_norm, labels, model_type='nn',
                      encoding_dim=128, epochs=20, batch_size=256,
                      save_path=None):
    """
    Train autoencoder and extract bottleneck features.
    Args:
        images_norm: float32 images [0,1], shape (N,H,W,3)
        model_type  : 'nn' or 'dnn'
        save_path   : optional path to save encoder weights
    Returns:
        features: (N, encoding_dim)
        metrics : dict with precision/recall/mAP
    """
    N, H, W, C = images_norm.shape
    input_dim = H * W * C
    x_flat = images_norm.reshape(N, input_dim).astype(np.float32)

    if model_type == 'nn':
        autoencoder, encoder = build_nn_autoencoder(input_dim, encoding_dim)
    else:
        autoencoder, encoder = build_dnn_autoencoder(input_dim, encoding_dim)

    print(f"[{model_type.upper()}] Training autoencoder for {epochs} epochs...")
    autoencoder.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5)
    ]

    history = autoencoder.fit(
        x_flat, x_flat,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        callbacks=callbacks,
        verbose=1
    )

    print(f"[{model_type.upper()}] Extracting features...")
    features = encoder.predict(x_flat, batch_size=batch_size, verbose=0)

    if save_path:
        encoder.save(save_path)
        print(f"[{model_type.upper()}] Encoder saved to {save_path}")

    return features, encoder, history


# ─────────────────────────────────────────────
# Analysis: Why NN vs DNN differs
# ─────────────────────────────────────────────

ANALYSIS = """
WHY LEARNED FEATURES DIFFER FROM HANDCRAFTED (LBP):
------------------------------------------------------
1. LBP computes fixed texture micro-patterns based on pixel thresholding.
   It captures local circular neighbourhood structure but ignores semantics.
2. NN/DNN features are learned end-to-end from data — the network discovers
   what statistics are useful for reconstruction, implicitly capturing class
   structure without being told what to look for.
3. LBP is deterministic and interpretable; NN features are distributed
   representations difficult to visualise but semantically richer.

WHERE NN FAILS COMPARED TO CNN:
---------------------------------
1. Spatial invariance: NN treats the image as a flat vector — all spatial
   relationships are lost. Shifting a feature by 1 pixel creates a
   completely different flat representation.
2. Parameter efficiency: NN requires a separate weight for every pixel-position
   pair. CNN reuses the same filter across all positions (weight sharing).
3. Hierarchical feature learning: CNN stacks convolutions to build
   edges → textures → parts → objects. NN can only learn global correlations.
4. Translation equivariance: CNN detects a feature regardless of WHERE
   in the image it appears. NN has no such property.
"""
