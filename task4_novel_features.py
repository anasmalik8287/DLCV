"""
task4_novel_features.py
Task 4: Novel Feature Extraction — FSTD (Frequency-Spatial-Texture Descriptor)

ORIGINAL METHOD — FSTD (Frequency-Spatial-Texture Descriptor)
=================================================================
Mathematical Formulation:
  Let I be an input image of size H×W×3.

  Step 1 — Frequency Component (F):
    F = |FFT2(gray(I))| → log(1 + |FFT2|)
    Divided into 4 radial frequency bands:
      F_bands = [mean(|FFT| in ring_k) for k in {DC, low, mid, high}]
    Captures global frequency energy distribution.

  Step 2 — Spatial Gradient Orientation Histogram (S):
    G_x = Sobel_x(gray(I)), G_y = Sobel_y(gray(I))
    magnitude M = sqrt(G_x² + G_y²)
    orientation θ = arctan2(G_y, G_x)
    Weighted histogram of θ with weights M, 8 bins
    Captures edge orientation statistics (like a global HOG).

  Step 3 — Multi-Channel Texture (T):
    For each channel c ∈ {R, G, B}:
      T_c = LBP(c, radius=1, n_points=8) histogram (10 bins)
    T = [T_R || T_G || T_B]  (30 dims)
    Captures per-channel texture structure.

  Step 4 — Local Colour Variance Pyramid (V):
    Divide image into 2×2 non-overlapping blocks.
    For each block b: V_b = var(pixels_b across RGB)
    V = [V_1, V_2, V_3, V_4]  (4 dims)
    Captures spatial distribution of colour complexity.

  Final FSTD descriptor:
    f_FSTD = L2_normalize([F_bands || S || T || V])
    Dimensions: ~4 + 8 + 30 + 4 = 46 dims (compact and rich)

Intuition:
  Traditional descriptors focus on either texture (LBP) or
  spatial gradients (HOG) or colour. FSTD unifies these in a
  compact descriptor by jointly modelling:
  - WHAT frequency energy is present (F)
  - WHERE edges point (S)
  - HOW each channel textures locally (T)
  - HOW colour complexity is spatially distributed (V)
  This makes FSTD robust to illumination changes (frequency
  normalisation), viewpoint (orientation histogram), and
  colour shifts (per-channel texture vs global colour).
"""

import numpy as np
import cv2
from skimage.feature import local_binary_pattern
from scipy.fft import fft2, fftshift


# ─────────────────────────────────────────────
# Component Extractors
# ─────────────────────────────────────────────

def _frequency_bands(gray_uint8, n_bands=4):
    """
    Step 1: Extract radial frequency band energy from FFT magnitude spectrum.
    Returns vector of length n_bands.
    """
    f = np.fft.fft2(gray_uint8.astype(np.float32))
    fshift = np.fft.fftshift(f)
    magnitude = np.log1p(np.abs(fshift))

    H, W = magnitude.shape
    cy, cx = H // 2, W // 2
    Y, X = np.mgrid[0:H, 0:W]
    R = np.sqrt((X - cx)**2 + (Y - cy)**2)
    r_max = min(cx, cy)

    band_features = []
    edges = np.linspace(0, r_max, n_bands + 1)
    for i in range(n_bands):
        mask = (R >= edges[i]) & (R < edges[i+1])
        band_energy = magnitude[mask].mean() if mask.sum() > 0 else 0.0
        band_features.append(band_energy)

    return np.array(band_features, dtype=np.float32)


def _gradient_orientation_histogram(gray_uint8, n_bins=8):
    """
    Step 2: Weighted orientation histogram of image gradients.
    Returns vector of length n_bins.
    """
    gx = cv2.Sobel(gray_uint8, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_uint8, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.sqrt(gx**2 + gy**2)
    orientation = np.arctan2(gy, gx)  # [-π, π]

    # Unsigned: map to [0, π]
    orientation = (orientation % np.pi)

    hist, _ = np.histogram(orientation.ravel(), bins=n_bins,
                           range=(0, np.pi),
                           weights=magnitude.ravel(),
                           density=True)
    return hist.astype(np.float32)


def _multichannel_lbp_texture(img_uint8, n_bins_per_channel=10):
    """
    Step 3: LBP histogram for each RGB channel independently.
    Returns vector of length 3 * n_bins_per_channel.
    """
    features = []
    n_points, radius = 8, 1
    for c in range(3):
        channel = img_uint8[:, :, c]
        lbp = local_binary_pattern(channel, n_points, radius, method='uniform')
        hist, _ = np.histogram(lbp.ravel(), bins=n_bins_per_channel,
                               range=(0, n_points + 2), density=True)
        features.append(hist)
    return np.concatenate(features).astype(np.float32)


def _colour_variance_pyramid(img_uint8, grid=(2, 2)):
    """
    Step 4: Per-block colour variance map (spatial colour complexity).
    Returns vector of length grid[0]*grid[1].
    """
    H, W, _ = img_uint8.shape
    bh = H // grid[0]
    bw = W // grid[1]
    variances = []
    for i in range(grid[0]):
        for j in range(grid[1]):
            block = img_uint8[i*bh:(i+1)*bh, j*bw:(j+1)*bw, :]
            variances.append(np.var(block.astype(np.float32)))
    return np.array(variances, dtype=np.float32)


# ─────────────────────────────────────────────
# Full FSTD Extractor
# ─────────────────────────────────────────────

def extract_fstd(img):
    """
    Extract FSTD descriptor from a single image.
    Args:
        img: np.ndarray, shape (H, W, 3), uint8 or float [0,1]
    Returns:
        descriptor: L2-normalised np.ndarray of shape (~46,)
    """
    if img.dtype != np.uint8:
        img = (img * 255).clip(0, 255).astype(np.uint8)

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    F = _frequency_bands(gray)          # 4 dims
    S = _gradient_orientation_histogram(gray)  # 8 dims
    T = _multichannel_lbp_texture(img)  # 30 dims
    V = _colour_variance_pyramid(img)   # 4 dims

    descriptor = np.concatenate([F, S, T, V])

    # L2 normalisation
    norm = np.linalg.norm(descriptor)
    if norm > 1e-8:
        descriptor = descriptor / norm

    return descriptor.astype(np.float32)


def extract_fstd_batch(images):
    """
    Extract FSTD for a batch of images.
    Args:
        images: (N, H, W, 3)
    Returns:
        features: (N, D)
    """
    print("[FSTD] Extracting novel FSTD features...")
    features = np.array([extract_fstd(img) for img in images])
    print(f"[FSTD] Feature shape: {features.shape}")
    return features
