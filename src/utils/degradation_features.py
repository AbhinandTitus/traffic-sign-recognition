"""
Degradation Feature Extraction Module.

Computes image quality / degradation cues from image patches.
These features serve as input to the degradation-aware fusion gate.

Features:
  1. variance_of_laplacian  - blur/sharpness measure
  2. mean_brightness        - overall exposure level
  3. contrast_std           - contrast (grayscale std)
  4. shannon_entropy        - image entropy (complexity/noise indicator)
  5. edge_density           - density of edges (Canny)
  6. saturation             - color saturation (HSV S channel)
  7. noise_estimate         - high-frequency noise estimate
"""

import numpy as np
import cv2
from PIL import Image
import torch
from scipy.stats import entropy as scipy_entropy


FEATURE_NAMES = [
    "variance_of_laplacian",
    "mean_brightness",
    "contrast_std",
    "shannon_entropy",
    "edge_density",
    "saturation",
    "noise_estimate",
]
NUM_DEGRADATION_FEATURES = len(FEATURE_NAMES)


def variance_of_laplacian(gray: np.ndarray) -> float:
    """
    Compute variance of Laplacian as sharpness/blur metric.
    Higher = sharper. Lower = more blurred.
    """
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap.var())


def mean_brightness(gray: np.ndarray) -> float:
    """Mean pixel intensity normalized to [0, 1]."""
    return float(gray.mean() / 255.0)


def contrast_std(gray: np.ndarray) -> float:
    """Standard deviation of pixel intensity, normalized to [0, 1]."""
    return float(gray.std() / 128.0)


def shannon_entropy(gray: np.ndarray) -> float:
    """
    Shannon entropy of the grayscale histogram.
    Higher = more complex/noisy. Lower = uniform/simple.
    Normalized to [0, 1] by dividing by log2(256).
    """
    hist = np.bincount(gray.flatten(), minlength=256).astype(float)
    hist = hist / (hist.sum() + 1e-10)
    ent = -np.sum(hist * np.log2(hist + 1e-10))
    return float(ent / 8.0)  # log2(256) = 8


def edge_density(gray: np.ndarray) -> float:
    """
    Density of edges using Canny edge detector.
    Higher = more structural edges (typically high quality image has clear edges).
    Returns fraction of pixels that are edges.
    """
    edges = cv2.Canny(gray, 50, 150)
    return float(edges.sum() / 255.0 / (gray.shape[0] * gray.shape[1]))


def mean_saturation(rgb: np.ndarray) -> float:
    """
    Mean HSV saturation normalized to [0, 1].
    Low saturation indicates washed-out/hazy images.
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    s_channel = hsv[:, :, 1].astype(float) / 255.0
    return float(s_channel.mean())


def noise_estimate(gray: np.ndarray) -> float:
    """
    Estimate noise level using high-frequency filtering.
    Applies a median filter and measures residual.
    Higher = more noise.
    Normalized by 128.
    """
    median_filtered = cv2.medianBlur(gray, 3)
    diff = np.abs(gray.astype(float) - median_filtered.astype(float))
    return float(diff.mean() / 128.0)


def extract_degradation_features(
    image: np.ndarray,
    target_size: int = 48,
) -> np.ndarray:
    """
    Extract all degradation features from an RGB numpy image.

    Args:
        image: numpy array of shape (H, W, 3) in RGB uint8
        target_size: resize image to this before feature extraction

    Returns:
        feature_vector: numpy array of shape (NUM_DEGRADATION_FEATURES,)
    """
    if image.dtype != np.uint8:
        image = np.clip(image * 255, 0, 255).astype(np.uint8)

    # Resize for consistent features
    if image.shape[:2] != (target_size, target_size):
        image = cv2.resize(image, (target_size, target_size))

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    features = np.array([
        variance_of_laplacian(gray),
        mean_brightness(gray),
        contrast_std(gray),
        shannon_entropy(gray),
        edge_density(gray),
        mean_saturation(image),
        noise_estimate(gray),
    ], dtype=np.float32)

    return features


def extract_from_tensor(
    img_tensor: torch.Tensor,
    mean: list = None,
    std: list = None,
) -> torch.Tensor:
    """
    Extract degradation features from a normalized image tensor batch.

    Args:
        img_tensor: tensor of shape (B, 3, H, W), normalized
        mean: normalization mean used
        std: normalization std used

    Returns:
        features: tensor of shape (B, NUM_DEGRADATION_FEATURES)
    """
    # Default GTSRB normalization
    if mean is None:
        mean = [0.3398, 0.3117, 0.3210]
    if std is None:
        std = [0.2755, 0.2643, 0.2712]

    mean_t = torch.tensor(mean, device=img_tensor.device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=img_tensor.device).view(1, 3, 1, 1)

    # Denormalize to [0, 255]
    imgs_np = (img_tensor * std_t + mean_t).clamp(0, 1)
    imgs_np = (imgs_np.cpu().numpy() * 255).astype(np.uint8)
    imgs_np = imgs_np.transpose(0, 2, 3, 1)  # (B, H, W, C)

    batch_features = []
    for img in imgs_np:
        feat = extract_degradation_features(img)
        batch_features.append(feat)

    return torch.tensor(np.stack(batch_features), dtype=torch.float32)


def normalize_features(features: np.ndarray, stats: dict = None) -> np.ndarray:
    """
    Normalize features using precomputed statistics.
    If stats not provided, performs instance normalization.
    """
    if stats is not None:
        mean = np.array(stats["mean"], dtype=np.float32)
        std = np.array(stats["std"], dtype=np.float32) + 1e-8
        return (features - mean) / std
    else:
        # Per-instance: just clip extreme values
        feature_ranges = np.array([
            [0, 5000],    # variance_of_laplacian (typically 0-2000 for blurry, up to 10000)
            [0, 1],       # mean_brightness
            [0, 2],       # contrast_std
            [0, 1],       # shannon_entropy
            [0, 1],       # edge_density
            [0, 1],       # saturation
            [0, 1],       # noise_estimate
        ], dtype=np.float32)
        normalized = (features - feature_ranges[:, 0]) / (feature_ranges[:, 1] - feature_ranges[:, 0] + 1e-8)
        return np.clip(normalized, 0, 1)


if __name__ == "__main__":
    # Quick test
    test_img = np.random.randint(0, 255, (48, 48, 3), dtype=np.uint8)
    features = extract_degradation_features(test_img)
    print("Feature names:", FEATURE_NAMES)
    print("Feature values:", features)
    print("Shape:", features.shape)
