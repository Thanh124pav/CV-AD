"""Extended classical CV structure features (Gabor, Harris corners, DoG, semantic HSV ratios).

Strictly image-only: complements `src.cv_algorithms.features` with vehicle/road/sky/lane
structure descriptors computed via vectorized OpenCV filters on the 4-camera grid.
"""

from __future__ import annotations

from typing import List

import cv2
import numpy as np

from src.cv_algorithms.features import GRID_COLS, GRID_ROWS, PATCH_SIZE

# Precompute 4-orientation Gabor kernels (horizontal, vertical, +/-45 deg for lanes & vehicles)
_GABOR_KERNELS = [
    cv2.getGaborKernel((9, 9), sigma=2.0, theta=theta, lambd=6.0, gamma=0.5, psi=0, ktype=cv2.CV_32F)
    for theta in (0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0)
]


def rich_feature_names() -> List[str]:
    return [
        # Harris / Shi-Tomasi corner structure (3)
        "corner_mean", "corner_p95", "corner_density",
        # 4-orientation Gabor energy mean & std (8)
        "gabor_0_mean", "gabor_45_mean", "gabor_90_mean", "gabor_135_mean",
        "gabor_0_std", "gabor_45_std", "gabor_90_std", "gabor_135_std",
        # Difference-of-Gaussians multi-scale texture (2)
        "dog_abs_mean", "dog_std",
        # Semantic HSV color-band ratios: sky, foliage, dark asphalt, bright/specular, red taillight (5)
        "ratio_sky_blue", "ratio_foliage_green", "ratio_dark_asphalt",
        "ratio_bright_specular", "ratio_red_signal",
        # Exact grid row/col indices (2)
        "grid_row", "grid_col",
    ]


def extract_rich_camera_grid_features(
    rgb_image: np.ndarray,
    patch_size: int = PATCH_SIZE,
) -> np.ndarray:
    """Extract 20 additional classical CV structure features per `56x56` grid patch."""
    h, w, _ = rgb_image.shape
    rows = h // patch_size
    cols = w // patch_size

    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    gray_f = gray.astype(np.float32) / 255.0
    hsv = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)

    # 1. Shi-Tomasi min-eigenvalue corner map (detects vehicles, wheels, signs, curbs)
    corners = cv2.cornerMinEigenVal(gray_f, blockSize=3, ksize=3)
    corner_mask = (corners > 0.005).astype(np.float32)

    # 2. 4-orientation Gabor filter responses
    gabor_maps = [np.abs(cv2.filter2D(gray_f, cv2.CV_32F, k)) for k in _GABOR_KERNELS]

    # 3. Difference of Gaussians (band-pass texture energy)
    g1 = cv2.GaussianBlur(gray_f, (3, 3), 0.8)
    g2 = cv2.GaussianBlur(gray_f, (9, 9), 2.4)
    dog = g1 - g2

    # 4. Semantic HSV color-band masks (OpenCV H in 0..179, S/V in 0..255)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    sky_mask = ((H >= 90) & (H <= 135) & (S >= 25) & (V >= 110)).astype(np.float32)
    foliage_mask = ((H >= 32) & (H <= 88) & (S >= 35) & (V >= 35)).astype(np.float32)
    asphalt_mask = ((S <= 45) & (V >= 25) & (V <= 145)).astype(np.float32)
    bright_mask = ((V >= 220) & (S <= 50)).astype(np.float32)
    red_mask = (((H <= 10) | (H >= 168)) & (S >= 90) & (V >= 90)).astype(np.float32)

    # Vectorized block pooling over (rows, patch_size, cols, patch_size)
    rh, rw = rows * patch_size, cols * patch_size

    def _pool_mean(arr: np.ndarray) -> np.ndarray:
        return arr[:rh, :rw].reshape(rows, patch_size, cols, patch_size).mean(axis=(1, 3))

    def _pool_std(arr: np.ndarray) -> np.ndarray:
        return arr[:rh, :rw].reshape(rows, patch_size, cols, patch_size).std(axis=(1, 3))

    def _pool_p95(arr: np.ndarray) -> np.ndarray:
        blocks = arr[:rh, :rw].reshape(rows, patch_size, cols, patch_size).transpose(0, 2, 1, 3)
        return np.percentile(blocks.reshape(rows, cols, -1), 95, axis=-1)

    row_grid, col_grid = np.meshgrid(
        np.arange(rows, dtype=np.float32),
        np.arange(cols, dtype=np.float32),
        indexing="ij",
    )

    channels = [
        _pool_mean(corners),
        _pool_p95(corners),
        _pool_mean(corner_mask),
        *[_pool_mean(gm) for gm in gabor_maps],
        *[_pool_std(gm) for gm in gabor_maps],
        _pool_mean(np.abs(dog)),
        _pool_std(dog),
        _pool_mean(sky_mask),
        _pool_mean(foliage_mask),
        _pool_mean(asphalt_mask),
        _pool_mean(bright_mask),
        _pool_mean(red_mask),
        row_grid,
        col_grid,
    ]
    stacked = np.stack(channels, axis=-1).astype(np.float32)  # (12, 20, 20)
    return stacked.reshape(rows * cols, len(channels))
