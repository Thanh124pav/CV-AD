"""Classical computer-vision feature extractors for 4-camera patch-action prediction.

Strictly image-only: computes patch-level and camera-relative visual descriptors
(sharpness, edges, oriented gradients, FFT frequency ratios, color/Lab/HSV stats,
entropy, and spatial coordinates) without using ego state, trajectories, or oracle labels.
"""

from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np

CAMERAS: Tuple[str, ...] = ("CAM_F0", "CAM_B0", "CAM_L0", "CAM_R0")
IMAGE_WIDTH = 1148
IMAGE_HEIGHT = 672
PATCH_SIZE = 56  # 1148 // 56 = 20 cols (1120 px), 672 // 56 = 12 rows (672 px)
GRID_COLS = IMAGE_WIDTH // PATCH_SIZE  # 20
GRID_ROWS = IMAGE_HEIGHT // PATCH_SIZE  # 12


def _build_fft_masks(size: int = PATCH_SIZE) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute radial frequency band masks (low, mid, high) for 2D FFT."""
    fy = np.fft.fftfreq(size)[:, None]
    fx = np.fft.fftfreq(size)[None, :]
    r = np.sqrt(fx * fx + fy * fy)
    low = (r > 0.0) & (r <= 0.12)
    mid = (r > 0.12) & (r <= 0.28)
    high = r > 0.28
    return low, mid, high


_FFT_LOW, _FFT_MID, _FFT_HIGH = _build_fft_masks(PATCH_SIZE)


def feature_names() -> List[str]:
    """Return ordered names matching the feature vector produced by `extract_camera_grid_features`."""
    names = [
        # RGB mean/std (6)
        "r_mean", "g_mean", "b_mean", "r_std", "g_std", "b_std",
        # HSV mean/std (6)
        "h_mean", "s_mean", "v_mean", "h_std", "s_std", "v_std",
        # Lab mean/std (6)
        "l_mean", "a_mean", "b_lab_mean", "l_std", "a_std", "b_lab_std",
        # Sharpness & focus (6)
        "laplacian_var", "laplacian_abs_mean",
        "sobel_mag_mean", "sobel_mag_std", "sobel_mag_p90",
        "brenner_focus",
        # Edges, contrast & entropy (4)
        "canny_density", "rms_contrast", "quantile_spread_p90_p10", "gray_entropy",
        # 8-bin oriented gradient histogram (8)
        *[f"hog_bin_{i}" for i in range(8)],
        # FFT radial power ratios (3)
        "fft_low_ratio", "fft_mid_ratio", "fft_high_ratio",
        # Relative to full-camera context (4)
        "rel_luma_diff", "rel_laplacian_ratio", "rel_sobel_ratio", "rel_sat_diff",
        # Spatial & camera geometry (7)
        "cam_f0", "cam_b0", "cam_l0", "cam_r0",
        "norm_cx", "norm_cy", "dist_lower_center",
    ]
    return names


def extract_camera_grid_features(
    rgb_image: np.ndarray,
    cam_idx: int,
    patch_size: int = PATCH_SIZE,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract classical CV features for every non-overlapping `patch_size x patch_size` patch.

    Args:
        rgb_image: uint8 RGB image of shape `(672, 1148, 3)`.
        cam_idx: Camera index in `0..3` corresponding to `CAMERAS`.
        patch_size: Square patch size in pixels (default 56).

    Returns:
        features: float32 array of shape `(n_patches, n_features)`.
        boxes_xyxy: int32 array of shape `(n_patches, 4)` with `(x0, y0, x1, y1)`.
    """
    h, w, _ = rgb_image.shape
    rows = h // patch_size
    cols = w // patch_size

    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    gray_f = gray.astype(np.float32) / 255.0
    hsv = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV).astype(np.float32) / 255.0
    lab = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2LAB).astype(np.float32) / 255.0
    rgb_f = rgb_image.astype(np.float32) / 255.0

    # Precompute full-frame derivative/edge maps once per camera for speed
    lap = cv2.Laplacian(gray_f, cv2.CV_32F, ksize=3)
    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.arctan2(gy, gx) + np.pi) * (8.0 / (2.0 * np.pi))
    ang_bin = np.clip(ang.astype(np.int32), 0, 7)
    canny = (cv2.Canny(gray, 80, 160) > 0).astype(np.float32)

    cam_luma_mean = float(gray_f.mean())
    cam_lap_var = float(lap.var()) + 1e-6
    cam_sobel_mean = float(mag.mean()) + 1e-6
    cam_sat_mean = float(hsv[..., 1].mean())

    cam_onehot = np.zeros(4, dtype=np.float32)
    cam_onehot[cam_idx] = 1.0

    n_patches = rows * cols
    feats = np.empty((n_patches, len(feature_names())), dtype=np.float32)
    boxes = np.empty((n_patches, 4), dtype=np.int32)

    idx = 0
    for r in range(rows):
        y0 = r * patch_size
        y1 = y0 + patch_size
        norm_cy = (y0 + y1) * 0.5 / h
        for c in range(cols):
            x0 = c * patch_size
            x1 = x0 + patch_size
            norm_cx = (x0 + x1) * 0.5 / w
            boxes[idx] = (x0, y0, x1, y1)

            p_rgb = rgb_f[y0:y1, x0:x1]
            p_hsv = hsv[y0:y1, x0:x1]
            p_lab = lab[y0:y1, x0:x1]
            p_gray = gray_f[y0:y1, x0:x1]
            p_gray_u8 = gray[y0:y1, x0:x1]
            p_lap = lap[y0:y1, x0:x1]
            p_mag = mag[y0:y1, x0:x1]
            p_bin = ang_bin[y0:y1, x0:x1]
            p_canny = canny[y0:y1, x0:x1]

            # Brenner focus measure
            dh = p_gray[:, 2:] - p_gray[:, :-2]
            dv = p_gray[2:, :] - p_gray[:-2, :]
            brenner = float((dh * dh).mean() + (dv * dv).mean())

            # Contrast & entropy
            rms_contrast = float(p_gray.std())
            p10, p90 = np.percentile(p_gray, [10, 90])
            q_spread = float(p90 - p10)
            hist = np.bincount(p_gray_u8.ravel() >> 4, minlength=16).astype(np.float32)
            hist /= hist.sum() + 1e-8
            entropy = float(-np.sum(hist * np.log2(hist + 1e-8)))

            # 8-bin magnitude-weighted gradient orientation histogram
            hog = np.bincount(p_bin.ravel(), weights=p_mag.ravel(), minlength=8).astype(np.float32)
            hog /= hog.sum() + 1e-6

            # 2D FFT radial frequency power ratios
            spec = np.abs(np.fft.fft2(p_gray - p_gray.mean())) ** 2
            total_power = float(spec.sum()) + 1e-8
            fft_low = float(spec[_FFT_LOW].sum()) / total_power
            fft_mid = float(spec[_FFT_MID].sum()) / total_power
            fft_high = float(spec[_FFT_HIGH].sum()) / total_power

            lap_var = float(p_lap.var())
            sobel_mean = float(p_mag.mean())
            dist_lower_center = float(np.hypot(norm_cx - 0.5, norm_cy - 0.7))

            feats[idx] = np.concatenate([
                p_rgb.mean(axis=(0, 1)),
                p_rgb.std(axis=(0, 1)),
                p_hsv.mean(axis=(0, 1)),
                p_hsv.std(axis=(0, 1)),
                p_lab.mean(axis=(0, 1)),
                p_lab.std(axis=(0, 1)),
                np.array([
                    lap_var,
                    float(np.abs(p_lap).mean()),
                    sobel_mean,
                    float(p_mag.std()),
                    float(np.percentile(p_mag, 90)),
                    brenner,
                    float(p_canny.mean()),
                    rms_contrast,
                    q_spread,
                    entropy,
                ], dtype=np.float32),
                hog,
                np.array([
                    fft_low,
                    fft_mid,
                    fft_high,
                    float(p_gray.mean()) - cam_luma_mean,
                    lap_var / cam_lap_var,
                    sobel_mean / cam_sobel_mean,
                    float(p_hsv[..., 1].mean()) - cam_sat_mean,
                ], dtype=np.float32),
                cam_onehot,
                np.array([norm_cx, norm_cy, dist_lower_center], dtype=np.float32),
            ])
            idx += 1

    return feats, boxes
