"""Multi-scale spatial & center-surround CV context features over the 4-camera patch grid.

Operates purely on the extracted image patch grid `(n_scenes, 4, 12, 20, n_base_features)`
with zero ego/trajectory/oracle information.
"""

from __future__ import annotations

from typing import List

import numpy as np
from scipy.ndimage import uniform_filter

from src.cv_algorithms.features import GRID_COLS, GRID_ROWS, feature_names

# Indices of core visual channels used for spatial center-surround & gradient context
CORE_CONTEXT_FEATURES = (
    "v_mean",
    "s_mean",
    "l_mean",
    "a_mean",
    "b_lab_mean",
    "laplacian_var",
    "laplacian_abs_mean",
    "sobel_mag_mean",
    "sobel_mag_p90",
    "brenner_focus",
    "canny_density",
    "rms_contrast",
    "quantile_spread_p90_p10",
    "gray_entropy",
    "fft_low_ratio",
    "fft_high_ratio",
)

RANK_FEATURES = (
    "laplacian_var",
    "sobel_mag_mean",
    "canny_density",
    "rms_contrast",
    "v_mean",
    "fft_high_ratio",
)


def context_feature_names() -> List[str]:
    """Return ordered feature names for the 118-dim context-augmented CV descriptor."""
    names = list(feature_names())
    for col in CORE_CONTEXT_FEATURES:
        names.append(f"{col}_nbr3_mean")
        names.append(f"{col}_nbr3_diff")
        names.append(f"{col}_nbr5_diff")
    for col in RANK_FEATURES:
        names.append(f"{col}_grad_x")
        names.append(f"{col}_grad_y")
        names.append(f"{col}_cam_pct_rank")
    for col in ("v_mean", "laplacian_var", "sobel_mag_mean", "canny_density"):
        names.append(f"{col}_scene_mean")
    return names


def add_spatial_context_features(x_flat: np.ndarray) -> np.ndarray:
    """Augment flattened `(n_scenes * 4 * 12 * 20, 50)` grid features with spatial CV context."""
    base_names = feature_names()
    name_to_idx = {n: i for i, n in enumerate(base_names)}
    core_idx = [name_to_idx[n] for n in CORE_CONTEXT_FEATURES]
    rank_idx = [name_to_idx[n] for n in RANK_FEATURES]
    scene_idx = [name_to_idx[n] for n in ("v_mean", "laplacian_var", "sobel_mag_mean", "canny_density")]

    patches_per_scene = 4 * GRID_ROWS * GRID_COLS
    assert len(x_flat) % patches_per_scene == 0, (
        f"Expected multiple of {patches_per_scene} patches, got {len(x_flat)}"
    )
    n_scenes = len(x_flat) // patches_per_scene
    grid = x_flat.reshape(n_scenes, 4, GRID_ROWS, GRID_COLS, -1)

    core = grid[..., core_idx]  # (S, 4, 12, 20, 16)
    nbr3 = uniform_filter(core, size=(1, 1, 3, 3, 1), mode="nearest")
    nbr5 = uniform_filter(core, size=(1, 1, 5, 5, 1), mode="nearest")
    diff3 = core - nbr3
    diff5 = core - nbr5

    # Stack (nbr3_mean, nbr3_diff, nbr5_diff) per core feature -> (S, 4, 12, 20, 48)
    spatial_blocks = []
    for k in range(len(core_idx)):
        spatial_blocks.extend([nbr3[..., k : k + 1], diff3[..., k : k + 1], diff5[..., k : k + 1]])

    # Horizontal/vertical grid gradients and within-camera percentile ranks -> (S, 4, 12, 20, 18)
    rank_vals = grid[..., rank_idx]
    gx = np.zeros_like(rank_vals)
    gy = np.zeros_like(rank_vals)
    gx[:, :, :, 1:-1, :] = 0.5 * (rank_vals[:, :, :, 2:, :] - rank_vals[:, :, :, :-2, :])
    gx[:, :, :, 0, :] = rank_vals[:, :, :, 1, :] - rank_vals[:, :, :, 0, :]
    gx[:, :, :, -1, :] = rank_vals[:, :, :, -1, :] - rank_vals[:, :, :, -2, :]
    gy[:, :, 1:-1, :, :] = 0.5 * (rank_vals[:, :, 2:, :, :] - rank_vals[:, :, :-2, :, :])
    gy[:, :, 0, :, :] = rank_vals[:, :, 1, :, :] - rank_vals[:, :, 0, :, :]
    gy[:, :, -1, :, :] = rank_vals[:, :, -1, :, :] - rank_vals[:, :, -2, :, :]

    # Vectorized within-camera percentile rank in [0, 1]
    flat_cam = rank_vals.reshape(n_scenes, 4, GRID_ROWS * GRID_COLS, len(rank_idx))
    order = np.argsort(flat_cam, axis=2)
    ranks = np.empty_like(flat_cam, dtype=np.float32)
    rank_scale = np.linspace(0.0, 1.0, GRID_ROWS * GRID_COLS, dtype=np.float32)
    s_grid, c_grid, _, f_grid = np.ogrid[:n_scenes, :4, : GRID_ROWS * GRID_COLS, : len(rank_idx)]
    ranks[s_grid, c_grid, order, f_grid] = rank_scale[None, None, :, None]
    ranks = ranks.reshape(n_scenes, 4, GRID_ROWS, GRID_COLS, len(rank_idx))

    for k in range(len(rank_idx)):
        spatial_blocks.extend([gx[..., k : k + 1], gy[..., k : k + 1], ranks[..., k : k + 1]])

    # Cross-camera scene global mean -> (S, 4, 12, 20, 4)
    scene_means = grid[..., scene_idx].mean(axis=(1, 2, 3), keepdims=True)
    scene_means = np.broadcast_to(scene_means, (n_scenes, 4, GRID_ROWS, GRID_COLS, len(scene_idx)))
    spatial_blocks.append(scene_means.astype(np.float32))

    out = np.concatenate([grid, *spatial_blocks], axis=-1).astype(np.float32)
    return out.reshape(len(x_flat), -1)
