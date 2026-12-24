"""Sequential MDP environment for AdaptiveISP on CV-AD 5-patch configuration spaces.

Caches 64x64 RGB & Gaussian(sigma=3) blurred patches for all 5-patch scenes (598 train, 175 val)
and provides fast exact reward lookup r(s_t, a_t) = U(s_{t+1}) - U(s_t) - P_cost from
`configurations.npz`.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

from src.cv_algorithms.features import CAMERAS, GRID_COLS, GRID_ROWS, IMAGE_HEIGHT, IMAGE_WIDTH, PATCH_SIZE

PATCHES_PER_CAM = GRID_ROWS * GRID_COLS  # 240
PATCHES_PER_SCENE = 4 * PATCHES_PER_CAM  # 960
PATCH_RES = 64  # AdaptiveISP Fig. 10 input resolution


@dataclass
class SceneMDPData:
    """In-memory data for one 5-patch scene used by the AdaptiveISP MDP."""

    token: str
    clean_rgb: np.ndarray          # (5, 3, 64, 64) float32 in [0, 1]
    blur_rgb: np.ndarray           # (5, 3, 64, 64) float32 in [0, 1]
    aux_feats: np.ndarray          # (5, F) float32 (CV + DINOv2)
    amounts_matrix: np.ndarray     # (M, 5) float32
    q_gain: np.ndarray             # (M,) float32 (percentage points vs identity)
    guard: np.ndarray              # (M,) bool
    near_opt: np.ndarray           # (M,) bool
    oracle_best_gain: float
    lookup: Dict[Tuple[int, ...], int]  # quantized int tuple (round(a*2)) -> config index


def _quantize_action(vec: np.ndarray) -> Tuple[int, ...]:
    return tuple(int(round(float(v) * 2.0)) for v in vec)


def _map_regions_to_flat_indices(regs: np.ndarray, scene_offset: int) -> np.ndarray:
    gx0 = np.tile(np.arange(GRID_COLS) * PATCH_SIZE, GRID_ROWS)
    gy0 = np.repeat(np.arange(GRID_ROWS) * PATCH_SIZE, GRID_COLS)
    gx1 = gx0 + PATCH_SIZE
    gy1 = gy0 + PATCH_SIZE
    g_area = float(PATCH_SIZE * PATCH_SIZE)

    idxs = np.empty(len(regs), dtype=np.int64)
    for k, (cam_idx, x0, y0, size) in enumerate(regs):
        x1, y1 = int(x0 + size), int(y0 + size)
        ix0, iy0 = np.maximum(gx0, int(x0)), np.maximum(gy0, int(y0))
        ix1, iy1 = np.minimum(gx1, x1), np.minimum(gy1, y1)
        frac = (np.maximum(0, ix1 - ix0) * np.maximum(0, iy1 - iy0)) / g_area
        idxs[k] = scene_offset + int(cam_idx) * PATCHES_PER_CAM + int(np.argmax(frac))
    return idxs


def build_or_load_patch_cache(
    dataset_root: Path,
    cache_path: Path,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Extract and cache 64x64 clean + Gaussian(sigma=3) blurred patches for all 5-patch scenes."""
    if cache_path.exists():
        print(f"Loading cached 64x64 Top-5 patches from {cache_path}", flush=True)
        with np.load(cache_path, allow_pickle=True) as d:
            return {
                "train": {
                    "tokens": d["train_tokens"],
                    "clean": d["train_clean"],
                    "blur": d["train_blur"],
                    "scene_indices": d["train_scene_indices"],
                },
                "val": {
                    "tokens": d["val_tokens"],
                    "clean": d["val_clean"],
                    "blur": d["val_blur"],
                    "scene_indices": d["val_scene_indices"],
                },
            }

    out: Dict[str, Dict[str, np.ndarray]] = {}
    t0 = time.monotonic()
    for split in ("train", "val"):
        rows = [
            json.loads(line)
            for line in (dataset_root / "manifests" / f"{split}.jsonl").read_text().splitlines()
        ]
        rows = [r for r in rows if r.get("quality_supervision_mask")]

        tokens, cleans, blurs, s_indices = [], [], [], []
        for s_idx, row in enumerate(rows):
            z = np.load(dataset_root / row["configurations"])
            regs = z["regions"]
            if len(regs) != 5:
                continue

            # Load only cameras referenced by the 5 regions
            needed_cams = sorted({int(r[0]) for r in regs})
            cam_rgb: Dict[int, np.ndarray] = {}
            cam_blur: Dict[int, np.ndarray] = {}
            for c_idx in needed_cams:
                cam_name = CAMERAS[c_idx]
                with Image.open(dataset_root / row["images"][cam_name]["path"]) as im:
                    rgb = np.asarray(im.convert("RGB").resize((IMAGE_WIDTH, IMAGE_HEIGHT)), dtype=np.uint8)
                cam_rgb[c_idx] = rgb
                cam_blur[c_idx] = cv2.GaussianBlur(rgb, (0, 0), sigmaX=3.0, sigmaY=3.0)

            p_clean = np.empty((5, 3, PATCH_RES, PATCH_RES), dtype=np.uint8)
            p_blur = np.empty((5, 3, PATCH_RES, PATCH_RES), dtype=np.uint8)
            for k, (c_idx, x0, y0, size) in enumerate(regs):
                c_idx, x0, y0, size = int(c_idx), int(x0), int(y0), int(size)
                crop_c = cam_rgb[c_idx][y0 : y0 + size, x0 : x0 + size]
                crop_b = cam_blur[c_idx][y0 : y0 + size, x0 : x0 + size]
                res_c = cv2.resize(crop_c, (PATCH_RES, PATCH_RES), interpolation=cv2.INTER_LINEAR)
                res_b = cv2.resize(crop_b, (PATCH_RES, PATCH_RES), interpolation=cv2.INTER_LINEAR)
                p_clean[k] = res_c.transpose(2, 0, 1)
                p_blur[k] = res_b.transpose(2, 0, 1)

            tokens.append(row["token"])
            cleans.append(p_clean)
            blurs.append(p_blur)
            s_indices.append(s_idx)

        out[split] = {
            "tokens": np.array(tokens),
            "clean": np.stack(cleans, axis=0),
            "blur": np.stack(blurs, axis=0),
            "scene_indices": np.array(s_indices, dtype=np.int64),
        }
        print(
            f"[64x64 patch cache {split}] {len(tokens)} 5-patch scenes extracted ({time.monotonic()-t0:.1f}s)",
            flush=True,
        )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        train_tokens=out["train"]["tokens"],
        train_clean=out["train"]["clean"],
        train_blur=out["train"]["blur"],
        train_scene_indices=out["train"]["scene_indices"],
        val_tokens=out["val"]["tokens"],
        val_clean=out["val"]["clean"],
        val_blur=out["val"]["blur"],
        val_scene_indices=out["val"]["scene_indices"],
    )
    return out


def load_mdp_scenes(
    dataset_root: Path,
    split: str,
    patch_cache: Dict[str, np.ndarray],
    aux_grid_feats: np.ndarray,
) -> List[SceneMDPData]:
    """Assemble `SceneMDPData` objects with exact lookup tables from `configurations.npz`."""
    rows = [
        json.loads(line)
        for line in (dataset_root / "manifests" / f"{split}.jsonl").read_text().splitlines()
    ]
    rows = [r for r in rows if r.get("quality_supervision_mask")]

    scenes: List[SceneMDPData] = []
    tokens = patch_cache["tokens"]
    cleans = patch_cache["clean"]
    blurs = patch_cache["blur"]
    s_indices = patch_cache["scene_indices"]

    for i in range(len(tokens)):
        s_idx = int(s_indices[i])
        row = rows[s_idx]
        z = np.load(dataset_root / row["configurations"])
        regs = z["regions"]
        amounts = z["amounts"].astype(np.float32)
        quality = z["quality"].astype(np.float64)
        guard = z["oracle_guard"].astype(bool)
        id_i = int(z["identity_index"])
        best_i = int(z["best_index"])

        q_gain = ((quality - quality[id_i]) * 100.0).astype(np.float32)
        best_q = float(q_gain[best_i])
        near_opt = guard & (q_gain >= best_q - 0.5)

        lookup = {_quantize_action(amounts[j]): j for j in range(len(amounts))}
        flat_idxs = _map_regions_to_flat_indices(regs, scene_offset=s_idx * PATCHES_PER_SCENE)
        aux = aux_grid_feats[flat_idxs].astype(np.float32)

        scenes.append(
            SceneMDPData(
                token=str(tokens[i]),
                clean_rgb=cleans[i].astype(np.float32) / 255.0,
                blur_rgb=blurs[i].astype(np.float32) / 255.0,
                aux_feats=aux,
                amounts_matrix=amounts,
                q_gain=q_gain,
                guard=guard,
                near_opt=near_opt,
                oracle_best_gain=best_q,
                lookup=lookup,
            )
        )
    return scenes


def lookup_config_outcome(
    scene: SceneMDPData,
    action_vec: np.ndarray,
) -> Tuple[float, bool, bool, int]:
    """Return `(quality_gain_pp, guard_ok, is_near_opt, matched_idx)` for `action_vec`."""
    key = _quantize_action(action_vec)
    idx = scene.lookup.get(key)
    if idx is None:
        # Nearest L1 measured configuration in this scene's configuration table
        diffs = np.abs(scene.amounts_matrix - action_vec[None, :]).sum(axis=1)
        idx = int(np.argmin(diffs))
    return (
        float(scene.q_gain[idx]),
        bool(scene.guard[idx]),
        bool(scene.near_opt[idx]),
        idx,
    )
