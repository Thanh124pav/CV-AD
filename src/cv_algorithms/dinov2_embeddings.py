"""Frozen DINOv2 ViT-S/14 Reg4 patch-embedding extractor aligned to the 12x20 patch grid.

Uses the exact visual encoder family (`vit_small_patch14_reg4_dinov2.lvd142m`) used by the
DrivoR NAVSIM-v2 backbone. Extracts per-patch 384-dim semantic embeddings plus 6 semantic
saliency/novelty descriptors (norm, CLS similarity, camera-mean similarity, 3x3 neighbor contrast).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image
import timm
import torch
import torch.nn.functional as F

from src.cv_algorithms.features import CAMERAS, GRID_COLS, GRID_ROWS

# Exact 2x2 multiple of (GRID_ROWS=12, GRID_COLS=20) at patch_size=14:
# 24 * 14 = 336 height, 40 * 14 = 560 width -> 2x2 pool -> (12, 20) grid matching 56x56 patches
DINO_H = GRID_ROWS * 2 * 14  # 336
DINO_W = GRID_COLS * 2 * 14  # 560
DINO_MODEL_NAME = "vit_small_patch14_reg4_dinov2.lvd142m"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_dinov2_encoder(device: torch.device | None = None) -> Tuple[torch.nn.Module, torch.device]:
    dev = device or get_device()
    model = timm.create_model(
        DINO_MODEL_NAME,
        pretrained=True,
        num_classes=0,
        dynamic_img_size=True,
    )
    model.eval().to(dev)
    return model, dev


@torch.inference_mode()
def extract_scene_dinov2_embeddings(
    model: torch.nn.Module,
    device: torch.device,
    cam_paths: List[Path],
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract `(960, 384)` float16 patch embeddings and `(960, 6)` float32 semantic saliency features.

    Processes all 4 cameras of a scene in one batch `(4, 3, 336, 560)`.
    """
    imgs = []
    for path in cam_paths:
        with Image.open(path) as im:
            # Crop/resize to match the 1120x672 covered by the 20x12 grid of 56x56 patches
            rgb = im.convert("RGB").resize((1148, 672)).crop((0, 0, 1120, 672)).resize((DINO_W, DINO_H), Image.BILINEAR)
            arr = np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1) / 255.0
            arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
            imgs.append(arr)

    batch = torch.from_numpy(np.stack(imgs, axis=0)).to(device)  # (4, 3, 336, 560)
    tokens = model.forward_features(batch)  # (4, 1 + 4_reg + 24*40, 384)
    n_prefix = getattr(model, "num_prefix_tokens", 5)
    cls_tok = tokens[:, 0:1, :]  # (4, 1, 384)
    patch_toks = tokens[:, n_prefix:, :]  # (4, 960, 384)

    # Reshape to (4, 24, 40, 384) and average-pool 2x2 -> (4, 12, 20, 384)
    grid_fine = patch_toks.reshape(4, GRID_ROWS * 2, GRID_COLS * 2, -1).permute(0, 3, 1, 2)
    grid = F.avg_pool2d(grid_fine, kernel_size=2, stride=2)  # (4, 384, 12, 20)

    # 3x3 neighborhood average of embeddings on the 12x20 grid
    nbr3 = F.avg_pool2d(F.pad(grid, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)

    g_flat = grid.permute(0, 2, 3, 1).reshape(4, GRID_ROWS * GRID_COLS, -1)  # (4, 240, 384)
    n_flat = nbr3.permute(0, 2, 3, 1).reshape(4, GRID_ROWS * GRID_COLS, -1)  # (4, 240, 384)
    cam_mean = g_flat.mean(dim=1, keepdim=True)  # (4, 1, 384)

    # 6 semantic saliency & novelty descriptors
    l2_norm = g_flat.norm(dim=-1)  # (4, 240)
    cos_cam = F.cosine_similarity(g_flat, cam_mean.expand_as(g_flat), dim=-1)
    cos_nbr3 = F.cosine_similarity(g_flat, n_flat, dim=-1)
    cos_cls = F.cosine_similarity(g_flat, cls_tok.expand_as(g_flat), dim=-1)
    l2_diff_nbr3 = (g_flat - n_flat).norm(dim=-1)
    l2_diff_cam = (g_flat - cam_mean).norm(dim=-1)

    saliency = torch.stack([l2_norm, cos_cam, cos_nbr3, cos_cls, l2_diff_nbr3, l2_diff_cam], dim=-1)
    emb_np = g_flat.reshape(4 * GRID_ROWS * GRID_COLS, -1).cpu().numpy().astype(np.float16)
    sal_np = saliency.reshape(4 * GRID_ROWS * GRID_COLS, 6).cpu().numpy().astype(np.float32)
    return emb_np, sal_np


def extract_split_dinov2(
    dataset_root: Path,
    split: str,
    model: torch.nn.Module,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract `(N_patches, 384)` float16 embeddings and `(N_patches, 6)` saliency for `split`."""
    rows = [
        json.loads(line)
        for line in (dataset_root / "manifests" / f"{split}.jsonl").read_text().splitlines()
    ]
    rows = [r for r in rows if r.get("quality_supervision_mask")]

    n_total = len(rows) * 4 * GRID_ROWS * GRID_COLS
    all_emb = np.empty((n_total, 384), dtype=np.float16)
    all_sal = np.empty((n_total, 6), dtype=np.float32)

    t0 = time.monotonic()
    stride = 4 * GRID_ROWS * GRID_COLS
    for idx, row in enumerate(rows):
        cam_paths = [dataset_root / row["images"][c]["path"] for c in CAMERAS]
        emb, sal = extract_scene_dinov2_embeddings(model, device, cam_paths)
        all_emb[idx * stride : (idx + 1) * stride] = emb
        all_sal[idx * stride : (idx + 1) * stride] = sal
        if (idx + 1) % 100 == 0 or (idx + 1) == len(rows):
            print(
                f"[DINOv2 {split}] {idx + 1}/{len(rows)} scenes ({time.monotonic() - t0:.1f}s)",
                flush=True,
            )

    return all_emb, all_sal
