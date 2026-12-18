"""Extract classical CV features from `cv-ad-a-image-patch-actions:v2` and train non-MLP classifiers."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cv_algorithms.classifiers import build_non_mlp_classifiers
from src.cv_algorithms.features import (
    CAMERAS,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    PATCH_SIZE,
    extract_camera_grid_features,
    feature_names,
)
from src.utils.io import dump_json
from src.utils.paths import DATA_DIR

DEFAULT_DATASET_DIR = DATA_DIR / "cv_ad_a_image_patch_actions_v2"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "logs" / "patch_actions_cv"


def _assign_grid_labels(
    boxes_xyxy: np.ndarray,
    cam_name: str,
    recommended_patches: List[dict],
) -> np.ndarray:
    """Assign 3-class label per grid patch: 0=keep, 1=blur (amount<0), 2=sharpen (amount>0)."""
    labels = np.zeros(len(boxes_xyxy), dtype=np.int64)
    if not recommended_patches:
        return labels

    cam_patches = [p for p in recommended_patches if p["camera"] == cam_name]
    if not cam_patches:
        return labels

    gx0 = boxes_xyxy[:, 0]
    gy0 = boxes_xyxy[:, 1]
    gx1 = boxes_xyxy[:, 2]
    gy1 = boxes_xyxy[:, 3]
    g_area = np.maximum(1, (gx1 - gx0) * (gy1 - gy0))

    best_overlap = np.zeros(len(boxes_xyxy), dtype=np.float32)
    for patch in cam_patches:
        px0, py0, px1, py1 = patch["bbox_xyxy_resized"]
        amount = float(patch["amount"])
        if amount == 0.0:
            continue
        ix0 = np.maximum(gx0, px0)
        iy0 = np.maximum(gy0, py0)
        ix1 = np.minimum(gx1, px1)
        iy1 = np.minimum(gy1, py1)
        inter = np.maximum(0, ix1 - ix0) * np.maximum(0, iy1 - iy0)
        frac = inter / g_area
        hit = (frac >= 0.25) & (frac > best_overlap)
        best_overlap[hit] = frac[hit]
        labels[hit] = 1 if amount < 0.0 else 2

    return labels


def extract_split_features(
    dataset_root: Path,
    split: str,
    max_scenes: int | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load supervised scenes for `split` and extract `(X, y)` over the 4-camera patch grid."""
    if (dataset_root / "manifests" / f"{split}.jsonl").exists():
        base_dir = dataset_root
    else:
        version = (dataset_root / "CURRENT").read_text().strip()
        base_dir = dataset_root / "releases" / version

    rows = [
        json.loads(line)
        for line in (base_dir / "manifests" / f"{split}.jsonl").read_text().splitlines()
    ]
    rows = [r for r in rows if r.get("quality_supervision_mask")]
    if max_scenes is not None:
        rows = rows[:max_scenes]

    all_x: List[np.ndarray] = []
    all_y: List[np.ndarray] = []
    t0 = time.monotonic()

    for idx, row in enumerate(rows):
        ann = json.loads((base_dir / row["label"]).read_text())
        chosen = ann.get("recommended") or {}
        rec_patches = chosen.get("patches") or []

        for cam_idx, cam_name in enumerate(CAMERAS):
            img_path = dataset_root / row["images"][cam_name]["path"]
            with Image.open(img_path) as im:
                rgb = np.asarray(im.convert("RGB").resize((IMAGE_WIDTH, IMAGE_HEIGHT)), dtype=np.uint8)
            feats, boxes = extract_camera_grid_features(rgb, cam_idx=cam_idx, patch_size=PATCH_SIZE)
            labels = _assign_grid_labels(boxes, cam_name=cam_name, recommended_patches=rec_patches)
            all_x.append(feats)
            all_y.append(labels)

        if (idx + 1) % 100 == 0 or (idx + 1) == len(rows):
            elapsed = time.monotonic() - t0
            print(f"[{split}] Extracted {idx + 1}/{len(rows)} scenes ({elapsed:.1f}s)", flush=True)

    return np.concatenate(all_x, axis=0), np.concatenate(all_y, axis=0)


def subsample_negatives(
    x: np.ndarray,
    y: np.ndarray,
    neg_ratio: int = 4,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Keep all active patches (`blur`/`sharpen`) and subsample `keep` patches for balanced training."""
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y > 0)[0]
    neg_idx = np.where(y == 0)[0]
    n_neg = min(len(neg_idx), len(pos_idx) * neg_ratio)
    chosen_neg = rng.choice(neg_idx, size=n_neg, replace=False)
    keep = np.concatenate([pos_idx, chosen_neg])
    rng.shuffle(keep)
    return x[keep], y[keep]


def evaluate_models(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    output_dir: Path,
    seed: int = 42,
) -> Dict[str, dict]:
    """Train and evaluate non-MLP classifiers on both 3-class grid and 2-class active-patch tasks."""
    results: Dict[str, dict] = {"three_class_grid": {}, "active_blur_vs_sharpen": {}}
    models_dir = output_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    # Task 1: 3-class dense grid (0=keep, 1=blur, 2=sharpen)
    x_tr_sub, y_tr_sub = subsample_negatives(x_train, y_train, neg_ratio=4, seed=seed)
    print(
        f"\n=== Task 1: 3-Class Patch Action (keep / blur / sharpen) ===\n"
        f"Train (subsampled): {len(y_tr_sub)} patches {np.bincount(y_tr_sub).tolist()}\n"
        f"Val (full grid):    {len(y_val)} patches {np.bincount(y_val).tolist()}",
        flush=True,
    )

    for name, clf in build_non_mlp_classifiers(seed=seed).items():
        t0 = time.monotonic()
        clf.fit(x_tr_sub, y_tr_sub)
        preds = clf.predict(x_val)
        probs = clf.predict_proba(x_val)
        elapsed = time.monotonic() - t0

        metrics = {
            "accuracy": float(accuracy_score(y_val, preds)),
            "balanced_accuracy": float(balanced_accuracy_score(y_val, preds)),
            "macro_f1": float(f1_score(y_val, preds, average="macro")),
            "roc_auc_ovr_macro": float(roc_auc_score(y_val, probs, multi_class="ovr", average="macro")),
            "train_seconds": round(elapsed, 2),
            "per_class": classification_report(
                y_val, preds, target_names=["keep", "blur", "sharpen"], output_dict=True, zero_division=0
            ),
        }
        results["three_class_grid"][name] = metrics
        joblib.dump(clf, models_dir / f"three_class_{name}.joblib")
        print(
            f"  [{name:22s}] bal_acc={metrics['balanced_accuracy']:.4f} "
            f"macro_f1={metrics['macro_f1']:.4f} auc_ovr={metrics['roc_auc_ovr_macro']:.4f} "
            f"({elapsed:.1f}s)",
            flush=True,
        )

    # Task 2: 2-class active patches (blur vs. sharpen)
    tr_act = y_train > 0
    va_act = y_val > 0
    x_tr_act, y_tr_act = x_train[tr_act], (y_train[tr_act] == 2).astype(np.int64)
    x_va_act, y_va_act = x_val[va_act], (y_val[va_act] == 2).astype(np.int64)
    print(
        f"\n=== Task 2: Active Patch Direction (blur=0 vs sharpen=1) ===\n"
        f"Train active: {len(y_tr_act)} patches (blur={(y_tr_act==0).sum()}, sharpen={(y_tr_act==1).sum()})\n"
        f"Val active:   {len(y_va_act)} patches (blur={(y_va_act==0).sum()}, sharpen={(y_va_act==1).sum()})",
        flush=True,
    )

    for name, clf in build_non_mlp_classifiers(seed=seed).items():
        t0 = time.monotonic()
        clf.fit(x_tr_act, y_tr_act)
        preds = clf.predict(x_va_act)
        probs = clf.predict_proba(x_va_act)[:, 1]
        elapsed = time.monotonic() - t0

        metrics = {
            "accuracy": float(accuracy_score(y_va_act, preds)),
            "balanced_accuracy": float(balanced_accuracy_score(y_va_act, preds)),
            "f1_sharpen": float(f1_score(y_va_act, preds, zero_division=0)),
            "macro_f1": float(f1_score(y_va_act, preds, average="macro", zero_division=0)),
            "roc_auc": float(roc_auc_score(y_va_act, probs)),
            "train_seconds": round(elapsed, 2),
        }
        results["active_blur_vs_sharpen"][name] = metrics
        joblib.dump(clf, models_dir / f"active_dir_{name}.joblib")
        print(
            f"  [{name:22s}] acc={metrics['accuracy']:.4f} bal_acc={metrics['balanced_accuracy']:.4f} "
            f"macro_f1={metrics['macro_f1']:.4f} auc={metrics['roc_auc']:.4f} ({elapsed:.1f}s)",
            flush=True,
        )

    # Record top feature importances from tree-based models
    rf_3 = joblib.load(models_dir / "three_class_random_forest.joblib")
    fnames = feature_names()
    top_idx = np.argsort(rf_3.feature_importances_)[::-1][:15]
    results["top15_features_rf_3class"] = [
        {"feature": fnames[i], "importance": float(rf_3.feature_importances_[i])}
        for i in top_idx
    ]
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-scenes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.output_dir / "cv_features_cache.npz"

    if cache_path.exists() and args.max_scenes is None:
        print(f"Loading cached CV features from {cache_path}", flush=True)
        with np.load(cache_path) as data:
            x_train, y_train = data["x_train"], data["y_train"]
            x_val, y_val = data["x_val"], data["y_val"]
    else:
        x_train, y_train = extract_split_features(args.dataset_dir, "train", max_scenes=args.max_scenes)
        x_val, y_val = extract_split_features(args.dataset_dir, "val", max_scenes=args.max_scenes)
        if args.max_scenes is None:
            np.savez_compressed(cache_path, x_train=x_train, y_train=y_train, x_val=x_val, y_val=y_val)

    results = evaluate_models(
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    dump_json(args.output_dir / "metrics.json", results)
    print(f"\nSaved metrics -> {args.output_dir / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
