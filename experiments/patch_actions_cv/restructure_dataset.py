"""Restructure W&B `cv-ad-a-image-patch-actions:v2` from flat hashed images into per-scenario folders.

Target layout:
    data/cv_ad_a_image_patch_actions_v2/
    ├── train/
    │   └── <token>/
    │       ├── CAM_F0.jpg
    │       ├── CAM_B0.jpg
    │       ├── CAM_L0.jpg
    │       ├── CAM_R0.jpg
    │       ├── label.json
    │       └── configurations.npz
    ├── val/
    │   └── <token>/
    │       └── ...
    ├── manifests/
    │   ├── train.jsonl
    │   └── val.jsonl
    └── dataset.py
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.paths import DATA_DIR

CAMERAS = ("CAM_F0", "CAM_B0", "CAM_L0", "CAM_R0")
DEFAULT_DATASET_DIR = DATA_DIR / "cv_ad_a_image_patch_actions_v2"

UPDATED_DATASET_PY = '''"""Minimal image-only PyTorch loader for the structured scenario-folder layout."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

CAMS = ["CAM_F0", "CAM_B0", "CAM_L0", "CAM_R0"]


class PatchActionDataset(Dataset):
    def __init__(self, root, split="train", supervised_only=True, normalize=True):
        self.root = Path(root)
        self.normalize = normalize
        manifest_path = self.root / "manifests" / f"{split}.jsonl"
        self.rows = [json.loads(x) for x in manifest_path.read_text().splitlines()]
        if supervised_only:
            self.rows = [r for r in self.rows if r["quality_supervision_mask"]]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        annotation = json.loads((self.root / r["label"]).read_text())
        images = []
        for c in CAMS:
            with Image.open(self.root / r["images"][c]["path"]) as im:
                images.append(np.asarray(im.convert("RGB").resize((1148, 672))).copy())
        image = torch.tensor(np.stack(images).transpose(0, 3, 1, 2), dtype=torch.float32) / 255.0
        if self.normalize:
            mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
            std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
            image = (image - mean) / std
        chosen = annotation["recommended"]
        patches = chosen["patches"] if chosen else []
        mask = torch.zeros((4, 672, 1148), dtype=torch.float32)
        for p in patches:
            x0, y0, x1, y1 = p["bbox_xyxy_resized"]
            s = x1 - x0
            t = torch.arange(s)
            f = torch.minimum((t + 1) / min(3, s // 4), (s - t) / min(3, s // 4)).clamp(0, 1)
            mask[CAMS.index(p["camera"]), y0:y1, x0:x1] += p["amount"] * f[:, None] * f[None, :]
        return dict(
            image=image,
            target_amount_mask=mask,
            target_actions=patches,
            supervision_mask=bool(r["quality_supervision_mask"]),
            token=r["token"],
            recording_session=r["recording_session"],
        )
'''


def restructure_dataset(dataset_root: Path) -> None:
    dataset_root = Path(dataset_root)
    current_file = dataset_root / "CURRENT"
    if not current_file.exists():
        raise FileNotFoundError(
            f"Missing {current_file}. Dataset may already be restructured."
        )

    version = current_file.read_text().strip()
    release_dir = dataset_root / "releases" / version
    manifests_out = dataset_root / "manifests"
    manifests_out.mkdir(parents=True, exist_ok=True)

    counts = {}
    for split in ("train", "val"):
        src_manifest = release_dir / "manifests" / f"{split}.jsonl"
        rows = [json.loads(line) for line in src_manifest.read_text().splitlines()]
        updated_rows = []

        for row in rows:
            token = row["token"]
            scene_dir = dataset_root / split / token
            scene_dir.mkdir(parents=True, exist_ok=True)

            # Copy each camera image into <split>/<token>/<CAM>.jpg
            new_images = {}
            for cam in CAMERAS:
                info = dict(row["images"][cam])
                src_img = dataset_root / info["path"]
                dst_img = scene_dir / f"{cam}.jpg"
                if not dst_img.exists():
                    shutil.copy2(src_img, dst_img)
                info["path"] = f"{split}/{token}/{cam}.jpg"
                new_images[cam] = info

            # Move label JSON and configurations NPZ into <split>/<token>/
            src_label = release_dir / row["label"]
            dst_label = scene_dir / "label.json"
            if src_label.exists():
                shutil.move(str(src_label), str(dst_label))

            src_cfg = release_dir / row["configurations"]
            dst_cfg = scene_dir / "configurations.npz"
            if src_cfg.exists():
                shutil.move(str(src_cfg), str(dst_cfg))

            new_row = dict(row)
            new_row["images"] = new_images
            new_row["label"] = f"{split}/{token}/label.json"
            new_row["configurations"] = f"{split}/{token}/configurations.npz"
            updated_rows.append(new_row)

        # Verify every single scenario folder has all 6 files
        for row in updated_rows:
            for cam in CAMERAS:
                assert (dataset_root / row["images"][cam]["path"]).is_file()
            assert (dataset_root / row["label"]).is_file()
            assert (dataset_root / row["configurations"]).is_file()

        out_manifest = manifests_out / f"{split}.jsonl"
        out_manifest.write_text("\n".join(json.dumps(r) for r in updated_rows) + "\n")
        counts[split] = len(updated_rows)

    # Preserve dataset.json at dataset root
    src_meta = release_dir / "dataset.json"
    if src_meta.exists():
        shutil.move(str(src_meta), str(dataset_root / "dataset.json"))

    # Remove old flat images/ and releases/ after verification
    old_images = dataset_root / "images"
    if old_images.exists():
        shutil.rmtree(old_images)
    old_releases = dataset_root / "releases"
    if old_releases.exists():
        shutil.rmtree(old_releases)
    if current_file.exists():
        current_file.unlink()

    # Update dataset.py loader for the structured layout
    (dataset_root / "dataset.py").write_text(UPDATED_DATASET_PY)
    print(
        f"Restructured dataset successfully: train={counts['train']} scenarios, "
        f"val={counts['val']} scenarios -> {dataset_root}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    args = parser.parse_args()
    restructure_dataset(args.dataset_dir)


if __name__ == "__main__":
    main()
