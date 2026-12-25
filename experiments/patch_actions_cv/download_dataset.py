"""Download W&B artifact `hust_edu_vn/cv-ad-visual-interactions/cv-ad-a-image-patch-actions:v2`."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import wandb

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.paths import DATA_DIR

DEFAULT_ARTIFACT = "hust_edu_vn/cv-ad-visual-interactions/cv-ad-a-image-patch-actions:v2"
DEFAULT_TARGET_DIR = DATA_DIR / "cv_ad_a_image_patch_actions_v2"


def download_dataset(
    artifact_ref: str = DEFAULT_ARTIFACT,
    target_dir: Path = DEFAULT_TARGET_DIR,
) -> Path:
    """Authenticate via `.env` (`WANDB_API_KEY`) and download the W&B dataset artifact."""
    # The GPU environment need not install python-dotenv just to read this key.
    # An explicitly exported key takes precedence over either local env file.
    for env_file in (PROJECT_ROOT / ".env", PROJECT_ROOT.parent / ".env"):
        if os.environ.get("WANDB_API_KEY") or not env_file.is_file():
            continue
        for line in env_file.read_text().splitlines():
            key, separator, value = line.strip().partition("=")
            if separator and key.strip().removeprefix("export ") == "WANDB_API_KEY":
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                    value = value[1:-1]
                os.environ.setdefault("WANDB_API_KEY", value)
                break
    api_key = os.environ.get("WANDB_API_KEY")
    if not api_key:
        raise RuntimeError(
            "WANDB_API_KEY is not set. Add it to .env in the repository root."
        )

    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    api = wandb.Api(api_key=api_key)
    artifact = api.artifact(artifact_ref, type="dataset")
    downloaded_path = Path(artifact.download(root=str(target_dir)))
    print(f"Downloaded {artifact_ref} -> {downloaded_path}", flush=True)
    return downloaded_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", default=DEFAULT_ARTIFACT)
    parser.add_argument("--target-dir", type=Path, default=DEFAULT_TARGET_DIR)
    args = parser.parse_args()
    download_dataset(artifact_ref=args.artifact, target_dir=args.target_dir)


if __name__ == "__main__":
    main()
