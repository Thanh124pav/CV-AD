"""LightningDataModule for CV-AD shared candidate bank (.npz) scenes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class SceneCandidateBankDataset(Dataset):
    """Scene-level dataset returning frozen backbone features and raw-PDMS targets."""

    def __init__(
        self,
        scenes: List[Dict[str, Any]],
        run_dir: Path,
        depth: int = 12,
        region: str = "local",
        setting: str = "expanded",
    ) -> None:
        self.scenes = scenes
        self.run_dir = Path(run_dir)
        self.depth = depth
        self.region = region
        self.setting = setting

    def __len__(self) -> int:
        return len(self.scenes)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        entry = self.scenes[idx]
        token = entry["token"]
        bank_path = self.run_dir / "candidate_bank" / f"{token}.npz"
        oracle_path = self.run_dir / "metrics" / f"{token}_oracle.npz"

        with np.load(bank_path) as bank, np.load(oracle_path) as oracle:
            keep = np.isfinite(oracle["oracle"])
            if self.setting == "native":
                keep &= bank["sources"] == "native"

            n_total = len(bank["trajectories"])
            g = np.broadcast_to(bank[f"global_{self.depth}"], (n_total, 384)).copy()
            if self.region == "global":
                loc = g.copy()
            elif self.region == "zero":
                g = np.zeros_like(g)
                loc = g.copy()
            elif self.region == "multiscale":
                g = (g + np.broadcast_to(bank["global_3"], g.shape)) / 2.0
                loc = (bank["local_3"].astype("float32") + bank["local_12"].astype("float32")) / 2.0
            else:
                loc = bank[f"{self.region}_{self.depth}"].astype("float32")

            return {
                "token": token,
                "global_feat": torch.from_numpy(g[keep]).float(),
                "local_feat": torch.from_numpy(loc[keep]).float(),
                "traj": torch.from_numpy(bank["trajectories"][keep]).float(),
                "ego": torch.from_numpy(bank["ego"][-1]).float(),
                "oracle": torch.from_numpy(oracle["oracle"][keep]).float(),
                "components": torch.from_numpy(oracle["components"][keep]).float(),
                "sources": bank["sources"][keep].tolist(),
            }


def _identity_collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Return the single scene dictionary directly (scene-level batching)."""
    return batch[0]


class CandidateBankDataModule(L.LightningDataModule):
    """Loads train/val/test splits from `data/manifest.json` and a run directory."""

    def __init__(
        self,
        manifest_path: str | Path,
        run_dir: str | Path,
        depth: int = 12,
        region: str = "local",
        setting: str = "expanded",
        num_workers: int = 0,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.data_train: Optional[Dataset] = None
        self.data_val: Optional[Dataset] = None
        self.data_test: Optional[Dataset] = None

    def setup(self, stage: Optional[str] = None) -> None:
        manifest = json.loads(Path(self.hparams.manifest_path).read_text())
        scenes = manifest["scenes"]
        run_dir = Path(self.hparams.run_dir)

        if stage in (None, "fit"):
            self.data_train = SceneCandidateBankDataset(
                [s for s in scenes if s["split"] == "train"],
                run_dir=run_dir,
                depth=self.hparams.depth,
                region=self.hparams.region,
                setting=self.hparams.setting,
            )
            self.data_val = SceneCandidateBankDataset(
                [s for s in scenes if s["split"] == "val"],
                run_dir=run_dir,
                depth=self.hparams.depth,
                region=self.hparams.region,
                setting="expanded",
            )
        if stage in (None, "test"):
            self.data_test = SceneCandidateBankDataset(
                [s for s in scenes if s["split"] == "test"],
                run_dir=run_dir,
                depth=self.hparams.depth,
                region=self.hparams.region,
                setting="expanded",
            )

    def train_dataloader(self) -> DataLoader:
        assert self.data_train is not None
        return DataLoader(
            self.data_train,
            batch_size=1,
            shuffle=True,
            num_workers=self.hparams.num_workers,
            collate_fn=_identity_collate,
        )

    def val_dataloader(self) -> DataLoader:
        assert self.data_val is not None
        return DataLoader(
            self.data_val,
            batch_size=1,
            shuffle=False,
            num_workers=self.hparams.num_workers,
            collate_fn=_identity_collate,
        )

    def test_dataloader(self) -> DataLoader:
        assert self.data_test is not None
        return DataLoader(
            self.data_test,
            batch_size=1,
            shuffle=False,
            num_workers=self.hparams.num_workers,
            collate_fn=_identity_collate,
        )
