"""PyTorch LightningModule for CV-AD trajectory scoring readout heads."""

from __future__ import annotations

from typing import Any, Dict

import lightning as L
import numpy as np
import torch
import torch.nn.functional as F

from src.utils.ranking import new_acc_fast


class ReadoutLitModule(L.LightningModule):
    """Trains frozen-feature readout heads on raw PDMS + sub-metric components."""

    def __init__(
        self,
        net: torch.nn.Module,
        optimizer: Any,
        pair_loss_weight: float = 1.0,
        component_loss_weight: float = 0.5,
        margin: float = 0.05,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False, ignore=["net"])
        self.net = net
        self._val_acc: list[float] = []
        self._val_regret: list[float] = []

    def forward(self, batch: Dict[str, Any]) -> torch.Tensor:
        if "global_feat" in batch and "local_feat" in batch:
            return self.net(
                batch["global_feat"],
                batch["local_feat"],
                batch["traj"],
                batch["ego"],
            )
        return self.net(batch["token_feat"], batch["traj"], batch["ego"])

    def _compute_loss(self, preds: torch.Tensor, batch: Dict[str, Any]) -> torch.Tensor:
        score_pred = preds[:, -1]
        y = batch["oracle"]
        mse_loss = F.mse_loss(score_pred, y)

        comp_loss = torch.tensor(0.0, device=preds.device)
        if "components" in batch and preds.shape[-1] > 1:
            comp = batch["components"]
            comp_dim = min(comp.shape[-1], preds.shape[-1] - 1)
            comp_loss = F.mse_loss(preds[:, :comp_dim], comp[:, :comp_dim])

        dy = y[:, None] - y[None, :]
        ds = score_pred[:, None] - score_pred[None, :]
        mask = dy > 1e-3
        if mask.any():
            pair_loss = F.relu(self.hparams.margin - ds[mask]).mean()
        else:
            pair_loss = torch.tensor(0.0, device=preds.device)

        return (
            mse_loss
            + self.hparams.component_loss_weight * comp_loss
            + self.hparams.pair_loss_weight * pair_loss
        )

    def training_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:
        preds = self(batch)
        loss = self._compute_loss(preds, batch)
        self.log("train/loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=1)
        return loss

    def validation_step(self, batch: Dict[str, Any], batch_idx: int) -> None:
        preds = self(batch)
        loss = self._compute_loss(preds, batch)
        score = preds[:, -1].detach().cpu().numpy()
        y = batch["oracle"].detach().cpu().numpy()
        sources = np.asarray(batch["sources"])
        acc = new_acc_fast(score, y, sources)
        regret = float(y.max() - y[score.argmax()])
        self._val_acc.append(acc)
        self._val_regret.append(regret)
        self.log("val/loss", loss, on_step=False, on_epoch=True, batch_size=1)

    def on_validation_epoch_end(self) -> None:
        if self._val_acc:
            self.log("val/new_acc", float(np.nanmean(self._val_acc)), prog_bar=True)
            self.log("val/regret", float(np.mean(self._val_regret)), prog_bar=True)
        self._val_acc.clear()
        self._val_regret.clear()

    def test_step(self, batch: Dict[str, Any], batch_idx: int) -> None:
        preds = self(batch)
        score = preds[:, -1].detach().cpu().numpy()
        y = batch["oracle"].detach().cpu().numpy()
        sources = np.asarray(batch["sources"])
        self.log("test/new_acc", new_acc_fast(score, y, sources), on_epoch=True, batch_size=1)
        self.log("test/regret", float(y.max() - y[score.argmax()]), on_epoch=True, batch_size=1)

    def configure_optimizers(self) -> Dict[str, Any]:
        optimizer = self.hparams.optimizer(params=self.parameters())
        return {"optimizer": optimizer}
