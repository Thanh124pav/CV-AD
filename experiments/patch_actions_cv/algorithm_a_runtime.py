"""Deployable learned scorer adapter: no oracle or teacher ROI inputs.

Supports all Algorithm A families:
  - `neural`: VisualTrajectoryReranker (PyTorch checkpoint)
  - `lightgbm`: LightGBM Regressor / Ranker (+ global/local PCA)
  - `xgboost`: XGBoost Regressor / Ranker (+ global/local PCA)
  - `catboost`: CatBoost Regressor / Ranker (+ global/local PCA)
  - `sklearn_gbdt`: HistGradientBoosting / Ridge / RF (+ global/local PCA)
  - `cem_safe_gbdt`: Dual-head LightGBM (PDMS regressor + valid-probability safety classifier)
  - `ensemble`: Mean ensemble of any member adapters
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

from algorithm_a_data import ROOT, RUN

sys.path.insert(0, str(RUN / "python_deps"))
from src.cv_algorithms.trajectory_reranker import (
    VisualTrajectoryReranker,
    calibrated_blend,
    numeric_features,
)

TABULAR_KINDS = frozenset({"lightgbm", "xgboost", "catboost", "sklearn_gbdt", "cem_safe_gbdt"})


class Adapter:
    def __init__(self, config, device="cuda"):
        self.config = config
        self.device = device
        self.kind = config.get("kind", "neural")
        self.safety_model = None
        if self.kind == "ensemble":
            self.members = [Adapter(c, device=device) for c in config["members"]]
            self.needs_local = any(m.needs_local for m in self.members)
        elif self.kind in TABULAR_KINDS:
            self.needs_local = bool(config.get("use_visual", True))
            import joblib

            self.model = joblib.load(config["model_path"])
            if hasattr(self.model, "set_params") and self.kind in ("lightgbm", "xgboost"):
                try:
                    self.model.set_params(n_jobs=1)
                except Exception:
                    pass
            self.pca = joblib.load(config["pca_path"]) if config.get("pca_path") else None
            if self.kind == "cem_safe_gbdt" and config.get("safety_model_path"):
                self.safety_model = joblib.load(config["safety_model_path"])
                if hasattr(self.safety_model, "set_params"):
                    try:
                        self.safety_model.set_params(n_jobs=1)
                    except Exception:
                        pass
        else:
            self.needs_local = bool(config["use_visual"])
            saved = torch.load(
                config.get("checkpoint_path", RUN / config["name"] / "best.pt"),
                map_location=device,
                weights_only=False,
            )
            self.model = VisualTrajectoryReranker(
                use_visual=config["use_visual"], numeric_dim=config["numeric_dim"]
            ).to(device)
            self.model.load_state_dict(saved["state_dict"])
            self.model.eval().requires_grad_(False)

    def _build_tabular_x(self, numeric, global_, local):
        num = numeric.detach().cpu().numpy()
        if not self.needs_local or self.pca is None:
            return num.astype("float32")
        g = global_.detach().cpu().numpy()
        if g.ndim == 2:
            g = g[0]
        g_proj = self.pca["global_pca"].transform(g[None])[0]
        loc_proj = self.pca["local_pca"].transform(local.detach().cpu().numpy().astype("float32"))
        return np.concatenate(
            [num, np.broadcast_to(g_proj, (len(num), len(g_proj))), loc_proj], axis=1
        ).astype("float32")

    @torch.inference_mode()
    def predict(self, numeric, global_, local):
        if self.kind == "ensemble":
            return torch.stack([m.predict(numeric, global_, local) for m in self.members]).mean(0)
        if self.kind not in TABULAR_KINDS:
            return self.model(
                numeric.to(self.device), global_.to(self.device), local.to(self.device)
            )[:, -1].sigmoid()

        xx = self._build_tabular_x(numeric, global_, local)
        raw_pred = np.asarray(self.model.predict(xx), dtype="float32").reshape(-1)
        if self.kind == "cem_safe_gbdt" and self.safety_model is not None:
            # Multiply / penalize predicted PDMS by predicted validity probability to prevent CEM invalid tail leakage
            p_valid = np.asarray(self.safety_model.predict_proba(xx)[:, 1], dtype="float32")
            risk_power = float(self.config.get("safety_power", 1.5))
            invalid_penalty = float(self.config.get("invalid_penalty", 0.35))
            raw_pred = raw_pred * np.power(np.clip(p_valid, 1e-3, 1.0), risk_power) - invalid_penalty * (1.0 - p_valid)
        return torch.from_numpy(raw_pred).to(numeric.device)

    def blend(self, baseline, prediction, native_baseline, native_prediction):
        alpha = float(self.config["alpha"])
        blended = calibrated_blend(baseline, prediction, native_baseline, native_prediction, alpha)
        if self.config.get("match_batch_std", False) and len(baseline) > 1:
            b_std = baseline.std(unbiased=False).clamp_min(1e-4)
            a_std = blended.std(unbiased=False).clamp_min(1e-4)
            blended = (blended - blended.mean()) / a_std * b_std + baseline.mean()
        return blended
