"""Custom-objective Gradient Boosted Decision Trees (non-MLP) with Focal + Soft-F1/Tversky loss.

Directly optimizes a differentiable approximation of patch-change detection error (Focal +
Soft-F1/Tversky) using exact first- and second-order Newton leaf updates over CART weak learners.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from sklearn.tree import DecisionTreeRegressor


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-z))


@dataclass
class FocalTverskyLoss:
    """Combined Focal + Smooth Tversky (Soft-F1 when alpha_fp=beta_fn=0.5) binary objective.

    Args:
        gamma: Focusing exponent for Focal Loss (down-weights easy negatives).
        alpha_pos: Class weight multiplier for positive samples in Focal Loss.
        lambda_tversky: Weight on the batch-level Soft-Tversky / Soft-F1 loss term.
        alpha_fp: Penalty weight on false positives in Tversky denominator.
        beta_fn: Penalty weight on false negatives in Tversky denominator.
    """

    gamma: float = 2.0
    alpha_pos: float = 4.0
    lambda_tversky: float = 1.5
    alpha_fp: float = 0.5
    beta_fn: float = 0.5
    eps: float = 1e-6

    def loss(self, y: np.ndarray, logits: np.ndarray, sample_weight: np.ndarray | None = None) -> float:
        p = _sigmoid(logits)
        p_c = np.clip(p, 1e-6, 1.0 - 1e-6)
        w = np.ones_like(y, dtype=np.float64) if sample_weight is None else sample_weight

        # Focal term
        pt = np.where(y == 1, p_c, 1.0 - p_c)
        alpha = np.where(y == 1, self.alpha_pos, 1.0)
        focal = -alpha * ((1.0 - pt) ** self.gamma) * np.log(pt)
        focal_mean = float(np.sum(w * focal) / (np.sum(w) + self.eps))

        # Smooth Tversky / Soft-F1 term
        tp = float(np.sum(w * y * p))
        fp = float(np.sum(w * (1.0 - y) * p))
        fn = float(np.sum(w * y * (1.0 - p)))
        tversky = (tp + self.eps) / (tp + self.alpha_fp * fp + self.beta_fn * fn + self.eps)
        return focal_mean + self.lambda_tversky * (1.0 - tversky)

    def grad_hess(
        self,
        y: np.ndarray,
        logits: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return exact first derivative `g = dL/dz` and positive diagonal Hessian `h`."""
        p = _sigmoid(logits)
        p_c = np.clip(p, 1e-6, 1.0 - 1e-6)
        w = np.ones_like(y, dtype=np.float64) if sample_weight is None else sample_weight
        w_sum = float(np.sum(w)) + self.eps

        # 1. Focal Loss gradient w.r.t. logit z:
        # For y=1: L = -a*(1-p)^g*log(p), dL/dz = a*(1-p)^g * (g*p*log(p) - (1-p))
        # For y=0: L = -1*p^g*log(1-p),   dL/dz = p^g * (p - g*(1-p)*log(1-p))
        g_pos = self.alpha_pos * ((1.0 - p_c) ** self.gamma) * (
            self.gamma * p_c * np.log(p_c) - (1.0 - p_c)
        )
        g_neg = (p_c ** self.gamma) * (
            p_c - self.gamma * (1.0 - p_c) * np.log(1.0 - p_c)
        )
        g_focal = np.where(y == 1, g_pos, g_neg) * w

        # Stable positive upper-bound Hessian for Newton step
        h_focal = np.where(
            y == 1,
            self.alpha_pos * ((1.0 - p_c) ** self.gamma) * p_c * (1.0 - p_c) * (1.0 + self.gamma),
            (p_c ** self.gamma) * p_c * (1.0 - p_c) * (1.0 + self.gamma),
        ) * w

        # 2. Smooth Tversky / Soft-F1 gradient w.r.t. logit z:
        # T = TP / D, where D = TP + a_fp*FP + b_fn*FN
        # d(1 - T)/dp_i = -(y_i * D - TP * (y_i*(1 - b_fn) + (1 - y_i)*a_fp)) / D^2
        # Multiply by w_sum so Soft-F1 scale matches per-sample Focal gradient sum
        tp = float(np.sum(w * y * p))
        fp = float(np.sum(w * (1.0 - y) * p))
        fn = float(np.sum(w * y * (1.0 - p)))
        denom = tp + self.alpha_fp * fp + self.beta_fn * fn + self.eps
        d_denom_dp = y * (1.0 - self.beta_fn) + (1.0 - y) * self.alpha_fp
        d_loss_dp = -(y * denom - tp * d_denom_dp) / (denom * denom)
        dp_dz = p * (1.0 - p)

        scale = self.lambda_tversky * w_sum
        g_tversky = scale * w * d_loss_dp * dp_dz
        h_tversky = np.abs(scale * w * d_loss_dp) * dp_dz + 1e-4

        g = g_focal + g_tversky
        h = np.maximum(h_focal + h_tversky, 1e-4)
        return g, h


class CustomLossGBDT:
    """Functional Gradient Boosted Decision Trees with custom Newton-stepped loss."""

    def __init__(
        self,
        loss_fn: FocalTverskyLoss,
        n_estimators: int = 120,
        learning_rate: float = 0.08,
        max_depth: int = 5,
        min_samples_leaf: int = 30,
        l2_reg: float = 5.0,
        subsample: float = 0.8,
        colsample: float = 0.7,
        random_state: int = 42,
    ) -> None:
        self.loss_fn = loss_fn
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.l2_reg = l2_reg
        self.subsample = subsample
        self.colsample = colsample
        self.random_state = random_state

        self.init_logit_: float = 0.0
        self.trees_: List[Tuple[DecisionTreeRegressor, np.ndarray, np.ndarray]] = []
        self.loss_history_: List[float] = []

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "CustomLossGBDT":
        rng = np.random.default_rng(self.random_state)
        y = y.astype(np.float64)
        n_samples, n_features = x.shape

        pos_rate = float(np.clip(y.mean(), 1e-4, 1.0 - 1e-4))
        self.init_logit_ = float(np.log(pos_rate / (1.0 - pos_rate)))
        logits = np.full(n_samples, self.init_logit_, dtype=np.float64)
        self.trees_ = []
        self.loss_history_ = []

        n_sub = max(1, int(n_samples * self.subsample))
        n_col = max(1, int(n_features * self.colsample))

        for _ in range(self.n_estimators):
            g, h = self.loss_fn.grad_hess(y, logits, sample_weight)

            # Row + column subsampling
            row_idx = rng.choice(n_samples, size=n_sub, replace=False) if n_sub < n_samples else np.arange(n_samples)
            col_idx = np.sort(rng.choice(n_features, size=n_col, replace=False)) if n_col < n_features else np.arange(n_features)

            # Fit CART tree to negative Newton target (-g / h) weighted by Hessian h
            target = -g[row_idx] / h[row_idx]
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                random_state=int(rng.integers(0, 1_000_000)),
            )
            tree.fit(x[row_idx][:, col_idx], target, sample_weight=h[row_idx])

            # Exact regularized Newton leaf values: -sum(g) / (sum(h) + l2_reg)
            leaf_ids = tree.apply(x[row_idx][:, col_idx])
            n_nodes = tree.tree_.node_count
            leaf_vals = np.zeros(n_nodes, dtype=np.float64)
            g_sub, h_sub = g[row_idx], h[row_idx]
            for leaf in np.unique(leaf_ids):
                mask = leaf_ids == leaf
                leaf_vals[leaf] = -float(g_sub[mask].sum()) / (float(h_sub[mask].sum()) + self.l2_reg)

            all_leaves = tree.apply(x[:, col_idx])
            logits += self.learning_rate * leaf_vals[all_leaves]
            self.trees_.append((tree, col_idx, leaf_vals))
            self.loss_history_.append(self.loss_fn.loss(y, logits, sample_weight))

        return self

    def decision_function(self, x: np.ndarray) -> np.ndarray:
        logits = np.full(len(x), self.init_logit_, dtype=np.float64)
        for tree, col_idx, leaf_vals in self.trees_:
            leaves = tree.apply(x[:, col_idx])
            logits += self.learning_rate * leaf_vals[leaves]
        return logits

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        p = _sigmoid(self.decision_function(x))
        return np.stack([1.0 - p, p], axis=1)
