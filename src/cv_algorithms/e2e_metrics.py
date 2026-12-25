"""Shared End-to-End (E2E) trajectory scorer evaluation metrics, bootstrap CIs, and W&B logging.

Measures both ranking quality AND top-1 selection / regret / safety guard metrics:
  - Ranking: quality_ooc_acc (both-valid OOC), ooc_acc, native_acc, all_acc, kendall_tau, spearman
  - Top-1 Selection: top1_regret_pdms, ooc_regret_pdms, native_regret_pdms, selected_oracle_pdms,
    top1_invalid_rate (zero-multiplier), top1_near_best_rate (within 0.5 PDMS of oracle best)
  - Paired vs Clean: deltas, top1_flip_rate, top1_improved_rate, top1_regressed_rate,
    log-cluster bootstrap 95% CIs, and Joint E2E Gate status.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from src.utils.ranking import rank_metrics


def compute_scene_e2e_metrics(
    scores_np: np.ndarray,
    oracle_np: np.ndarray,
    comp_np: np.ndarray,
    sources: np.ndarray,
    clean_scores_np: Optional[np.ndarray] = None,
    inference_ms: float = 0.0,
) -> dict:
    """Compute comprehensive per-scene ranking + top-1 selection + regret + safety metrics."""
    rm = rank_metrics(scores_np, oracle_np, sources)
    valid = np.isfinite(scores_np) & np.isfinite(oracle_np)
    s, y, c, src = scores_np[valid], oracle_np[valid], comp_np[valid], sources[valid]
    fully_valid = np.prod(c[:, :4], axis=1) == 1
    is_native = src == "native"

    # Both-valid OOC pairwise accuracy ("quality")
    q_idx = np.flatnonzero((~is_native) & fully_valid)
    if len(q_idx) >= 2:
        i, j = np.triu_indices(len(q_idx), 1)
        dy = y[q_idx[i]] - y[q_idx[j]]
        ds = s[q_idx[i]] - s[q_idx[j]]
        ok = np.abs(dy) > 1e-6
        q_acc = (
            float(np.where(np.abs(ds[ok]) <= 1e-8, 0.5, (ds[ok] * dy[ok] > 0).astype(float)).mean())
            if ok.any()
            else float("nan")
        )
    else:
        q_acc = float("nan")

    top1_idx = int(np.argmax(s))
    top1_oracle = float(y[top1_idx])
    best_oracle = float(y.max())
    top1_regret_pdms = (best_oracle - top1_oracle) * 100.0
    selected_pdms = top1_oracle * 100.0
    top1_invalid = float(not fully_valid[top1_idx])
    top1_near_best = float(top1_regret_pdms <= 0.5)

    out = {
        # Ranking quality (in [0, 1])
        "quality_ooc_acc": q_acc,
        "ooc_acc": float(rm["new_acc"]),
        "native_acc": float(rm["native_acc"]),
        "all_acc": float(rm["all_acc"]),
        "ooc_tau": float(rm["new_tau"]),
        "ooc_spearman": float(rm["new_spearman"]),
        # Top-1 selection & regret (PDMS points x100)
        "top1_regret_pdms": float(top1_regret_pdms),
        "ooc_regret_pdms": float(rm["new_regret"] * 100.0) if np.isfinite(rm["new_regret"]) else float("nan"),
        "native_regret_pdms": float(rm["native_regret"] * 100.0) if np.isfinite(rm["native_regret"]) else float("nan"),
        "selected_oracle_pdms": float(selected_pdms),
        "top1_invalid_rate": float(top1_invalid),
        "top1_near_best_rate": float(top1_near_best),
        "inference_ms": float(inference_ms),
    }

    if clean_scores_np is not None:
        s_clean = clean_scores_np[valid]
        clean_top1_idx = int(np.argmax(s_clean))
        clean_top1_pdms = float(y[clean_top1_idx]) * 100.0
        out["top1_flipped"] = float(top1_idx != clean_top1_idx)
        out["top1_improved"] = float(selected_pdms > clean_top1_pdms + 1e-4)
        out["top1_regressed"] = float(selected_pdms < clean_top1_pdms - 1e-4)
        out["delta_selected_pdms"] = float(selected_pdms - clean_top1_pdms)
    return out


def log_cluster_bootstrap_ci(
    deltas: List[float],
    logs: List[str],
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute mean and log-cluster bootstrap 95% CI over paired per-scene deltas."""
    arr = np.asarray(deltas, dtype=np.float64)
    valid = np.isfinite(arr)
    arr = arr[valid]
    log_arr = np.asarray(logs)[valid]
    if len(arr) == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}

    uniq_logs = np.unique(log_arr)
    by_log = [arr[log_arr == lg] for lg in uniq_logs]
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    n_l = len(by_log)
    for b in range(n_boot):
        pick = rng.integers(0, n_l, size=n_l)
        sample = np.concatenate([by_log[i] for i in pick])
        boot_means[b] = sample.mean()
    return {
        "mean": float(arr.mean()),
        "ci_low": float(np.percentile(boot_means, 2.5)),
        "ci_high": float(np.percentile(boot_means, 97.5)),
    }


def aggregate_e2e_rows(
    method_rows: List[dict],
    clean_rows: List[dict],
    logs: List[str],
) -> dict:
    """Aggregate per-scene E2E metrics, paired deltas vs clean, bootstrap CIs, and Joint Gate."""
    keys = [
        "quality_ooc_acc",
        "ooc_acc",
        "native_acc",
        "all_acc",
        "ooc_tau",
        "ooc_spearman",
        "top1_regret_pdms",
        "ooc_regret_pdms",
        "native_regret_pdms",
        "selected_oracle_pdms",
        "top1_invalid_rate",
        "top1_near_best_rate",
        "inference_ms",
    ]
    summary = {k: float(np.nanmean([r[k] for r in method_rows])) for k in keys}
    for extra in ("top1_flipped", "top1_improved", "top1_regressed", "delta_selected_pdms"):
        if method_rows and extra in method_rows[0]:
            summary[extra] = float(np.nanmean([r[extra] for r in method_rows]))

    # Paired deltas vs clean (ranking accuracies scaled to percentage points * 100)
    d_qual = [(m["quality_ooc_acc"] - c["quality_ooc_acc"]) * 100.0 for m, c in zip(method_rows, clean_rows)]
    d_ooc = [(m["ooc_acc"] - c["ooc_acc"]) * 100.0 for m, c in zip(method_rows, clean_rows)]
    d_nat = [(m["native_acc"] - c["native_acc"]) * 100.0 for m, c in zip(method_rows, clean_rows)]
    d_reg = [m["top1_regret_pdms"] - c["top1_regret_pdms"] for m, c in zip(method_rows, clean_rows)]
    d_sel = [m["selected_oracle_pdms"] - c["selected_oracle_pdms"] for m, c in zip(method_rows, clean_rows)]
    d_inv = [(m["top1_invalid_rate"] - c["top1_invalid_rate"]) * 100.0 for m, c in zip(method_rows, clean_rows)]

    paired = {
        "delta_quality_ooc_pp": log_cluster_bootstrap_ci(d_qual, logs),
        "delta_ooc_pp": log_cluster_bootstrap_ci(d_ooc, logs),
        "delta_native_pp": log_cluster_bootstrap_ci(d_nat, logs),
        "delta_top1_regret_pdms": log_cluster_bootstrap_ci(d_reg, logs),
        "delta_selected_pdms": log_cluster_bootstrap_ci(d_sel, logs),
        "delta_invalid_pp": log_cluster_bootstrap_ci(d_inv, logs),
    }

    # Joint E2E Gate: improves quality ranking AND does not worsen regret, native, or safety!
    joint_gate = bool(
        paired["delta_quality_ooc_pp"]["mean"] > 0.0
        and paired["delta_top1_regret_pdms"]["mean"] <= 0.0
        and paired["delta_native_pp"]["mean"] >= -1.0
        and paired["delta_invalid_pp"]["mean"] <= 0.0
    )

    # Composite E2E selection score (balances quality ranking + top-1 PDMS + regret + safety)
    e2e_score = (
        1.0 * paired["delta_quality_ooc_pp"]["mean"]
        + 1.5 * paired["delta_selected_pdms"]["mean"]
        - 1.0 * max(0.0, paired["delta_invalid_pp"]["mean"])
        - 0.5 * max(0.0, -paired["delta_native_pp"]["mean"] - 0.5)
    )

    return {
        "n_scenes": len(method_rows),
        "metrics": summary,
        "paired_vs_clean": paired,
        "joint_e2e_gate_pass": joint_gate,
        "e2e_composite_score": float(e2e_score),
    }


def init_wandb_run(
    enabled: bool,
    project: str,
    name: str,
    group: str,
    config: dict,
    tags: Optional[List[str]] = None,
    project_root: Optional[Path] = None,
):
    """Initialize a W&B run using `.env` `WANDB_API_KEY` if enabled; returns run or None."""
    if not enabled:
        return None
    try:
        from dotenv import load_dotenv
        if project_root is not None:
            load_dotenv(project_root / ".env")
    except Exception:
        pass
    import wandb

    api_key = os.environ.get("WANDB_API_KEY")
    if api_key:
        wandb.login(key=api_key, relogin=False)
    return wandb.init(
        project=project,
        name=name,
        group=group,
        config=config,
        tags=tags or [],
        reinit=True,
    )


def flatten_e2e_for_wandb(prefix: str, agg: dict) -> Dict[str, float]:
    """Flatten aggregated E2E dict into clean scalar W&B log keys."""
    flat: Dict[str, float] = {}
    for k, v in agg["metrics"].items():
        if np.isfinite(v):
            flat[f"{prefix}/{k}"] = float(v)
    for k, ci in agg["paired_vs_clean"].items():
        if np.isfinite(ci["mean"]):
            flat[f"{prefix}/{k}"] = float(ci["mean"])
            flat[f"{prefix}/{k}_ci_low"] = float(ci["ci_low"])
            flat[f"{prefix}/{k}_ci_high"] = float(ci["ci_high"])
    flat[f"{prefix}/joint_e2e_gate_pass"] = float(agg["joint_e2e_gate_pass"])
    flat[f"{prefix}/e2e_composite_score"] = float(agg["e2e_composite_score"])
    return flat
