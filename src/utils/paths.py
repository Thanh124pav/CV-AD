"""Centralized project path resolution for CV-AD."""

from __future__ import annotations

import os
import sys
from pathlib import Path

EXPERIMENT_CLUSTERS = (
    "core",
    "cross_architecture",
    "readout_training",
    "visual_grounding",
    "cv_diagnostics",
    "representation_adaptation",
    "confirmation_and_risk",
    "gradient_forecasting",
    "late_layer_interventions",
    "visual_feature_interventions",
    "decision_refinement",
    "patch_interactions",
    "patch_actions_cv",
    "paper_visual_interactions",
)


def get_project_root() -> Path:
    """Resolve the repository root via env override or `.project-root` marker."""
    env_root = os.environ.get("CV_AD_ROOT") or os.environ.get("PROJECT_ROOT")
    if env_root:
        return Path(env_root).resolve()

    here = Path(__file__).resolve()
    for parent in (here.parent, *here.parents):
        if (parent / ".project-root").exists():
            return parent
    return here.parents[2]


PROJECT_ROOT: Path = get_project_root()
DATA_DIR: Path = Path(os.environ.get("DATA_DIR", PROJECT_ROOT / "data"))
RUNS_DIR: Path = Path(os.environ.get("RUNS_DIR", PROJECT_ROOT / "runs"))
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
EXPERIMENTS_DIR: Path = PROJECT_ROOT / "experiments"
SCRIPTS_DIR: Path = PROJECT_ROOT / "scripts"

# Canonical historical run directories preserved for evidence & reproducibility.
SHARED_BANK_RUN_DIR: Path = RUNS_DIR / "toad_visual_grounding_20261209_0143_v2"
CV_DEEP_RUN_DIR: Path = RUNS_DIR / "cv_deep_20261209"


def add_experiment_paths(root: Path | None = None) -> None:
    """Register project root and all clustered experiment directories on `sys.path`."""
    base = Path(root) if root is not None else PROJECT_ROOT
    exp_dir = base / "experiments"
    candidates = [base, exp_dir, *(exp_dir / cluster for cluster in EXPERIMENT_CLUSTERS)]
    for path in reversed(candidates):
        path_str = str(path)
        if path.exists() and path_str not in sys.path:
            sys.path.insert(0, path_str)
