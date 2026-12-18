"""Compatibility shim re-exporting shared ranking metrics from `src.utils.ranking`."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.utils.ranking import new_acc_fast, pair_accuracy, rank_metrics

__all__ = ["rank_metrics", "new_acc_fast", "pair_accuracy"]
