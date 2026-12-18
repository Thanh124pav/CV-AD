"""Shared runtime constants and helpers for CV-AD experiment scripts."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch  # noqa: F401 (re-exported for scripts using `from common import *`)

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.utils.io import dump_json as dump
from src.utils.io import write_status as _write_status
from src.utils.paths import (
    CV_DEEP_RUN_DIR as R,
    PROJECT_ROOT as P,
    SHARED_BANK_RUN_DIR as OLD,
    add_experiment_paths,
)
from src.utils.ranking import pair_accuracy

add_experiment_paths(P)

ROWS = json.loads((P / "data/manifest.json").read_text())["scenes"]


def status(stage, **kw):
    _write_status(R, stage, **kw)
