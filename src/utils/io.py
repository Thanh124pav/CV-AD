"""Shared atomic JSON I/O and run status helpers."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any


def dump_json(path: str | Path, obj: Any) -> None:
    """Atomically write JSON via a `.tmp` sibling file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=True))
    temp.replace(target)


def write_status(run_dir: str | Path, stage: str, **kwargs: Any) -> None:
    """Record current pipeline stage and PID in `<run_dir>/status.json`."""
    dump_json(
        Path(run_dir) / "status.json",
        dict(
            stage=stage,
            utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            pid=os.getpid(),
            **kwargs,
        ),
    )
