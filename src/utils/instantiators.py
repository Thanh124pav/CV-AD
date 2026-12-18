"""Hydra instantiation helpers for Lightning callbacks and loggers."""

from __future__ import annotations

from typing import List

import hydra
from omegaconf import DictConfig


def instantiate_callbacks(callbacks_cfg: DictConfig | None) -> List:
    """Instantiate all Lightning callbacks defined in a Hydra config dict."""
    callbacks: List = []
    if not callbacks_cfg:
        return callbacks

    for _, cb_conf in callbacks_cfg.items():
        if isinstance(cb_conf, DictConfig) and "_target_" in cb_conf:
            callbacks.append(hydra.utils.instantiate(cb_conf))
    return callbacks


def instantiate_loggers(logger_cfg: DictConfig | None) -> List:
    """Instantiate all Lightning loggers defined in a Hydra config dict."""
    loggers: List = []
    if not logger_cfg:
        return loggers

    for _, lg_conf in logger_cfg.items():
        if isinstance(lg_conf, DictConfig) and "_target_" in lg_conf:
            loggers.append(hydra.utils.instantiate(lg_conf))
    return loggers
