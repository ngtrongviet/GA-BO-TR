"""Experiment configuration: YAML files -> plain dicts with a stable hash.

Paths are resolved relative to ``$LIRA_DATA_ROOT`` (default: ``<repo>/experiments``)
so the same config runs unchanged on the laptop and on the desktop.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

from lira.datasets.serialization import content_hash
from lira.utils.provenance import REPO_ROOT

TASK_TYPES = ("capture", "solve", "closed_loop")


def data_root() -> Path:
    return Path(os.environ.get("LIRA_DATA_ROOT", REPO_ROOT / "experiments")).resolve()


def resolve_data_path(p: str | Path) -> Path:
    p = Path(os.path.expandvars(str(p)))
    return p if p.is_absolute() else data_root() / p


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict) or "name" not in cfg or "type" not in cfg:
        raise ValueError(f"{path}: config needs 'name' and 'type'")
    if cfg["type"] not in TASK_TYPES:
        raise ValueError(f"{path}: unknown experiment type {cfg['type']!r}; expected one of {TASK_TYPES}")
    cfg = copy.deepcopy(cfg)
    cfg["_config_path"] = str(Path(path).resolve())
    return cfg


def config_hash(cfg: dict[str, Any]) -> str:
    """Hash of the scientific content (keys starting with '_' and 'runtime' are excluded)."""
    return content_hash({k: v for k, v in cfg.items() if not k.startswith("_") and k != "runtime"})


def expand_problems(spec: dict[str, Any] | list[str]) -> list[str]:
    """``problems`` may be an explicit list or a grid, e.g.
    ``{generator: bbob, f: [1, 2], i: [1], d: [5, 10]}``."""
    if isinstance(spec, list):
        return [str(s) for s in spec]
    gen = spec["generator"]
    if gen == "bbob":
        return [f"bbob:f={f},i={i},d={d}" for f in spec["f"] for i in spec.get("i", [1]) for d in spec["d"]]
    if gen == "mabbob":
        return [f"mabbob:i={i},d={d}" for i in spec["i"] for d in spec["d"]]
    if gen == "gpsample":
        return [f"gpsample:s={s},d={d},ls={spec.get('ls', 0.2)}" for s in spec["s"] for d in spec["d"]]
    raise ValueError(f"unknown generator {gen!r}")
