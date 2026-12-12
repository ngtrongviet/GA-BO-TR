"""Run provenance: git commit, package versions, device, timestamps."""
from __future__ import annotations

import datetime as _dt
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from lira.utils.device import device_info

TRACKED_PACKAGES = (
    "lira", "torch", "botorch", "gpytorch", "linear_operator", "numpy", "scipy", "pandas",
    "scikit-learn", "cma", "ioh", "joblib", "pyyaml",
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def package_versions(pkgs: tuple[str, ...] = TRACKED_PACKAGES) -> dict[str, str]:
    out = {"python": sys.version.split()[0]}
    for p in pkgs:
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = "n/a"
    return out


def git_info(repo: Path = REPO_ROOT) -> dict[str, Any]:
    def _run(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(repo), *args], stderr=subprocess.DEVNULL, text=True).strip()

    try:
        commit = _run("rev-parse", "HEAD")
        dirty = bool(_run("status", "--porcelain", "--untracked-files=no"))
        branch = _run("rev-parse", "--abbrev-ref", "HEAD")
        return {"commit": commit, "dirty": dirty, "branch": branch}
    except Exception:
        return {"commit": "unknown", "dirty": None, "branch": None}


def now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def collect_provenance() -> dict[str, Any]:
    return {"timestamp": now_iso(), "git": git_info(), "packages": package_versions(), "device": device_info(),
            "argv": list(sys.argv)}
