"""Hardware detection and device / dtype policy.

Policy (docs/scientific_decisions.md, D-07):
* All GP and acquisition computations use float64.
* ``device: auto`` selects CPU unless CUDA is available *and* the caller asked
  for ``prefer_cuda``; the GP problems in this project are small (n <= ~500),
  where CPU float64 is usually as fast as GPU and is bit-reproducible.
* Frozen-problem replays always happen on the device recorded in the
  experiment config; CPU and CUDA results are *not* expected to be bitwise equal.
"""
from __future__ import annotations

import os
import platform
from typing import Any

import torch

DTYPE = torch.float64


def resolve_device(spec: str | None = "auto", prefer_cuda: bool = False) -> torch.device:
    spec = (spec or "auto").lower()
    if spec == "auto":
        if prefer_cuda and torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if spec.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"device {spec!r} requested but CUDA is not available")
    return torch.device(spec)


def configure_threads(n_threads: int | None) -> None:
    """Limit intra-op threads (important when running many worker processes)."""
    if n_threads is not None and n_threads > 0:
        torch.set_num_threads(int(n_threads))
        os.environ.setdefault("OMP_NUM_THREADS", str(n_threads))


def device_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
        "cpu_count": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        info["cuda_device_count"] = torch.cuda.device_count()
        info["cuda_device_names"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        info["cuda_version"] = torch.version.cuda
    try:
        import psutil  # optional

        info["total_memory_gb"] = round(psutil.virtual_memory().total / 2**30, 2)
    except Exception:
        try:
            info["total_memory_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 2)
        except (ValueError, OSError, AttributeError):
            pass
    return info
