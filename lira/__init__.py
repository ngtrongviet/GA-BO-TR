"""LIRA: Landscape-Informed Routing of Acquisition maximization."""
import os
import sys

# One thread per process: runs are parallelised over processes, and BLAS threading changes
# floating-point summation order between machines.  Set, not defaulted: a value already in the
# environment (e.g. OMP_NUM_THREADS=4) would otherwise win and change the numbers.
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")
for _v in THREAD_VARS:
    os.environ[_v] = "1"

__version__ = "0.1.0"


def pin_threads():
    """One thread in every BLAS/OpenMP pool and in torch.

    The environment variables act only on libraries loaded after them; this also covers
    numpy or torch imported before lira.  Called by every run and study task.
    """
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    import torch
    torch.set_num_threads(1)


def thread_state() -> dict:
    """Threads in use, stored in every run's metadata."""
    from threadpoolctl import threadpool_info
    state = {"env": {v: os.environ.get(v) for v in THREAD_VARS},
             "pools": sorted({(p["internal_api"], p["num_threads"]) for p in threadpool_info()})}
    if "torch" in sys.modules:
        state["torch"] = sys.modules["torch"].get_num_threads()
    return state
