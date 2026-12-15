"""LIRA: Landscape-Informed Routing of Acquisition maximization."""
import os

# One thread per process: runs are parallelised over processes, and BLAS
# threading changes floating-point summation order between machines.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

__version__ = "0.1.0"
