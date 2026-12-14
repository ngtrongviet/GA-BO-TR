import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lira  # noqa: E402,F401
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from lira.acquisition import Acquisition  # noqa: E402
from lira.bo import trust_region  # noqa: E402
from lira.gp import fit_gp  # noqa: E402
from lira.problems import make_problem  # noqa: E402


@pytest.fixture(scope="session")
def frozen():
    """A fitted GP on Rastrigin data with points clustered near the incumbent, and its box."""
    p, rng, d = make_problem("bbob:f=15,i=1,d=5"), np.random.RandomState(0), 5
    X = np.vstack([rng.rand(30, d), np.clip(0.5 + 0.1 * rng.randn(30, d), 0, 1)])
    y = np.array([p(x) for x in X])
    gp = fit_gp(X, y)
    lo, hi = trust_region(X[np.argmin(y)], 0.8, gp.ls)
    return gp, Acquisition(gp, "logei"), lo, hi
