"""Re-run legacy GA-BO-TR arms on CPU and compare with the stored Phase-3 BBOB results.

Usage:
    python scripts/legacy_regression.py --arms "GA-BO-TR (no diversity)" TuRBO-1 \
        --problems BBOB-f01-i1-d5 BBOB-f08-i1-d5 --seeds 0 1 --out experiments/reports/legacy_regression.json

The stored results (Phase 3/results_gabotr/bbob_sweep.json) are opened read-only.
Comparison metrics per run:
  * first_divergence_eval : index of the first evaluation whose x differs by > atol
  * max_abs_dx_prefix     : max |dx| over the agreeing prefix
  * final_best_stored / final_best_rerun : best-so-far after the full budget
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

ARM_KWARGS = {
    "GA-BO-TR (no diversity)": dict(acq_type="da_ei", gamma_init=0.0, gamma_final=0.0, gamma_decay="cosine", use_trust_region=True),
    "GA-BO-TR (cosine γ)": dict(acq_type="da_ei", gamma_init=1.0, gamma_final=0.05, gamma_decay="cosine", use_trust_region=True),
}


def main() -> None:
    from lira.legacy import phase3 as L
    from lira.utils.provenance import collect_provenance

    ap = argparse.ArgumentParser()
    ap.add_argument("--stored", default="Phase 3/results_gabotr/bbob_sweep.json")
    ap.add_argument("--arms", nargs="+", default=["GA-BO-TR (no diversity)", "TuRBO-1"])
    ap.add_argument("--problems", nargs="+", default=["BBOB-f01-i1-d5"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--atol", type=float, default=1e-8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    stored = json.load(open(args.stored))
    rows = []
    for arm in args.arms:
        for name in args.problems:
            fid = int(name.split("-f")[1][:2])
            inst = int(name.split("-i")[1].split("-")[0])
            dim = int(name.split("-d")[1])
            tf = L.make_bbob(fid, inst, dim)
            n_init = max(5, dim)
            n_iter = max(5, 20 * dim - n_init)
            for s in args.seeds:
                L.reset_bbob(tf)
                if arm == "TuRBO-1":
                    algo = L.TuRBO1Baseline(bounds=tf.bounds, n_init=n_init, n_iter=n_iter, seed=s)
                else:
                    algo = L.GA_BO_TR(bounds=tf.bounds, n_init=n_init, n_iter=n_iter, seed=s, **ARM_KWARGS[arm])
                t0 = time.time()
                r = algo.run(tf, name)
                wall = time.time() - t0
                ref = next(x for x in stored[arm][name] if x["seed"] == s)
                Xs = np.asarray(ref["x_history"])
                Xr = np.asarray(r.x_history)
                n = min(len(Xs), len(Xr))
                dx = np.max(np.abs(Xs[:n] - Xr[:n]), axis=1)
                bad = np.nonzero(dx > args.atol)[0]
                first = int(bad[0]) if len(bad) else None
                rows.append(dict(arm=arm, problem=name, seed=s, n_evals_stored=len(Xs), n_evals_rerun=len(Xr),
                                 first_divergence_eval=first, n_init=n_init,
                                 max_abs_dx_prefix=float(dx[: (first if first is not None else n)].max()) if n else None,
                                 final_best_stored=float(ref["best_values"][-1]), final_best_rerun=float(r.best_values[-1]),
                                 f_opt=float(tf.global_optimum), wall_time_rerun=wall, wall_time_stored=float(ref["wall_time"])))
                print(json.dumps(rows[-1]), flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"provenance": collect_provenance(), "atol": args.atol, "rows": rows}, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
