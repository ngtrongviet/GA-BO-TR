"""Train selector artifacts from a solve experiment for closed-loop use.

For every requested (family, feature set) it writes
  <out>/<family>__<featureset>/ALL.joblib          trained on all training groups (for other generators)
  <out>/<family>__<featureset>/<group>.joblib      leave-one-function-out: trained WITHOUT <group>
Each artifact stores its training groups; the closed-loop runner refuses to use an
artifact on a function it was trained on (leakage guard).

    python scripts/train_selectors.py --solve raw/pilot_solve_bbob_v1 --out processed/selectors/pilot_v1 \
        --families rf sbs --feature-sets context+landscape context landscape
"""
from __future__ import annotations

import argparse
import json

from lira.analysis import aggregation as agg
from lira.experiments.configs import resolve_data_path
from lira.selection.features import BASE_SOLVERS, FEATURE_SETS, build_selection_table
from lira.selection.selector import SelectorArtifact, table_matrices, tune_and_fit
from lira.utils.provenance import collect_provenance


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--solve", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--families", nargs="+", default=["rf", "sbs"])
    ap.add_argument("--feature-sets", nargs="+", default=["context+landscape"])
    ap.add_argument("--budget", type=int, default=2000)
    ap.add_argument("--probe-size", type=int, default=256)
    ap.add_argument("--acquisition", default=None, help="restrict training instances to one acquisition")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    res = agg.load_results(resolve_data_path(a.solve))
    runs = agg.solve_runs_frame(res)
    runs = agg.add_gaps(runs, agg.reference_max(runs, agg.reference_frame(res)))
    table = build_selection_table(runs, agg.features_frame(res), agg.context_frame(res), budget=a.budget,
                                  probe_size=a.probe_size)
    if a.acquisition:
        table = table[table["acquisition"] == a.acquisition]
    groups = sorted(table["function_group"].unique())
    solvers = list(BASE_SOLVERS)
    out = resolve_data_path(a.out)
    summary = []
    for fam in a.families:
        for fs in a.feature_sets:
            fn = list(FEATURE_SETS[fs])
            d = out / f"{fam}__{fs}"
            for hold in ["ALL", *groups]:
                tr = table if hold == "ALL" else table[table["function_group"] != hold]
                X, L = table_matrices(tr, fn, solvers)
                sel, info = tune_and_fit(fam, X, L, tr["function_group"].to_numpy(), solvers, fn, a.seed)
                art = SelectorArtifact(sel, fn, solvers, sorted(tr["function_group"].unique()),
                                       meta={"solve_experiment": a.solve, "family": fam, "feature_set": fs,
                                             "held_out": hold, "n_train_instances": int(len(tr)),
                                             "acquisition": a.acquisition, "tuning": info,
                                             "provenance": collect_provenance()})
                art.save(d / f"{hold}.joblib")
                summary.append({"family": fam, "feature_set": fs, "held_out": hold, "n_train": int(len(tr)),
                                "sbs": sel.sbs_, "chosen_hp": info.get("chosen_hp")})
            print(f"{fam}/{fs}: {len(groups) + 1} artifacts -> {d}")
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
