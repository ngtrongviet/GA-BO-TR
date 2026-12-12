# Superseded artefacts

`legacy_regression_d5.{json,log}` — produced on 2026-12-12 by an early version of
`src/lira/legacy/phase3.py` that did **not** apply the notebooks' global
`torch.set_default_dtype(torch.double)`.  BoTorch then stored `best_f` in float32,
so this run is not a faithful legacy reproduction.  Kept for the record; replaced by
`experiments/reports/legacy_regression_d5_v2.json`.
