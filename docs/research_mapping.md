# Research mapping

| Proposal | Code | Check |
|---|---|---|
| Inner gap | `frozen.gap`, `frozen.study` | `test_gap_definition` |
| Proposition 1, rank invariance | `solvers.py` (GA, CMA-ES, Sobol, DE, PSO) | `test_proposition_1_...`; control: `test_lbfgsb_is_not_rank_invariant` |
| Proposition 2, same topology | `acquisition.value_grad` | `test_proposition_2_gradients_are_parallel` |
| 2x2 decomposition (RQ2) | `frozen.study` step 5, `analysis.decomposition` | `test_study_identities`, `test_two_by_two_starts_are_shared` |
| Proposition 3, routing rule (conditional form, S-27) | `selectors.DerivedStageA` | `test_derived_rule_is_the_formula_...`, `test_derived_rule_at_protocol_k_...` |
| Start census | `frozen.study` steps 2 and 7 | Figure 4 |
| Proposition 4 | `analysis.routing_vs_splitting` | identity asserted at run time |
| Algorithm 1 | `bo.run_bo` | `test_every_harness_arm_spends_both_budgets` |
| Trust region | `bo.TurboState`, `bo.trust_region` | `test_turbo_state_machine`, `test_restart_...` |
| Probe, warm starts | `solvers.make_probe` | `test_budget_is_spent_exactly_...` |
| Feature table | `features.py` | `test_features_selectors.py` |
| Stage B, depth-2 tree | `selectors.StageB` | `test_router_learns_the_toy_rule_...` |
| Hedge, per-run selector | `selectors.Exp3`, arm `per_run` | `test_exp3_...`, `test_per_run_...` |
| Context-only, all-ELA, learned stage A, probe reuse, probe size | `analysis.held_out`, `probe_reuse`, `probe_size_*` | `test_pipeline_end_to_end` |
| Rubber Ruler Test | `analysis.rubber_ruler` | `test_rubber_ruler_*` |
| Leave-one-function-out | `experiments.stage_train`, guard in `bo.run_bo` | `test_leakage_guard` |
| Arms table | `bo.HARNESS_ARMS`, `baselines.OUTER_BASELINES` | `test_full_plan_matches_the_proposal` |
| Problems | `problems.py` | `test_problem_optima` |
| Statistics | `stats.py` | `test_stats.py` |
| Gates | G0: block `g0`, `price`; G1's power: stage `pilot` (`analysis.stage_pilot`); G1 to G4: `analysis.gate_g*`, frozen in `gates/` | `test_pipeline_end_to_end` |
| Time-matched rerun | `run --time-matched`, `bo.time_matched` | `test_time_matching_scales_budgets` |
| Tables 2 to 5, figures 1 to 7 | `analysis.analyse`, `figures.py` | `results/<scale>/tables`, `figures` |

Not implemented: the stretch theorem, the noise extension (proposal: only if RQ1 to RQ4 pass), and Table 1, which is
a literature table.
