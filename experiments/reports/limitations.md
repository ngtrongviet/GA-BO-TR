# Limitations (design-level; result-dependent limitations are added with the results)

1. **Empirical reference, not a global optimum.** All gaps are relative to `M̂`, the best LogEI
   value found by any run including 5× budget references.  A gap of 0 means "as good as
   the best we found", not "optimal".  Reference sensitivity is reported (notebook 04).
2. **Analytic EI/LogEI only (q = 1).**  The legacy method used MC qLogEI with a diversity term;
   results do not directly transfer to MC or batch acquisitions (D-03, provisional).
3. **Budget unit.**  Primary results charge only acquisition values (`grad_cost = 0`), which
   favours L-BFGS-B; the `grad_cost = 1` sensitivity analysis is planned but not yet run (D-04).
4. **Frozen-problem distribution depends on the trajectories that produced it.**  Drivers are
   rotated to reduce this (D-10), but inner problems seen by a LIRA-driven run may differ.
5. **Pilot scale.**  Pilot results use one BBOB instance, d ∈ {5, 10}, few seeds; with 24 functions
   as statistical units the power of paired tests is limited.  Pilot results inform go/no-go only.
6. **Generators.**  MA-BBOB is used for cross-generator tests; it is built from BBOB components,
   so it is not a fully independent distribution.  Real-world problems are not included.
7. **Hyper-parameters of the inner solvers** are fixed at reasonable defaults, not tuned per solver;
   a different tuning could change which solver is "best".
8. **Wall-clock.**  Budgets equalise evaluations, not time; L-BFGS-B is ~10× slower per inner problem
   on CPU in our implementation.  Time is reported but not equalised.
