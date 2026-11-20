# [M5] Experiment grid and statistical analysis
Labels: member-5,classifier,experiments

**Owner:** Member 5 · **Guide:** docs/member5_classification.md · **Depends on:** #11, #06, #10

## Tasks
- [ ] `run_experiments`: loop over the core grid, `conditions` × `real_fractions` × `seeds` = 4 × 2 × 3 = 24 runs, plus `optional_conditions` when their manifests exist, and append to `results/{size}/experiments.csv` (schema in data_contracts.md §6).
- [ ] Make the grid resumable: skip runs already in the results file.
- [ ] Skip a condition when its manifest is missing, and log a warning.
- [ ] Analysis: mean ± std, F1 and AUROC plotted against `real_fraction`, and paired differences from `real_only`.
- [ ] Estimate the total compute time before launching the full grid.

## Acceptance criteria
- [ ] Every row can be traced to its classifier run and generation run.
- [ ] Results cover 3 or more seeds.
