# [M5] Experiment grid and statistical analysis
Labels: member-5,classifier,experiments

**Owner:** Member 5 · **Guide:** docs/member5_classification.md · **Depends on:** #11, #06, #10

## Tasks
- [ ] `run_experiments` iterates over `experiment_grid(cfg)`. By default that is 4 conditions × fractions {0.25, 1.0} × seeds {42, 123, 456} = **24 runs**. It becomes 36 automatically when `diffusion.enabled` is true.
- [ ] Append to `results/{size}/experiments.csv` (schema in data_contracts.md §6, including `n_added_label_0/1` and provenance ids).
- [ ] Make the grid resumable: skip runs already in the results file.
- [ ] If a manifest for an *enabled* condition is missing, stop with a clear error. Don't skip it silently.
- [ ] Analysis:
  - mean ± std over the 3 seeds
  - F1 and AUROC plotted against `real_fraction`
  - paired differences from `real_only`
- [ ] Every results table must state that the seeds vary classifier initialisation, data order and added-image draws, but **not** patient subsets or GAN trainings.
- [ ] Estimate the total compute time before launching the full grid.
- [ ] `run_smoke_test.py` shows OK end to end.

## Acceptance criteria
- [ ] 24 rows for the core grid. Every row can be traced to its classifier, generator and autoencoder runs.
- [ ] Within each (fraction, seed), the added-image counts are identical across augmentation conditions.
