# [M5] ResNet18 classifier, training and evaluation, training-set builder
Labels: member-5,classifier

**Owner:** Member 5 · **Guide:** docs/member5_classification.md · **Depends on:** none (start with the `real_only` condition on dummy data)

## Tasks
- [ ] `resnet18(weights=None)` with a 1-channel `conv1` and 2 outputs. Document any stem change made for 64 px input.
- [ ] Training: early stopping on `val_f1`, save `best.pt`, then evaluate on test **once**.
- [ ] Metrics: accuracy, precision, recall, F1, AUROC and the confusion matrix, unit-tested against hand-computed values.
- [ ] Training-set builder, following the `experiment_design` protocol (reference: `tests/test_smoke_pipeline.py`):
  - `subsample_train_patients(real, fraction, cfg["experiments"]["subset_seed"])`
  - `load_condition_pool`, which gives an actionable `MissingManifestError` if a required synthetic manifest is missing or unscored
  - `added_image_counts` + `sample_added_rows`, so every augmentation condition gets the same per-label counts
  - `real_traditional_aug` = real images + an augmented second copy of the drawn images
  - `assert_synthetic_within_patients`, plus `assert_run_within_patients` for the autoencoder in filtered conditions
  - `combine_manifests`
- [ ] Tests:
  - fraction subsets are respected
  - val and test are real only and identical across conditions
  - added-image counts are identical across augmentation conditions
  - a 100%-fraction generator or autoencoder is **rejected** for the 25% condition

## Acceptance criteria
- [ ] No pretrained weights. The test split is not used before the final evaluation.
- [ ] `pytest` passes.
