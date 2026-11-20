# [M5] ResNet18 classifier, training and evaluation, training-set builder
Labels: member-5,classifier

**Owner:** Member 5 · **Guide:** docs/member5_classification.md · **Depends on:** none (start with the `real_only` condition on dummy data)

## Tasks
- [ ] `resnet18(weights=None)` with a 1-channel `conv1` and 2 outputs. Document any stem change made for 64 px input.
- [ ] Training: early stopping on `val_f1`, save `best.pt`, then evaluate on test **once**.
- [ ] Metrics: accuracy, precision, recall, F1, AUROC and the confusion matrix, unit-tested against hand-computed values.
- [ ] Training-set builder:
  - `subsample_train_patients(real, fraction, cfg["experiments"]["subset_seed"])`
  - `assert_synthetic_within_patients` before adding any synthetic rows
  - `combine_manifests`
- [ ] Tests:
  - fraction subsets are respected
  - val and test are real only and identical across conditions
  - a 100%-fraction generator is **rejected** for the 10% condition

## Acceptance criteria
- [ ] No pretrained weights. The test split is not used before the final evaluation.
- [ ] `pytest` passes.
