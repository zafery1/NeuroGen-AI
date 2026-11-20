# [M1] Traditional augmentation transform for the classifier
Labels: member-1,data

**Owner:** Member 1 · **Guide:** docs/member1_data.md · **Depends on:** none (can start immediately)

## Tasks
- [ ] Implement `build_train_transform(cfg)` using `data.traditional_aug`: flip, small rotation, translation and brightness jitter.
- [ ] Input and output are `float32 [1,H,W]` in `[-1,1]`, and the output range must be preserved.
- [ ] Tests: shape and range are preserved; the result is reproducible under `set_seed`; it works at 64 and 128 px.

## Acceptance criteria
- [ ] Used only for training data (documented in the docstring).
- [ ] `pytest` passes.
