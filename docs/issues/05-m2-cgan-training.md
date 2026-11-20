# [M2] cGAN training loop with provenance (one GAN per data fraction)
Labels: member-2,gan

**Owner:** Member 2 · **Guide:** docs/member2_gan.md · **Depends on:** #04, and #02 for real data (use `scripts/make_dummy_data.py` until then)

## Tasks
- [ ] Select the training data:
  ```python
  subset = subsample_train_patients(real, cfg["gan"]["real_fraction"], cfg["experiments"]["subset_seed"])
  tracker.save_training_data(subset)
  ```
- [ ] Use `set_seed`, `get_device` and `RunTracker`. Log `loss_g`, `loss_d`, `d_real_mean` and `d_fake_mean`.
- [ ] Save sample grids from fixed noise and labels every `sample_every` epochs, and checkpoints every `checkpoint_every` epochs (standard format).
- [ ] Choose the best checkpoint **without test data**, and document the criterion.
- [ ] Add a smoke test: 1 step on dummy data, on CPU.
- [ ] Train at 64 px for fractions 1.0 and 0.25 (the core scope needs exactly these two).

## Acceptance criteria
- [ ] Every training run contains `training_data.csv`.
- [ ] Mode collapse and discriminator domination are checked and the findings documented.
- [ ] `pytest` passes.
