# [M4] Convolutional autoencoder (trained from scratch)
Labels: member-4,quality

**Owner:** Member 4 · **Guide:** docs/member4_quality.md · **Depends on:** #02 for real data (dummy data until then)

## Tasks
- [ ] `ConvAutoencoder(cfg)` with `encode(x) -> [B, latent_dim]` and `forward(x) -> recon`, at 64 and 128 px.
- [ ] Implement `neurogen/quality/train.py::train_autoencoder` (`scripts/train_autoencoder.py`). Train **twice**, with `quality.real_fraction` 1.0 and 0.25, using run name `train_f<fraction>` and calling `save_training_data`.
- [ ] Log `recon_mse` for train and val, and save `best.pt` selected on val.
- [ ] Tests: shapes; a one-step smoke test.

## Acceptance criteria
- [ ] Never trained on val or test data. Each fraction's autoencoder sees only that fraction's patients.
- [ ] `run_smoke_test.py` shows OK for "train autoencoder".
- [ ] `pytest` passes.
