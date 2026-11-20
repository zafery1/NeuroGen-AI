# [M4] Convolutional autoencoder (trained from scratch)
Labels: member-4,quality

**Owner:** Member 4 · **Guide:** docs/member4_quality.md · **Depends on:** #02 for real data (dummy data until then)

## Tasks
- [ ] `ConvAutoencoder(cfg)` with `encode(x) -> [B, latent_dim]` and `forward(x) -> recon`, at 64 and 128 px.
- [ ] Train on the same patient fraction as the generator being scored (`quality.real_fraction`), calling `save_training_data`.
- [ ] Log `recon_mse` for train and val, and save `best.pt` selected on val.
- [ ] Tests: shapes; a one-step smoke test.

## Acceptance criteria
- [ ] Never trained on val or test data.
- [ ] `pytest` passes.
