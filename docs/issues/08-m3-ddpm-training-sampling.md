# [M3] DDPM training and sampling with provenance (stretch goal)
Labels: member-3,diffusion,stretch

**Owner:** Member 3 · **Guide:** docs/member3_diffusion.md · **Depends on:** #07, #02, and a shared sampling and manifest helper with M2 (#06)

## Tasks
- [ ] Training on `subsample_train_patients(..., cfg["diffusion"]["real_fraction"], ...)`, calling `tracker.save_training_data`.
- [ ] Training step: MSE on noise, AdamW, gradient clipping, EMA.
- [ ] Seeded ancestral sampler, and the same `generate` signature as the GAN.
- [ ] Sampling script: call `inherit_training_data` and write `synthetic_diffusion_f<fraction>.csv`.
- [ ] Measure and report the sampling time on your hardware.

## Acceptance criteria
- [ ] Same provenance and validity rules as the GAN (#06).
- [ ] Deterministic sampling given a seed.
- [ ] When both fractions are valid, open a PR setting `diffusion.enabled: true`. This adds `real_diffusion` and `real_diffusion_filtered`, making 36 classifier runs. Core runs are unaffected.
- [ ] If resources run out, the issue is closed with a written summary of what works. The core study doesn't depend on it.
