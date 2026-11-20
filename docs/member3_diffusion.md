# Member 3: Conditional diffusion model (stretch goal)

## Objective

Implement a class-conditional DDPM with a U-Net noise predictor, trained from scratch on real training images. Produce a synthetic manifest in exactly the same format as the GAN, so the rest of the pipeline treats it the same way.

> **Priority:** this is a stretch goal, developed **independently** of the core study. `diffusion.enabled` is `false` by default. When both diffusion fractions are trained and their manifests are valid, setting it to `true` adds `real_diffusion` and `real_diffusion_filtered` to the grid (24 → 36 classifier runs). The same matched-count and provenance rules apply. Nothing in the core depends on diffusion.
>
> - If GPU time or schedule gets tight, the project still succeeds with the GAN alone.
> - Until the 64 px pipeline works end to end, help M2 or M4 when they are blocked.
> - Diffusion at 128 px is optional.

## Technologies

PyTorch, a U-Net (residual blocks, GroupNorm, sinusoidal timestep embedding, label embedding added to the time embedding, optional self-attention at the lowest resolution), DDPM (Ho et al. 2020), EMA weights, TensorBoard through `RunTracker`.

## Dependencies

- **Needs:** `real.csv` (M1), or the dummy data until then.
- **Should reuse:** M2's sampling-manifest code. Agree on a shared helper rather than copying it.
- **Blocks:** the `real_diffusion*` experiment conditions for M5.

## Files you own

- `neurogen/diffusion/unet.py`, `ddpm.py`, `train.py`, `sample.py`
- `scripts/train_diffusion.py`, `scripts/sample_diffusion.py`
- the `diffusion:` section of `config.yaml`
- `tests/test_diffusion.py`

## Interfaces

**Input:** the same as M2, using `diffusion.real_fraction`:

- `subsample_train_patients(real, cfg["diffusion"]["real_fraction"], cfg["experiments"]["subset_seed"])`
- `tracker.save_training_data(subset)`, which is required
- `ManifestDataset(subset, image_size)`

Train one model per data fraction you report: 1.0 first, then 0.25 if time allows. The diffusion conditions are optional (`experiments.optional_conditions`). Sampling runs must call `tracker.inherit_training_data(checkpoint_path)`.

**Models:**

```python
UNet(cfg)(x_t: [B,1,H,W], t: [B] long, labels: [B] long) -> eps_hat [B,1,H,W]
```

The number of resolution levels comes from `diffusion.channel_multipliers`. It must work for 64 and 128.

**Generator function:** the same `generate(model, labels, device, seed)` signature as the GAN, returning `[-1,1]` images.

**Outputs:**

- `outputs/runs/diffusion/<run_id>/` with `model_state={"model": ..., "ema": ...}`
- images in `data/synthetic/{size}/diffusion/<sampling_run_id>/...`
- `data/manifests/{size}/synthetic_diffusion_f<fraction>.csv` with `source=diffusion`. Otherwise it follows the same rules as GAN rows.

## Suggested development order

1. **Noise schedule** (`ddpm.py`): linear and cosine `betas`, `alphas_cumprod`, and `q_sample(x0, t, noise)`. Unit-test the shapes, that values stay in (0,1), and that `alphas_cumprod` decreases monotonically.
2. **U-Net** for 64 px. Unit-test the output shape at 64 and 128 and that conditioning changes the output.
3. **Training step.** Random `t`, MSE between true and predicted noise, AdamW, gradient clipping and EMA. Log `loss`. Run a one-step smoke test on dummy data.
4. **Reverse sampler** (ancestral DDPM). Seed it via `make_generator(seed)` so sampling is reproducible. Save sample grids every `sample_every` epochs, using EMA weights.
5. **Real training at 64 px.** Expect it to be much slower than the GAN. Use `diffusion.sampling_steps` with fewer steps for monitoring grids.
6. **Optional speed-ups.** DDIM-style strided sampling for generating large sets, or classifier-free guidance (label dropout during training). Add these only after the basic version works, and document them.
7. **Sample and write the manifest.** Same procedure as M2.

## Deliverables

- A trained DDPM at 64 px
- `synthetic_diffusion_f<fraction>.csv` plus images
- Sample grids and the loss curve
- Tests:
  - schedule
  - U-Net shapes at 64 and 128
  - one training-step smoke test
  - deterministic sampling with a tiny number of steps
  - the manifest is valid

## Acceptance criteria

- [ ] Trains only on real train rows (the guard is called), and records `training_data.csv`. Sampling runs inherit it.
- [ ] Same checkpoint and seed give the same images.
- [ ] The manifest passes `check_manifest.py --check-files` together with `real.csv`.
- [ ] Works at both 64 and 128 through config alone.
- [ ] Sampling time for the full set is measured and reported on your hardware (CPU, MPS or CUDA).

## Pitfalls

- Sampling 1000 steps × 2000 images is slow on MPS or CPU. Plan time for it, or use strided sampling.
- Mismatched normalisation. The model must work in `[-1, 1]` and the final output must be clamped.
- Running EMA updates on the wrong device. Keep the EMA model on the same device as the model.
