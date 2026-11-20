# Member 2: Conditional GAN (required generative model)

## Objective

Train a class-conditional GAN, from scratch and on real training images only, that generates realistic 64×64 (and 128×128) brain MRI slices for a requested label. Then produce a synthetic manifest for quality filtering and classifier augmentation. The project depends on this component, so it takes priority over diffusion.

## Technologies

PyTorch (`nn.Module`, Adam), a DCGAN-style architecture with label conditioning (projection discriminator or label-embedding concatenation), TensorBoard through `RunTracker`.

## Dependencies

- **Needs:** `real.csv` from M1. Until then, use `python scripts/make_dummy_data.py` and run everything with `--profile smoke`.
- **Blocks:** M4 needs `synthetic_gan_f<fraction>.csv` and M5 needs the filtered version.

## Files you own

- `neurogen/gan/models.py`, `neurogen/gan/train.py`, `neurogen/gan/sample.py`
- `scripts/train_gan.py`, `scripts/sample_gan.py`
- the `gan:` section of `config.yaml`
- `tests/test_gan.py`

## Interfaces

**Input:** the real training patients for `gan.real_fraction`:

```python
real = read_manifest(manifest_path(cfg, "real"))
subset = subsample_train_patients(real, cfg["gan"]["real_fraction"], cfg["experiments"]["subset_seed"])
tracker.save_training_data(subset)          # calls assert_generative_training_set; REQUIRED for provenance
dataset = ManifestDataset(subset, cfg["project"]["image_size"])
```

**One GAN per data fraction.** The core scope needs exactly two GANs: `--set gan.real_fraction=1.0` and `--set gan.real_fraction=0.25`. M5's provenance check rejects synthetic images from a generator that saw more patients than the classifier. The 10 % and 50 % fractions are supported but off by default.

**Run naming** (the smoke runner relies on it): `RunTracker(cfg, "gan", name=f"train_f{fraction:g}")` for training, saving `checkpoints/best.pt`.

**How many images to generate:** M5 adds the *same number* of images in `real_gan` and `real_gan_filtered`, so the QA-passed pool must still be large enough. Set `gan.samples_per_class` to at least `required_samples_per_class(subset_100pct, synthetic_to_real_ratio, expected_pass_rate)`. Use the pass rate M4 measures, or 0.5 until it is known. `sample_added_rows` raises `InsufficientImagesError` if the pool is too small.

**Models:**

```python
Generator(cfg)(z: [B, latent_dim], labels: [B] long) -> [B, 1, H, W]  # tanh, in [-1, 1]
Discriminator(cfg)(x: [B, 1, H, W], labels: [B] long) -> [B]           # logits
```

The number of up- and down-sampling blocks must come from `project.image_size`: 4 blocks for 64, 5 for 128. For example, `n_blocks = int(log2(image_size)) - 2`.

**Shared generator function:** `generate(model, labels, device, seed) -> [B,1,H,W]` (see data_contracts.md §4).

**Outputs:**

| artefact | location |
|---|---|
| training run | `outputs/runs/gan/<run_id>/`. `model_state={"generator","discriminator"}`, `optimizer_state` likewise |
| synthetic images | `data/synthetic/{size}/gan/<sampling_run_id>/<label_name>/<image_id>.png` |
| manifest | `data/manifests/{size}/synthetic_gan_f<fraction>.csv`: `source=gan`, `split=train`, `patient_id` empty, `generation_run_id=<sampling_run_id>`, `quality_status=pending` |

## Suggested development order

1. **Generator and discriminator** for 64 px. Write unit tests for shapes at 64 and 128 and the output range, using a tiny batch on CPU.
2. **Training loop.**
   - Loss: BCE-with-logits. Optional one-sided label smoothing (`gan.label_smoothing`).
   - Optimisers: Adam with `betas`.
   - Use `set_seed`, `get_device` and `RunTracker`.
   - Log `loss_g`, `loss_d`, `d_real_mean` and `d_fake_mean` every epoch.
   - Use **fixed noise plus fixed labels** for sample grids (`sample_every`).
   - Save `last.pt` every `checkpoint_every` epochs.
3. **Smoke test.**
   - Train on dummy data for 1–2 epochs on CPU, inside pytest. Keep it tiny.
   - Make `python scripts/run_smoke_test.py` show OK for the GAN train and sample stages, using the `--profile smoke` settings.
4. **Real training at 64 px.** Watch the grids in TensorBoard. Check for mode collapse (all samples look the same) and for discriminator domination (D loss → 0).
5. **Checkpoint selection.** Choose `best.pt` with a criterion that uses **training and validation data only, never test**. Agree with M4 on one of: lowest latent Fréchet distance to real **val**, a human review of grids, or both. Use the same criterion for both fractions, and document it.
6. **Sampling.**
   - `samples_per_class` images per label, generated with `generate(...)` and a fixed seed.
   - Write the PNGs with `image_io.save_tensor_batch`.
   - Write the manifest with `write_manifest`.
   - Call `tracker.inherit_training_data(checkpoint_path)`. Without this, M5 cannot use the images.
   - Call `tracker.add_info(samples_per_class=...)`.
   - Write each fraction's manifest to `manifest_path(cfg, "gan", fraction=cfg["gan"]["real_fraction"])`, which gives `synthetic_gan_f0.25.csv` and `synthetic_gan_f1.csv`.
7. **Scale to 128 px.** Training may need a lower learning rate or more epochs. Record what changed.
8. **Optional stabilisers** if training is unstable: spectral norm in D, a hinge loss, and instance noise. Add one at a time and record each.

## Deliverables

- Trained generator checkpoints for 64 (required) and 128 (if resources allow)
- `synthetic_gan_f<fraction>.csv` plus images
- A sample-grid figure per class, and loss curves
- Tests:
  - shapes at 64 and 128
  - output range
  - `generate` is deterministic for the same seed
  - the sampling manifest passes `validate_manifest`
  - a one-step training smoke test on dummy data

## Acceptance criteria

- [ ] Training refuses any manifest except real train (it calls the guard).
- [ ] Every training run has `training_data.csv`, and every sampling run inherits it. `assert_synthetic_within_patients` passes for the matching fraction and fails for a smaller one.
- [ ] Generators exist for fractions 1.0 and 0.25 (64 px).
- [ ] The same config and seed give the same samples from the same checkpoint.
- [ ] `check_manifest.py data/manifests/64/real.csv data/manifests/64/synthetic_gan_f1.csv --check-duplicates` passes.
- [ ] Generated grids are visibly class-dependent (tumor vs non-tumor) and diverse.
- [ ] Works at both `image_size` 64 and 128 without code changes.
- [ ] `pytest` passes on CPU in a reasonable time.

## Pitfalls

- Using val or test images, or a pretrained network, for anything during training.
- Choosing checkpoints by test-set classifier accuracy. That is leakage.
- BatchNorm in D with tiny batches. Keep batch size ≥ 32, or use spectral norm without BN.
- Forgetting `model.eval()` and `torch.no_grad()` when sampling.
