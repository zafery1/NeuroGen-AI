# Member 4: Image quality assessment and filtering

## Objective

Measure how realistic, diverse and novel the synthetic images are, without any pretrained network. Use those measurements to filter them, so that M5 can compare augmenting with *all* synthetic images against augmenting with *filtered* ones.

## Technologies

PyTorch (a convolutional autoencoder trained from scratch), scikit-image (`structural_similarity`), NumPy/SciPy-style linear algebra for the Fréchet distance, pandas, matplotlib.

## Dependencies

- **Needs:**
  - `real.csv` (M1)
  - `synthetic_gan_f<fraction>.csv` (M2), and `synthetic_diffusion_f<fraction>.csv` (M3) if it exists

  Until then, build against dummy data. You can treat a few dummy images as fake "synthetic" rows (`tests/helpers.synthetic_row`).
- **Blocks:** the `real_gan_filtered` condition for M5. The core needs **2 autoencoder trainings**, at fractions 1.0 and 0.25.

## Files you own

- `neurogen/quality/autoencoder.py`, `metrics.py`, `filter.py`
- `scripts/assess_quality.py`
- the `quality:` section of `config.yaml`
- `tests/test_quality.py`

## Interfaces

**Autoencoder:**

- Train on the **same real patient subset as the generator being scored**: `quality.real_fraction`, with `subsample_train_patients` and `tracker.save_training_data(subset)`. An autoencoder trained on 100% of patients would let information from unavailable patients influence which synthetic images pass at small fractions.
- Interface: `ConvAutoencoder(cfg)`, `.encode(x) -> [B, latent_dim]`, `forward(x) -> recon`. Must work at 64 and 128.
- Checkpoints go to `outputs/runs/quality/<run_id>/`.

**Scores per synthetic image.** Add these columns to the manifest:

| column | meaning |
|---|---|
| `recon_error` | autoencoder MSE. A high value means off-distribution or implausible. |
| `max_ssim_to_train` | SSIM to the most similar image in the **generator's own training set** (same label). Load that set with `provenance.load_generator_training_data(cfg, source, generation_run_id)`. |
| `nearest_train_image_id` | that image's `image_id` |
| `is_duplicate` | `max_ssim_to_train > duplicate_ssim_threshold` (memorised copy) or an exact pixel-hash match |

**Set-level metrics.** Write these to `outputs/runs/quality/<run_id>/quality_report.json`, per source and per label:

- latent Fréchet distance (synthetic vs real val, and real train vs real val as a reference)
- mean and std of `recon_error`
- duplicate rate
- intra-set diversity (mean pairwise SSIM within a random subset)
- pass rate

**Filtering rule.** Calibrate it on **real val** only:

- reject if `recon_error` > `recon_error_percentile` of the real val errors
- reject if `is_duplicate`
- reject if `max_ssim_to_train` < `min_ssim_to_train`

The smoke profile sets `recon_error_percentile: null` (no realism check) and `min_ssim_to_train: 0.0`: its 1-epoch GAN makes noise, and with the real thresholds nothing would pass, leaving the filtered conditions empty. Real runs always use the thresholds above.

Set `quality_status` to `passed` or `rejected`. Save a copy of the input as `*_unscored.csv` before overwriting, and validate before writing.

## Rules for the lean core

- Run `python scripts/train_autoencoder.py --set quality.real_fraction=<f>` once per fraction. Use the run name `train_f<fraction>` and call `save_training_data(subset)`.
- Before filtering a fraction's synthetic manifest, call `assert_run_within_patients(cfg, "quality", ae_run_id, generator_training_patients)`. The autoencoder must not have seen patients the generator didn't see.
- Select the autoencoder checkpoint on **val** reconstruction error and calibrate every threshold on **real val**. Test is never touched.
- Report the **pass rate per class**. M2 uses it to size generation, so the filtered pool can match the unfiltered condition in count (`required_samples_per_class`).

## Suggested development order

1. **Autoencoder model.** Unit-test shapes at 64 and 128, then run a one-step training smoke test.
2. **Train the autoencoder** on real train. Log `recon_mse` for train and val, and save `best.pt` by val loss.
3. **Metrics** (`metrics.py`). Each is a pure function with a unit test on tiny arrays:
   - SSIM nearest neighbour. Do it batched and per label. Use the latent space to shortlist the top-k candidates before computing SSIM, so it scales.
   - Fréchet distance between two sets of latent vectors, using a symmetric matrix square root via eigendecomposition. Test that the distance of a set to itself is ≈ 0.
   - Exact-duplicate hashing.
4. **Calibration.** Compute the real val error distribution and thresholds, and log them in `run_info.json`.
5. **`assess_and_filter`.** Score, filter, write the manifest and report, and produce a figure of the most- and least-realistic examples and the rejected duplicates.
6. **Sanity checks:**
   - real val images scored as if they were synthetic should mostly pass
   - pure noise images should be rejected
   - exact copies of train images should be flagged as duplicates

   Turn these into tests.

## Deliverables

- A trained autoencoder checkpoint
- Scored and filtered `synthetic_gan_f<fraction>.csv`, and `synthetic_diffusion_f<fraction>.csv` if applicable
- `quality_report.json`, plus figures (score histograms, example grids)
- Tests for every metric function, plus the sanity checks above, using dummy data

## Acceptance criteria

- [ ] The autoencoder is trained only on real train, using the same fraction as the generator it scores, and records `training_data.csv`. Thresholds are calibrated only on real val. Test is never used.
- [ ] The filtered manifests pass `check_manifest.py` together with `real.csv`.
- [ ] Memorised copies (exact or SSIM > threshold) are detected in tests.
- [ ] The report explains that the latent Fréchet distance replaces FID and is not comparable with published FID.
- [ ] `pytest` passes.

## Pitfalls

- Comparing synthetic images against val or test for duplicate detection. Compare against **train**, because train is what the generator could have memorised.
- O(N×M) SSIM over the full sets is slow at 128 px. Shortlist with latent nearest neighbours.
- A filter that rejects almost everything (or nothing). Report the pass rate and tune only on val.
