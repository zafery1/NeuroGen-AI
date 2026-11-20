# [M4] Quality metrics, duplicate detection and filtering
Labels: member-4,quality

**Owner:** Member 4 · **Guide:** docs/member4_quality.md · **Depends on:** #09, #06

## Tasks
- [ ] Metrics:
  - `recon_error`
  - `max_ssim_to_train`, against the generator's own training set via `load_generator_training_data`
  - `nearest_train_image_id`
  - `is_duplicate`, by exact hash or SSIM above the threshold
- [ ] Latent Fréchet distance (the FID substitute) with a self-distance≈0 test.
- [ ] Calibrate thresholds on **real val only**. Test data is never used.
- [ ] Call `assert_run_within_patients(cfg, "quality", ae_run_id, generator_training_patients)` before scoring.
- [ ] Report the pass rate per class, which M2 needs to size generation.
- [ ] `assess_and_filter`:
  - keep a copy of the original as `*_unscored.csv`
  - set `quality_status` to passed or rejected
  - write `quality_report.json` and figures
- [ ] Sanity tests: real val images mostly pass; noise is rejected; copies of training images are flagged.

## Acceptance criteria
- [ ] Filtered manifests pass `check_manifest.py` together with `real.csv`.
- [ ] The report explains that the latent Fréchet distance is not comparable with published FID.
