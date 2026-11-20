# [M2] GAN sampling and per-fraction synthetic manifests
Labels: member-2,gan

**Owner:** Member 2 · **Guide:** docs/member2_gan.md · **Depends on:** #05

## Tasks
- [ ] `generate(model, labels, device, seed) -> [B,1,H,W]` in `[-1,1]`, deterministic for a given seed.
- [ ] `scripts/sample_gan.py --checkpoint ...`:
  - create a `RunTracker(cfg, "gan", name="sample")`
  - call `inherit_training_data(ckpt)`
  - write `samples_per_class` images per label with `save_tensor_batch`
  - write the manifest with `write_manifest` to `manifest_path(cfg, "gan", fraction=...)`
- [ ] Manifest rows: `source=gan`, `split=train`, empty `patient_id`, `generation_run_id=<sampling run_id>`, `quality_status=pending`.
- [ ] Set `gan.samples_per_class` ≥ `required_samples_per_class(100% subset, ratio, pass_rate from M4)`, so the filtered pool can match the unfiltered condition in count.
- [ ] Tests: deterministic sampling; the manifest is valid; provenance is inherited.

## Acceptance criteria
- [ ] `check_manifest.py data/manifests/64/real.csv data/manifests/64/synthetic_gan_f1.csv --check-duplicates` passes.
- [ ] `assert_synthetic_within_patients` passes for the matching fraction and fails for a smaller one.
- [ ] `run_smoke_test.py` shows OK for "sample gan" at both fractions.
