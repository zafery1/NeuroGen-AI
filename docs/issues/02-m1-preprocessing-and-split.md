# [M1] Preprocessing pipeline and patient-level real manifest (64 and 128 px)
Labels: member-1,data

**Owner:** Member 1 · **Guide:** docs/member1_data.md · **Depends on:** #01

## Tasks
- [ ] `preprocess_image`: grayscale → brain crop → pad to square → resize → intensity normalisation → uint8 PNG.
- [ ] Remove exact duplicates (`image_io.pixel_hash`).
- [ ] Fill patient IDs. Use `fill_missing_patient_ids` only if the dataset has none, and document that.
- [ ] Split with `patient_level_split(df, cfg["data"]["split_ratios"], cfg["project"]["seed"])`.
- [ ] Run a perceptual near-duplicate check across splits and report the counts.
- [ ] Implement `scripts/preprocess.py` and write `real.csv` at 64 px (the core). 128 px is optional; if produced, it must have **identical** split assignments.
- [ ] Add the `split_summary` table to the dataset report.
- [ ] Tests: output shape, dtype and range; determinism; duplicate removal.

## Acceptance criteria
- [ ] `python scripts/check_manifest.py data/manifests/64/real.csv --check-duplicates` passes (and at 128 px if produced).
- [ ] No patient appears in two splits, and both labels appear in every split.
- [ ] Rerunning produces a byte-identical `real.csv`.
