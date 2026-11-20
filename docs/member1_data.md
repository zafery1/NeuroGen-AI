# Member 1: Data engineering and preprocessing

## Objective

Turn the raw dataset into clean, consistently sized grayscale PNGs and a leakage-free `real.csv` manifest with a patient-level 70/15/15 split. Also provide traditional augmentation for the classifier. Everyone else depends on this output, so it is on the critical path.

## Technologies

Python, NumPy, Pillow, pandas, PyTorch/torchvision transforms. Optionally scikit-image for registration or cropping helpers.

## Dependencies

- **Needs:** the dataset, downloaded manually by the team into `data/raw/` (never committed), and the shared utilities in `neurogen/common`.
- **Blocks:** everyone. Until `real.csv` exists, the others develop with `--profile smoke` and `scripts/make_dummy_data.py`.

## Files you own

- `neurogen/data/preprocess.py`, `neurogen/data/augment.py`
- `scripts/preprocess.py`
- the `data:` section of `config.yaml`
- `tests/test_preprocess.py`, `tests/test_augment.py`

## Interfaces

**Input:** `paths.raw_dir`, plus a small dataset-specific mapping that you write and document. It maps folder or file names to labels and, if available, to patient IDs.

**Outputs:**

| artefact | location | format |
|---|---|---|
| processed images | `data/processed/{size}/<label_name>/<image_id>.png` | uint8 grayscale PNG, exactly `size×size` |
| real manifest | `data/manifests/{size}/real.csv` | standard manifest. `source=real`, `quality_status=not_applicable`, `generation_run_id` empty |
| dataset report | `docs/dataset_report.md` | source and license, class counts, `split_summary` table, patient-ID availability, duplicates removed, limitations |
| augmentation | `build_train_transform(cfg)` | callable on `float32 [1,H,W]` in `[-1,1]`, returning the same shape and range |

## Suggested development order

1. **Choose the dataset with the team.** Record its source, license, whether it has patient IDs, and whether it is 2D slices or 3D volumes (3D volumes need slice extraction).
2. **`build_raw_index`.** Produce a DataFrame of raw path, label, and patient ID (empty if unknown). Log the class counts.
3. **`preprocess_image`.** Load, convert to grayscale, crop to the brain's bounding box (threshold plus largest component, or simple border trimming), pad to square, resize to `image_size` with antialiasing, and apply intensity normalisation (`data.intensity_normalization`). Convert to uint8 and save with `image_io.save_grayscale`.
4. **Exact duplicates.** Hash the pixels of every processed image and keep one copy per hash. Many public MRI datasets contain duplicates.
5. **Patient IDs.** If they exist, use them. If not, call `splits.fill_missing_patient_ids` and document the limitation.
6. **Split.** Use `splits.patient_level_split(df, cfg["data"]["split_ratios"], cfg["project"]["seed"])`.
7. **Near-duplicate check across splits.** Compare val/test images against train images, for example with a small perceptual hash (8×8 mean-hash) or SSIM on downsampled images. Move or remove near-identical pairs, and report how many. This matters most when patient IDs are missing.
8. **Write and validate.** `write_manifest(...)`, then `python scripts/check_manifest.py data/manifests/64/real.csv --check-duplicates`. This also checks that the files exist and that no image is pixel-identical across splits. Step 4 already removes exact duplicates, so this is a second check.
9. **64 px is the core.** 128 px is supported but optional (`--set project.image_size=128`). If you produce it, the split must be identical at both sizes: assign splits by `image_id` before resizing, so both sizes share them.
10. **`build_train_transform`.** Implement flip, small rotation, translation and brightness jitter from `data.traditional_aug`. It must keep values in `[-1, 1]`. Use this for training data only.
11. **Dataset report.**

## Deliverables

- Working `scripts/preprocess.py` for 64 and 128
- `real.csv` for both sizes, and `docs/dataset_report.md`
- `build_train_transform`
- Tests (using dummy images in `tmp_path`, never real data):
  - preprocessing output size, dtype and range
  - deterministic output
  - duplicate removal
  - the transform keeps shape and range
  - the transform is reproducible under a fixed seed

## Acceptance criteria

- [ ] `check_manifest.py --check-duplicates` passes on `real.csv` at 64 px (and at 128 px if produced).
- [ ] No patient appears in two splits, and no exact duplicate image appears in two splits.
- [ ] Re-running with the same seed gives a byte-identical `real.csv`.
- [ ] The split is about 70/15/15 by patient, and both classes appear in every split.
- [ ] The dataset report documents patient-ID availability and its limitations.
- [ ] `pytest` passes.

## Pitfalls

- Splitting by image when patient IDs exist inflates every result in the project.
- Different source datasets often have different intensity ranges or file formats. Look at histograms per class: a classifier can learn "which dataset" instead of "tumor".
- Don't apply augmentation to val or test, and don't save augmented images into val or test.
