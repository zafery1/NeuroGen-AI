# Data contracts

This is the single, authoritative spec for how components talk to each other. If you change an interface, update this file in the same pull request, and get two reviewers.

## 1. Images on disk

- Single-channel (mode `L`), 8-bit grayscale **PNG**
- Exactly `project.image_size × project.image_size` (64 or 128). `ManifestDataset` raises an error if the size doesn't match.
- Locations (where `{size}` is the image size):
  - real images: `data/processed/{size}/...`
  - synthetic images: `data/synthetic/{size}/<gan|diffusion>/<generation_run_id>/...`

## 2. Tensor convention

| | dtype | shape | range |
|---|---|---|---|
| images (all models) | `float32` | `[B, 1, H, W]` | `[-1, 1]` |
| labels | `long` | `[B]` | `{0, 1}` |

Convert with `neurogen.common.image_io`:

- `uint8_to_tensor`
- `tensor_to_uint8`
- `save_tensor_batch`

Generators should end with `tanh`. If the classifier needs a different normalisation, it applies it inside its own transform.

## 3. Manifest CSV

Implemented and validated in `neurogen/common/manifest.py`.

| column | type | real | traditional_aug | gan / diffusion |
|---|---|---|---|---|
| `image_id` | str, unique across all manifests | `real_<n>` | `aug_<n>` | `<source>_<run>_<n>` |
| `image_path` | str, relative to repo root | required | required | required |
| `label` | int | 0 / 1 | 0 / 1 | 0 / 1 (the conditioning label) |
| `source` | str | `real` | `traditional_aug` | `gan` / `diffusion` |
| `split` | str | `train` / `val` / `test` | `train` only | `train` only |
| `patient_id` | str | required | required (parent's id) | **empty** |
| `generation_run_id` | str | empty | empty | required: the sampling run's `run_id` |
| `quality_status` | str | `not_applicable` | `not_applicable` | `pending` → `passed` / `rejected` |

- Member 4 adds extra columns to scored synthetic manifests: `recon_error`, `max_ssim_to_train`, `nearest_train_image_id`, `is_duplicate`, `reject_reason` (`recon_error`, `duplicate` and/or `low_ssim`, joined with `;`; empty if passed) and `quality_run_id` (the autoencoder run that scored the row, which Member 5 checks with `assert_run_within_patients`). The unscored original is kept next to it as `*_unscored.csv`. Extra columns are kept on read and write.
- Read with `read_manifest()`, which keeps empty strings empty and makes `label` an int. Write with `write_manifest()`, which validates first.
- Validate any file or combination of files with:
  `python scripts/check_manifest.py a.csv b.csv --check-files`

**Rules enforced by `validate_manifest`:**

- All columns are present.
- No duplicate `image_id` or `image_path`.
- `image_path` is relative, with no absolute paths, drive letters or `..`.
- `patient_id` has no leading or trailing whitespace.
- Labels are 0 or 1, and source, split and quality_status values are from the allowed lists.
- The per-source rules in the table above hold.
- **No real patient appears in more than one split.**
- **Synthetic and augmented images are only in `train`.**
- **Augmented images derive only from training patients.**

Further checks:

- **Pixel-identical images in two splits.** Checked by `find_cross_split_duplicates` / `assert_no_cross_split_duplicates`, or `check_manifest.py --check-duplicates`. It reads the image files, so it is not part of `validate_manifest`. This also catches a synthetic image that copies a val/test image.
- `assert_generative_training_set(df)` is the guard Members 2, 3 and 4 must call before training. It accepts only rows that are both `real` and `train`.
- When `traditional_aug.csv` is validated **on its own**, the "derived from training patients" rule can't be checked, because it needs `real.csv`. Always validate it together: `check_manifest.py real.csv traditional_aug.csv`.

### Standard manifest files (`data/manifests/{size}/`)

| file | written by | content |
|---|---|---|
| `real.csv` | M1 | all real images with their split |
| `traditional_aug.csv` | M1 (optional) | only if offline augmentation is used. On-the-fly augmentation is the default and writes no rows. |
| `synthetic_gan_f<fraction>.csv` | M2, updated by M4 | GAN images from the generator trained on that fraction of real patients (e.g. `synthetic_gan_f0.25.csv`). `quality_status` starts as `pending`. |
| `synthetic_diffusion_f<fraction>.csv` | M3, updated by M4 | the same, for diffusion |

Get these paths with `manifest_path(cfg, "gan", fraction=0.25)`. Don't build file names by hand.

M4 writes the QA result back into the same file. Before overwriting, it keeps a copy named `*_unscored.csv`.

## 4. Generator interface (M2 and M3)

```python
def generate(model: nn.Module, labels: torch.Tensor, device: torch.device, seed: int) -> torch.Tensor:
    """One image per label: [len(labels), 1, H, W], float32, in [-1, 1]. Same seed gives same images."""
```

The sampling script uses a `RunTracker(cfg, "<gan|diffusion>", name="sample")` and calls `tracker.inherit_training_data(checkpoint_path)`. Its `run_id` becomes `generation_run_id`.

### Provenance (data-scarcity leakage guard)

| step | who | call |
|---|---|---|
| choose the real subset | M2/M3/M4 | `subsample_train_patients(real, cfg[<section>]["real_fraction"], cfg["experiments"]["subset_seed"])` |
| record it | training run | `tracker.save_training_data(subset)` writes `training_data.csv` |
| carry it to samples | sampling run | `tracker.inherit_training_data(ckpt)` copies `training_data.csv` |
| enforce it | M5, before every classifier | `assert_synthetic_within_patients(synthetic_rows, real_subset["patient_id"], cfg)` |

The check fails if a generator saw any real patient outside the classifier's subset, or if a generation run has no `training_data.csv`.

## 5. Run directories, metrics, samples, checkpoints

All of this is handled by `neurogen.common.tracking.RunTracker`:

```
outputs/runs/<component>/<run_id>/
├── config.yaml       # full resolved config
├── run_info.json     # run_id, component, seed, image_size, versions, start/end, notes{}
├── metrics.csv       # step,split,name,value,wall_time   (long format)
├── training_data.csv # generative/QA training and sampling runs: exact real-train rows used
├── train.log
├── tensorboard/      # same scalars, plus sample image grids
├── samples/          # samples_step_0000010.png
└── checkpoints/      # last.pt, best.pt, epoch_0010.pt
```

- `run_id` is `<component>_<YYYYmmdd-HHMMSS>_seed<seed>[_<name>]`, where component is one of `data | gan | diffusion | quality | classifier`.
- Metric names are snake_case and the split is `train`/`val`/`test`. Examples: `loss_g`, `loss_d`, `d_real_acc`, `loss`, `f1`, `auroc`, `recon_mse`.
- Checkpoint (`torch.save` dict, loaded with `load_checkpoint`, which uses `weights_only=True`):

```python
{"model_state": {...}, "optimizer_state": {...} | None, "epoch": int, "step": int,
 "run_id": str, "config": dict, "extra": dict}
```

  For multi-network models, use a dict of state dicts: `{"generator": ..., "discriminator": ...}`, or `{"model": ..., "ema": ...}`.

## 6. Experiment results (M5)

`results/{size}/experiments.csv` has one row per trained classifier:

| column | example |
|---|---|
| `condition` | core: `real_only`, `real_traditional_aug`, `real_gan`, `real_gan_filtered`; optional: `real_diffusion`, `real_diffusion_filtered` |
| `real_fraction` | 0.25, 1.0 (core) |
| `seed` | 42, 123, 456 |
| `n_real_train` | int (identical across conditions of the same fraction) |
| `n_added_label_0`, `n_added_label_1` | ints (identical across augmentation conditions of the same fraction and seed; 0 for `real_only`) |
| `best_epoch` | int (chosen on validation) |
| `val_f1` | float |
| `test_accuracy`, `test_precision`, `test_recall`, `test_f1`, `test_auroc` | floats |
| `classifier_run_id`, `generation_run_id`, `autoencoder_run_id` | provenance (empty when not applicable) |

The dashboard reads only this file, the manifests, and images saved by the runs.

## 7. Run naming and the smoke profile

- Training runs for a fraction use `RunTracker(cfg, "<gan|diffusion|quality>", name=f"train_f{fraction:g}")` and save `checkpoints/best.pt`. Sampling runs use `name=f"sample_f{fraction:g}"`. `scripts/run_smoke_test.py` relies on this.
- `--profile smoke` changes **paths** to `data/smoke/...` and `outputs/smoke/...`, so dummy data and smoke outputs can never mix with real data. `make_dummy_data.py` refuses to run under any other profile.
