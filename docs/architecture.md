# Architecture

## Design principles

1. **File-based interfaces.** Components share only PNGs, manifest CSVs and checkpoints, never Python objects. Each member can develop and test on their own using the smoke profile (`--profile smoke`, dummy data from `scripts/make_dummy_data.py`).
2. **One shared toolbox.** `neurogen/common` provides config, device, seeds, logging, manifests, splitting, image I/O, the dataset class and run tracking. Nobody re-implements these.
3. **Leakage prevention by construction.** Manifest validation rejects cross-split patients and synthetic images outside `train`. The generative-training guard rejects anything that isn't a real training row.
4. **One config file.** `config.yaml`, with `--set` overrides. Switching between 64 and 128 px changes one key. Paths contain `{image_size}`, so both resolutions can exist side by side.
5. **Simple over clever.** Plain dicts, plain functions, PyTorch training loops. No extra frameworks.

## Components

| # | Package | Input | Output | Required? |
|---|---|---|---|---|
| 1 | `neurogen.data` | raw dataset in `data/raw/` | `data/processed/{size}/*.png`, `real.csv`, dataset report | yes |
| 2 | `neurogen.gan` | `real.csv` (train rows of one fraction) | GAN checkpoints, `synthetic_gan_f<fraction>.csv` + PNGs | **yes** (2 trainings) |
| 3 | `neurogen.diffusion` | `real.csv` (train rows) | DDPM checkpoints, `synthetic_diffusion_f<fraction>.csv` + PNGs | stretch |
| 4 | `neurogen.quality` | `real.csv`, `synthetic_*.csv` | autoencoder per fraction, scored and filtered synthetic manifests, quality report | yes (2 trainings) |
| 5 | `neurogen.classifier` + `app/` | all manifests | `results/{size}/experiments.csv`, Grad-CAM, dashboard | yes |

## Data flow and split usage

| Data | Used by | For |
|---|---|---|
| real train | M2, M3, M4 (autoencoder), M5 | generative training, AE training, classifier training |
| real val | M4 (threshold calibration), M5 (early stopping and model selection) | selection only |
| real test | M5 only, once per trained model | final reported numbers |
| synthetic (train) | M4 (scoring), M5 (augmenting the classifier's training set) | augmentation |

## Experiment design (lean core)

> A fully working GAN, a quality-assessment pipeline and 24 well-controlled experiments make a stronger project than more models with incomplete or unreliable results. Optional extensions start only after the core results exist.

### Scope

| | core (default) | supported, off by default |
|---|---|---|
| resolution | 64×64 | 128×128 (`--set project.image_size=128`) |
| real-data fractions | 25 %, 100 % | 10 %, 50 % (`experiments.enable_optional_fractions: true`) |
| conditions | `real_only`, `real_traditional_aug`, `real_gan`, `real_gan_filtered` | `real_diffusion`, `real_diffusion_filtered`. These switch on automatically when `diffusion.enabled: true`. |
| classifier seeds | 42, 123, 456 | |
| **runs** | **24 classifiers, 2 GANs, 2 autoencoders** | 36 classifiers with diffusion |

The grid is computed in one place: `neurogen.common.experiment_design.experiment_grid(cfg)`. Diffusion is developed independently as a stretch goal. Enabling it only adds conditions; it never changes the core runs.

### Controls: what is identical across comparable runs

For a given fraction and seed, every condition uses:

- the **same real training patients**: `subsample_train_patients(real, fraction, experiments.subset_seed)`. These subsets are nested (25 % ⊂ 100 %) and independent of the classifier seed.
- the **same validation and test sets**: the full real val and test splits, never subsampled and never augmented.
- the **same architecture and protocol**:
  - ResNet18 trained from scratch
  - the same hyperparameters, early stopping on `val_f1`, and selection on validation
  - a single evaluation on test

### Matched added images

The only thing that differs between augmentation conditions is the *kind* of image added. The number and class distribution are the same:

- `added_image_counts(real_subset, synthetic_to_real_ratio)` gives the images to add per label. They follow the real class distribution, so the default ratio of 1.0 doubles each class.
- `sample_added_rows(pool, counts, seed)` draws exactly that many images without replacement:
  - `real_traditional_aug`: the pool is the real subset, and each drawn image is added a second time **with** `build_train_transform` applied. The original real images stay un-augmented, as in every condition.
  - `real_gan`: the pool is all images from the generator trained on this fraction.
  - `real_gan_filtered`: the pool is the QA-`passed` images of **the same generator run**, drawn in the same counts.
- If a pool is too small, `InsufficientImagesError` is raised. Runs never silently add fewer images. M2 sizes generation with `required_samples_per_class`.

### Leakage controls (all enforced in code)

- Generators and the autoencoder train **only on their permitted real fraction**. They record `training_data.csv`, and sampling runs inherit it.
- Before using synthetic images, `assert_synthetic_within_patients` checks the generator. Before a `*_filtered` condition, `assert_run_within_patients(cfg, "quality", ...)` checks the autoencoder. A 100 % model is rejected for the 25 % condition.
- Checkpoints and QA thresholds are selected on **train or validation data only**. Test is used once per classifier, for the reported numbers.
- Synthetic and augmented images exist only in `train`. Manifest validation, patient-level splits and pixel-duplicate checks are unchanged.

### Reporting

For each fraction and condition, report the **mean ± std over the 3 classifier seeds** of test F1, AUROC, accuracy, precision and recall, plus the paired difference from `real_only`.

**What the seeds measure.** They vary classifier initialisation, data order and which added images are drawn. They do **not** measure variation from:

- *which* patients form the 25 % subset (one fixed `subset_seed`)
- independent GAN or autoencoder trainings (one generator per fraction)

The std is therefore a lower bound on the true variability, and the report must say so. With 3 seeds, describe effect sizes and consistency across seeds rather than claiming statistical significance.

### Smoke test

`--profile smoke` (defined in `config.yaml`) switches to:

- CPU
- 1 epoch everywhere
- tiny batches and one seed
- separate `data/smoke/` and `outputs/smoke/` paths

`python scripts/run_smoke_test.py` runs every enabled stage in order on dummy data and reports each one as OK, NOT IMPLEMENTED or FAILED. Its exit code is:

- **0** if every required stage completed
- **1** if a stage failed
- **2** if the pipeline is incomplete because a component is still a placeholder

Disabled optional stages are never scheduled. `tests/test_smoke_pipeline.py` checks the whole protocol (controls, count matching, provenance) in CI without any neural network.

## Known limitations

- **FID is not used.** It requires an ImageNet-pretrained Inception network, which breaks the no-pretrained-weights rule. M4 instead uses a Fréchet distance in the latent space of our own autoencoder trained from scratch. These numbers can't be compared with published FID values.
- **Missing patient IDs.** If the dataset has none, the split is effectively image-level, and slices of the same person can leak across splits.
  - Pixel-identical duplicates across splits are caught automatically (`check_manifest.py --check-duplicates`).
  - Near-duplicates (re-encoded or resized copies, adjacent slices) are not. M1 runs a perceptual near-duplicate check and reports the residual risk.
- **Variance sources not measured.** The three classifier seeds don't capture patient-subset or GAN-training variability (see Reporting). If time allows after the core results, repeat with a second `subset_seed` or a second GAN training.
- **Reproducibility.** MPS and some CUDA kernels are non-deterministic, so results are only reproducible up to that noise. This is why we use several seeds.
