# Architecture

## Design principles

1. **File-based interfaces.** Components share only PNGs, manifest CSVs and checkpoints, never Python objects. Each member can develop and test on their own using the dummy dataset (`scripts/make_dummy_data.py`).
2. **One shared toolbox.** `neurogen/common` provides config, device, seeds, logging, manifests, splitting, image I/O, the dataset class and run tracking. Nobody re-implements these.
3. **Leakage prevention by construction.** Manifest validation rejects cross-split patients and synthetic images outside `train`. The generative-training guard rejects anything that isn't a real training row.
4. **One config file.** `config.yaml`, with `--set` overrides. Switching between 64 and 128 px changes one key. Paths contain `{image_size}`, so both resolutions can exist side by side.
5. **Simple over clever.** Plain dicts, plain functions, PyTorch training loops. No extra frameworks.

## Components

| # | Package | Input | Output | Required? |
|---|---|---|---|---|
| 1 | `neurogen.data` | raw dataset in `data/raw/` | `data/processed/{size}/*.png`, `real.csv`, dataset report | yes |
| 2 | `neurogen.gan` | `real.csv` (train rows) | GAN checkpoints, `synthetic_gan_f<fraction>.csv` + PNGs | **yes** |
| 3 | `neurogen.diffusion` | `real.csv` (train rows) | DDPM checkpoints, `synthetic_diffusion_f<fraction>.csv` + PNGs | stretch |
| 4 | `neurogen.quality` | `real.csv`, `synthetic_*.csv` | scored and filtered synthetic manifests, quality report | yes |
| 5 | `neurogen.classifier` + `app/` | all manifests | `results/{size}/experiments.csv`, Grad-CAM, dashboard | yes |

## Data flow and split usage

| Data | Used by | For |
|---|---|---|
| real train | M2, M3, M4 (autoencoder), M5 | generative training, AE training, classifier training |
| real val | M4 (threshold calibration), M5 (early stopping and model selection) | selection only |
| real test | M5 only, once per trained model | final reported numbers |
| synthetic (train) | M4 (scoring), M5 (augmenting the classifier's training set) | augmentation |

## Experiment design

- **Scope.** The core study is 2 data fractions × 4 conditions × 3 seeds = **24 classifier runs** at 64 px, plus 2 GAN and 2 autoencoder trainings. Diffusion, 128 px and extra fractions are optional extensions. They run only after the core results exist.
- **Limited-data simulation.** For each `real_fraction` in {0.25, 1.0}, `subsample_train_patients(real, fraction, experiments.subset_seed)` picks a label-stratified subset of real **training patients**. The 25% level is the "scarce" setting and 100% is the reference.
  - The subsets are **nested**: 25% ⊂ 100%. This also holds for any fraction added later, such as 10% or 50%.
  - They are fixed by `subset_seed`, so they are the same for every classifier seed.
  - Val and test never change.
- **Generators are trained per fraction.** This is enforced, not just recommended.
  - The GAN (and diffusion model, and the QA autoencoder) is trained with `--set gan.real_fraction=<f>`, on exactly that subset.
  - The run saves the data it used (`training_data.csv`), and sampling runs inherit it.
  - Before training a classifier, `assert_synthetic_within_patients` checks that every synthetic image comes from a generator whose training patients ⊆ that classifier's real patients. Missing provenance is an error.
  - Because subsets are nested, a generator trained on 25% may also be used at 100%, but **never the reverse**.
  - Cost: 2 GAN trainings, one per fraction. Never reuse the 100% generator for the 25% condition.
- **Conditions (core).** Classifiers are trained on:
  - real only
  - real + traditional augmentation
  - real + GAN (all images)
  - real + GAN (only QA-passed images)

  Optional, if diffusion is completed: real + diffusion, and real + diffusion filtered (`experiments.optional_conditions`).

  Synthetic images are added at `synthetic_to_real_ratio` × the number of real training images, with balanced classes.
- **Repeats.** Each condition runs for each seed in `experiments.seeds` (classifier initialisation, synthetic sampling and data order). Report mean ± std, and use a paired comparison against `real_only` for each fraction and seed.

## Known limitations

- **FID is not used.** It requires an ImageNet-pretrained Inception network, which breaks the no-pretrained-weights rule. M4 instead uses a Fréchet distance in the latent space of our own autoencoder trained from scratch. These numbers can't be compared with published FID values.
- **Missing patient IDs.** If the dataset has none, the split is effectively image-level, and slices of the same person can leak across splits.
  - Pixel-identical duplicates across splits are caught automatically (`check_manifest.py --check-duplicates`).
  - Near-duplicates (re-encoded or resized copies, adjacent slices) are not. M1 runs a perceptual near-duplicate check and reports the residual risk.
- **Patient variability between subsets.** The variation that comes from *which* patients land in a subset is not measured, because `subset_seed` is fixed. If time allows, repeat the grid with a second `subset_seed`.
- **Reproducibility.** MPS and some CUDA kernels are non-deterministic, so results are only reproducible up to that noise. This is why we use several seeds.
