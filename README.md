# NeuroGen AI

**Research question:** when real brain MRI data is limited, does adding synthetic images from generative models (a conditional GAN and, as a stretch goal, a conditional diffusion model) improve binary tumor classification on unseen *real* test images?

- Grayscale brain MRI, 64×64 for development and 128×128 through configuration
- Labels: `0 = non-tumor`, `1 = tumor`
- Every network is trained from scratch. We use no pretrained weights and no external AI APIs.
- PyTorch on CUDA, Apple MPS or CPU, selected automatically

> **Status:** the shared foundation (`neurogen/common`) is implemented and tested. All model code is still placeholders.

## Scope (lean core)

**64×64 · real-data fractions 25 % and 100 % · conditions `real_only`, `real_traditional_aug`, `real_gan`, `real_gan_filtered` · classifier seeds 42, 123, 456 → 24 classifier runs, 2 GAN trainings, 2 autoencoder trainings.**

Supported but off by default:
- conditional diffusion, a stretch goal developed independently. When it is enabled, `real_diffusion` and `real_diffusion_filtered` are added (36 runs).
- 128×128 images
- 10 % and 50 % fractions

Within each fraction and seed, every condition uses the same real patients, the same val and test sets, the same classifier and protocol, and the **same number and class mix of added images**. Results are mean ± std over the 3 seeds. Those seeds don't measure variation from different patient subsets or GAN trainings. Details: [docs/architecture.md](docs/architecture.md#experiment-design-lean-core).

---

## Pipeline

```
raw data ──[M1 preprocess + patient-level split]──► real.csv (train / val / test)
                                  │ real TRAIN only
              ┌───────────────────┴───────────────────┐
         [M2 cGAN] (required)               [M3 DDPM] (stretch)
              └──────► synthetic_*.csv (split = train) ◄┘
                                  │
                        [M4 quality filtering] → quality_status = passed / rejected
                                  │
         [M5 ResNet18 experiments on REAL TEST] → results, Grad-CAM, dashboard
```

Components exchange data only through **PNG files plus CSV manifests**. See [docs/data_contracts.md](docs/data_contracts.md) and [docs/architecture.md](docs/architecture.md).

## Team

| Member | Area | Guide |
|---|---|---|
| 1 | Data engineering and preprocessing | [docs/member1_data.md](docs/member1_data.md) |
| 2 | Conditional GAN (**required**) | [docs/member2_gan.md](docs/member2_gan.md) |
| 3 | Conditional diffusion model (**stretch goal**) | [docs/member3_diffusion.md](docs/member3_diffusion.md) |
| 4 | Quality assessment and filtering | [docs/member4_quality.md](docs/member4_quality.md) |
| 5 | Classification, experiments, Grad-CAM, dashboard | [docs/member5_classification.md](docs/member5_classification.md) |

## Setup (every member)

You need Python **3.11**. Check with `python3.11 --version`.

```bash
git clone <repo-url> NeuroGen_AI && cd NeuroGen_AI
python3.11 -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
# Install PyTorch for YOUR platform first:
#   macOS (MPS):     nothing extra, the next line installs it
#   NVIDIA (CUDA):   pip install torch torchvision --index-url https://download.pytorch.org/whl/cuXXX
#   CPU only:        pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e .                    # installs requirements.txt + the neurogen package
pytest                              # all tests should pass; no GPU or dataset needed
python scripts/make_dummy_data.py   # fake data for the smoke profile (data/smoke/, never mixed with real data)
python scripts/run_smoke_test.py    # runs every pipeline stage on it; placeholders show NOT IMPLEMENTED
```

See [docs/environment.md](docs/environment.md) for the CUDA/MPS/CPU details, the verified versions, and the optional exact-version `requirements-lock.txt`.

Task ownership and the order of work are in [TEAM_TASKS.md](TEAM_TASKS.md). Ready-to-file GitHub issues are in [docs/issues/](docs/issues/).

## Common commands

```bash
pytest                                                  # run all tests
python scripts/check_manifest.py data/manifests/64/real.csv --check-duplicates   # schema, leakage, pixel duplicates
python scripts/run_smoke_test.py --clean                # end-to-end pipeline check (CPU, minutes)
python scripts/train_gan.py --profile smoke             # any stage on dummy data with tiny settings
tensorboard --logdir outputs/runs                       # view all training runs
```

Any config value can be overridden with `--set key=value`, for example `--set gan.real_fraction=0.25 --set gan.epochs=5`. `--profile smoke` applies the quick-test settings from `config.yaml`, and any `--set` given alongside it takes priority.

**Until real data exists, develop everything with `--profile smoke`.**

| Stage | Command | Owner |
|---|---|---|
| Preprocess | `python scripts/preprocess.py` | M1 |
| Train GAN (×2) | `python scripts/train_gan.py --set gan.real_fraction=<1.0 or 0.25>` | M2 |
| Sample GAN | `python scripts/sample_gan.py --checkpoint <path> --set gan.real_fraction=<f>` | M2 |
| Train / sample diffusion | `python scripts/train_diffusion.py`, `scripts/sample_diffusion.py` | M3 |
| Train autoencoder (×2) | `python scripts/train_autoencoder.py --set quality.real_fraction=<f>` | M4 |
| Quality filter | `python scripts/assess_quality.py --manifest <csv> --set quality.real_fraction=<f>` | M4 |
| Experiments (24 runs) | `python scripts/run_experiments.py` | M5 |
| Smoke test | `python scripts/run_smoke_test.py` | all |
| Dashboard | `streamlit run app/dashboard.py` | M5 |

## Repository layout

```
config.yaml          all settings (single source of truth)
neurogen/common/     shared utilities, owned by the whole team
neurogen/{data,gan,diffusion,quality,classifier}/   one package per member
scripts/             thin command-line entry points
app/                 Streamlit dashboard
tests/               pytest suite
docs/                architecture, data contracts, member guides
data/ outputs/ results/   generated locally, git-ignored
```

---

## Collaboration and Git workflow

### Branches

- `main` must always install and pass `pytest`. Nobody pushes to it directly.
- Use one feature branch per task, named `<area>/<short-description>`:
  - `data/raw-index`, `data/patient-split`
  - `gan/generator`, `gan/training-loop`
  - `diffusion/unet`, `quality/autoencoder`, `classifier/experiment-grid`
  - `common/<change>` for shared utilities
- Keep branches short-lived (a few days at most). Rebase on `main` often:

```bash
git checkout main && git pull
git checkout -b gan/generator
# ... work, commit ...
git fetch origin && git rebase origin/main
git push -u origin gan/generator      # then open a pull request
```

### Pull requests

1. Run `pytest` locally. It must pass. If you changed a pipeline stage, also run `python scripts/run_smoke_test.py`. CI (GitHub Actions, `.github/workflows/tests.yml`) runs the same tests on CPU for every PR.
2. Open the PR against `main` with a short description and how you tested it. For model code, include a sample image grid or a metrics screenshot.
3. Get **at least one approval** from another member. Changes to `neurogen/common/`, `config.yaml` sections you don't own, or `docs/data_contracts.md` need **two** approvals, because they affect everyone.
4. Use squash merge. Delete the branch after merging.

Ask a repo admin to turn on GitHub branch protection for `main`: require a PR, one approval, the `tests / pytest` check passing, and an up-to-date branch.

### Ownership

- Each member owns their own package, `scripts/`, config section and guide, and can change them freely through a PR.
- Shared contracts (manifest schema, tensor convention, checkpoint format) only change after the team agrees. When one changes, update `docs/data_contracts.md` in the **same** PR.

### Never commit

- Datasets, processed images or manifests (`data/` is git-ignored). Patient data must not end up on GitHub.
- Checkpoints, TensorBoard logs and results (`outputs/`, `results/`, `*.pt`). Share them through the team drive if needed.
- `.env` files, credentials, and large notebooks with outputs.

### Commit messages

Write short imperative messages: `Add conditional generator for 64 and 128 px`, `Fix patient leakage in split`.

## Reproducibility rules (summary)

- Generative models and the QA autoencoder train on **real `train` rows only** (`assert_generative_training_set`). Each training run records the exact data it used (`RunTracker.save_training_data`).
- **Data scarcity:** a classifier given X% of real training patients may only receive synthetic images from a generator trained on a subset of those same patients. `assert_synthetic_within_patients` enforces this and fails if a generator's training data is unknown.
- Synthetic and augmented images appear only in `train`. Validation and test hold **real images only**.
- Choose models and thresholds on **validation**. Use **test** once, for the final numbers.
- All randomness comes from `project.seed`, and experiments repeat over `experiments.seeds`.
- Each run saves its full config, metrics and checkpoints under `outputs/runs/` (see [docs/data_contracts.md](docs/data_contracts.md)).
