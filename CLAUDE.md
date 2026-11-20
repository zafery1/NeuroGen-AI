# CLAUDE.md — NeuroGen AI

Guidance for AI coding assistants (and humans) working in this repository.

## Project
Synthetic brain MRI generation (conditional GAN required; conditional DDPM stretch goal) to test whether synthetic augmentation improves ResNet18 tumor classification (0 = non-tumor, 1 = tumor) when real data is limited. Five-person student team; see README.md for ownership.

## Hard rules — never violate
1. **No pretrained weights, no external AI APIs.** Every network is trained from scratch. torchvision models only with `weights=None`. Do not download model weights or datasets.
2. **No data leakage.** Generative models and the QA autoencoder train only on rows with `source == "real"` and `split == "train"` — call `neurogen.common.manifest.assert_generative_training_set` before training. Synthetic / augmented images are only ever in `train`. Validation and test contain real images only.
3. **Data-scarcity provenance.** Generator/autoencoder training runs call `RunTracker.save_training_data(subset)`; sampling runs call `inherit_training_data(ckpt)`; classifier code calls `neurogen.common.provenance.assert_synthetic_within_patients` before using synthetic images. Never reuse a generator trained on more patients than the classifier's subset.
4. **Patient-level splits** (`neurogen.common.splits.patient_level_split`) whenever patient ids exist.
5. **Selection on train/val only.** Checkpoints and QA thresholds never use test data. **Test set is used once** per trained classifier, after model selection on validation.
6. **Never commit data, checkpoints or results** (`data/`, `outputs/`, `results/`, `*.pt`).

## Conventions
- Python 3.11, PyTorch. Type hints on public functions, docstrings on modules and public functions.
- Config: plain dict from `neurogen.common.config.load_config`; no hard-coded hyperparameters or paths. Scripts use `add_config_args` / `config_from_args` (`--config`, `--set key=value`).
- Device: `neurogen.common.device.get_device(cfg["project"]["device"])` — never hard-code `"cuda"`.
- Seeds: `neurogen.common.seed.set_seed`, DataLoaders get `worker_init_fn=seed_worker, generator=make_generator(seed)`.
- Logging: `logging.getLogger(__name__)` in library code; `get_logger(..., log_file=run_dir/"train.log")` in scripts. No `print` in library code.
- Data: `ManifestDataset` + manifest CSVs only. Tensors are `float32 [B, 1, H, W]` in `[-1, 1]`; images on disk are uint8 grayscale PNG. Use `neurogen.common.image_io` for conversions.
- Runs: `neurogen.common.tracking.RunTracker` for run directories, metrics, samples, checkpoints (standard checkpoint dict). Load with `load_checkpoint`.
- Data subsets for scarcity experiments: `neurogen.common.splits.subsample_train_patients` (nested, seeded by `experiments.subset_seed`).
- Experiment protocol: `neurogen.common.experiment_design` — `experiment_grid` (24 core runs; diffusion conditions only when `diffusion.enabled`), `added_image_counts` + `sample_added_rows` (identical added counts per label across augmentation conditions; never add fewer). Lean core scope: do not add models, conditions or fractions beyond the config without team agreement.
- Must work for `project.image_size` 64 **and** 128 — derive layer counts from the config, never assume 64.
- Keep it simple: no extra frameworks (Lightning, Hydra, wandb...) without team agreement. Add dependencies only to `requirements.txt`.

## Layout
- `neurogen/common/` shared (changes need 2 reviewers), `neurogen/<area>/` per member, `scripts/` thin CLIs, `tests/` pytest, `docs/` guides and contracts.
- The authoritative interface spec is `docs/data_contracts.md`; update it in the same change if an interface changes.

## Commands
```bash
source .venv/bin/activate
pip install -e .
pytest                               # must pass before every PR (CI runs it too); no GPU/data needed
python scripts/make_dummy_data.py    # fake data, smoke-profile paths only
python scripts/run_smoke_test.py     # every pipeline stage on dummy data (--profile smoke)
python scripts/check_manifest.py <csv> [--check-files] [--check-duplicates]
tensorboard --logdir outputs/runs
```

## Tests
- Use `tmp_path`, the `cfg` and `dummy_dataset` fixtures (tests/conftest.py) and helpers in tests/helpers.py.
- Tests must run on CPU in seconds: tiny models, 1–2 steps, 64×64 or smaller. No network access, no real data.
