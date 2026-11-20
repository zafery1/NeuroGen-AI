# Team tasks

This is a one-page overview of who owns what, what blocks what, and what "done" means. The details are in each member's guide in `docs/`. Each task has a GitHub issue ready to file in [`docs/issues/`](docs/issues/).

**Core scope (agreed 2026-11-20):** 64 px, real-data fractions {25%, 100%}, and 4 conditions:

- `real_only`
- `real_traditional_aug`
- `real_gan`
- `real_gan_filtered`

Each runs with 3 seeds, which gives **24 classifier runs, 2 GAN trainings and 2 autoencoder trainings**.

**Optional extensions,** only after the core results exist, in this order:

1. diffusion conditions
2. 128 px
3. an extra fraction (e.g. 10%)

## Dependency graph

```
M1 real.csv ──┬──► M2 GAN (per fraction) ──┬──► M4 QA filter ──► M5 experiments ──► M5 dashboard
              ├──► M3 DDPM (stretch) ──────┘                        ▲
              ├──► M4 autoencoder ─────────────────────────────────┘
              └──► M5 classifier (real_only baseline) ─────────────┘
Until real.csv exists, everyone works against: python scripts/make_dummy_data.py
```

## Ownership

| Member | Owns (code) | Config section | Guide |
|---|---|---|---|
| 1 | `neurogen/data/`, `scripts/preprocess.py` | `data` | [member1_data.md](docs/member1_data.md) |
| 2 | `neurogen/gan/`, `scripts/train_gan.py`, `scripts/sample_gan.py` | `gan` | [member2_gan.md](docs/member2_gan.md) |
| 3 | `neurogen/diffusion/`, `scripts/*_diffusion.py` | `diffusion` | [member3_diffusion.md](docs/member3_diffusion.md) |
| 4 | `neurogen/quality/`, `scripts/assess_quality.py` | `quality` | [member4_quality.md](docs/member4_quality.md) |
| 5 | `neurogen/classifier/`, `scripts/run_experiments.py`, `app/` | `classifier`, `experiments` | [member5_classification.md](docs/member5_classification.md) |
| all | `neurogen/common/`, `docs/data_contracts.md`, `requirements.txt`, CI | `project`, `paths`, `manifests` | changes need 2 approvals |

## Member 1: Data engineering

**Depends on:** a team decision on the dataset. **Blocks:** everyone, for real data.

**Implementation order:**

1. Choose the dataset and record its license and patient-ID availability.
2. Write `build_raw_index`.
3. Write `preprocess_image`.
4. Remove exact duplicates.
5. Run `patient_level_split`.
6. Run the near-duplicate check across splits.
7. Write `real.csv` at 64 and 128 px.
8. Write `build_train_transform`.
9. Write `docs/dataset_report.md`.

**Deliverables:**
- `real.csv` at 64 and 128 px, with processed PNGs
- the augmentation transform
- the dataset report
- tests

**Acceptance criteria:**
- `check_manifest.py --check-duplicates` passes at both sizes.
- No patient appears in two splits.
- Rerunning the pipeline produces a byte-identical `real.csv`.
- Both classes appear in every split.
- Any limitation around missing patient IDs is documented.

## Member 2: Conditional GAN (required)

**Depends on:** M1 (use dummy data until then). **Blocks:** M4, and M5's GAN conditions.

**Implementation order:**

1. Generator and discriminator, working at 64 and 128 px.
2. Training loop with `RunTracker`, `save_training_data`, sample grids and checkpoints.
3. A one-step smoke test on dummy data.
4. Train at 64 px with fraction 1.0.
5. Choose checkpoints using no test data.
6. Sampling, with `inherit_training_data` and `manifest_path(cfg, "gan", fraction=...)`.
7. Train at fraction 0.25.
8. Optional: 128 px.

**Deliverables:**
- generator checkpoints for fractions 1.0 and 0.25
- `synthetic_gan_f<fraction>.csv` with the images
- sample grids and loss curves
- tests

**Acceptance criteria:**
- Trains only on real train data, and records `training_data.csv`.
- Samples are reproducible given a seed.
- Manifests pass `check_manifest.py`.
- Grids are visibly conditioned on the label and diverse.
- 64 and 128 px work through config alone.

## Member 3: Conditional diffusion (stretch)

**Depends on:** M1. Share the sampling and manifest helper with M2. **Blocks:** M5's diffusion conditions only.

**Implementation order:**

1. Noise schedule.
2. U-Net.
3. Training step with EMA.
4. Sampler.
5. Train at 64 px with fraction 1.0.
6. Sample and write the manifest.
7. Fraction 0.25.
8. Optional speed-ups.

**Fallback:** if resources are short, stop after step 4, which still demonstrates the method, and help M2 or M4.

**Deliverables:**
- a DDPM checkpoint
- `synthetic_diffusion_f<fraction>.csv`
- grids and the measured sampling time
- tests

**Acceptance criteria:**
- Same provenance and guard rules as M2.
- Deterministic sampling.
- Works at 64 and 128 px.
- Valid manifests.

## Member 4: Quality assessment and filtering

**Depends on:** M1, plus M2/M3 manifests (until then, use dummy rows created with `tests/helpers.synthetic_row`). **Blocks:** M5's `*_filtered` conditions.

**Implementation order:**

1. Autoencoder and its tests.
2. Train it on the same patient fraction as the generator, with `save_training_data`.
3. Metric functions: SSIM to the nearest image in the generator's training set, latent Fréchet distance, and exact-hash duplicates.
4. Calibrate thresholds on real val.
5. `assess_and_filter`, the report and figures.
6. Sanity-check tests.

**Deliverables:**
- autoencoder checkpoints
- scored and filtered manifests
- `quality_report.json`
- figures
- tests

**Acceptance criteria:**
- Test data is never used.
- Thresholds come from val only.
- Memorised copies are detected.
- Filtered manifests are valid.
- The report states that latent Fréchet distance replaces FID.

## Member 5: Classification, experiments, Grad-CAM, dashboard

**Depends on:** M1 (the `real_only` baseline can start on dummy data now), M2, and M4.

**Implementation order:**

1. ResNet18 (`weights=None`, 1 input channel) and its tests.
2. Train and evaluate, with early stopping on val and a single test evaluation.
3. Training-set builder using `subsample_train_patients` and `assert_synthetic_within_patients`.
4. A resumable experiment grid writing `experiments.csv`.
5. Analysis plots.
6. Grad-CAM.
7. Streamlit dashboard.

**Deliverables:**
- `results/{size}/experiments.csv`
- plots
- Grad-CAM figures
- the dashboard
- tests

**Acceptance criteria:**
- No pretrained weights.
- Test is used once per run.
- Val and test sets are identical across conditions.
- Every synthetic set passes the provenance check.
- Results are reported as mean ± std over 3 or more seeds.
- The dashboard runs from files only.

## Milestones (suggested)

| Week | Goal |
|---|---|
| 1 | Dataset chosen. Every member has module skeletons with tests passing on dummy data. M5 has a `real_only` baseline on dummy data. |
| 2 | `real.csv` (M1). GAN trains at 64 px (M2). Autoencoder trains (M4). `real_only` runs on real data (M5). |
| 3 | GAN manifests for fractions 1.0 and 0.25. QA filtering works. First grid results. |
| 4 | Full core grid (24 runs). Grad-CAM. Diffusion only if on track. |
| 5 | Dashboard. Report writing. Optional extensions only if time remains. |

## Team rules

- Work on a feature branch and open a PR. CI must be green and one approval is needed, or two for shared files. Squash merge. Details are in the README.
- Never commit data, checkpoints or results. `tests/test_repo_hygiene.py` fails if you try.
- An interface change means updating `docs/data_contracts.md` in the same PR.
