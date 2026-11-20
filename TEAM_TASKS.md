# Team tasks

This is a one-page overview of who owns what, what blocks what, and what "done" means. The details are in each member's guide in `docs/`. Each task has a GitHub issue ready to file in [`docs/issues/`](docs/issues/).

> **Guiding principle:** project quality is not project complexity. A fully working GAN, a quality-assessment pipeline and 24 well-controlled experiments beat more models with incomplete or unreliable results. Finish the core before starting any extension.

## Scope

**Core (default config, required):**

| | |
|---|---|
| resolution | 64×64 |
| real-data fractions | 25 %, 100 % of real training patients |
| conditions | `real_only`, `real_traditional_aug`, `real_gan`, `real_gan_filtered` |
| classifier seeds | 42, 123, 456 |
| workload | **24 classifier runs, 2 GAN trainings (25 %, 100 %), 2 autoencoder trainings (25 %, 100 %)** |

**Supported but off by default.** Start these only after the core results exist:

- **Diffusion** (Member 3, developed independently). Once it is trained, `diffusion.enabled: true` adds `real_diffusion` and `real_diffusion_filtered`, giving 36 classifier runs.
- **128×128**: `--set project.image_size=128`.
- **10 % and 50 % fractions**: `experiments.enable_optional_fractions: true`. Each extra fraction needs its own GAN and autoencoder.

**Fixed protocol rules (enforced in code; see [architecture.md](docs/architecture.md#experiment-design-lean-core)):**

1. For each fraction and seed, all conditions use the same real patient subset, the same val and test sets, the same architecture and the same evaluation protocol.
2. Every augmentation condition adds the **same number and class distribution** of images. This includes filtered vs unfiltered GAN.
3. Each GAN and autoencoder is trained only on its permitted real fraction. The provenance checks reject anything else.
4. Checkpoints and QA thresholds are chosen on train or validation data only. Test is used once per classifier.
5. Results are reported as mean ± std over the 3 classifier seeds, with the caveat that the seeds don't capture patient-subset or GAN-training variability.

## Dependency graph

```
M1 real.csv ──┬──► M2 GAN f=1.0, f=0.25 ──► M4 autoencoder f=1.0, f=0.25 + QA filter ──► M5 24-run grid ──► dashboard
              ├──► M3 DDPM (stretch, independent; joins the grid only when finished)
              └──► M5 classifier + real_only / real_traditional_aug runs (no generator needed)
Until real.csv exists: develop with --profile smoke and `python scripts/make_dummy_data.py`.
Check integration at any time with: python scripts/run_smoke_test.py
```

## Ownership

| Member | Owns (code) | Config section | Guide |
|---|---|---|---|
| 1 | `neurogen/data/`, `scripts/preprocess.py` | `data` | [member1_data.md](docs/member1_data.md) |
| 2 | `neurogen/gan/`, `scripts/train_gan.py`, `scripts/sample_gan.py` | `gan` | [member2_gan.md](docs/member2_gan.md) |
| 3 | `neurogen/diffusion/`, `scripts/*_diffusion.py` | `diffusion` | [member3_diffusion.md](docs/member3_diffusion.md) |
| 4 | `neurogen/quality/`, `scripts/train_autoencoder.py`, `scripts/assess_quality.py` | `quality` | [member4_quality.md](docs/member4_quality.md) |
| 5 | `neurogen/classifier/`, `scripts/run_experiments.py`, `app/` | `classifier`, `experiments` | [member5_classification.md](docs/member5_classification.md) |
| all | `neurogen/common/`, `docs/data_contracts.md`, `requirements.txt`, CI, `profiles` | `project`, `paths`, `manifests` | changes need 2 approvals |

## Member 1: Data engineering

**Depends on:** a team decision on the dataset. **Blocks:** everyone, for real data.

**Implementation order:**

1. Choose the dataset and record its license and patient-ID availability.
2. Write `build_raw_index`.
3. Write `preprocess_image`.
4. Remove exact duplicates.
5. Run `patient_level_split`.
6. Run the near-duplicate check across splits.
7. Write `real.csv` at 64 px. 128 px is optional, but must use the same split assignments.
8. Write `build_train_transform`.
9. Write the dataset report.

**Deliverables:**
- `real.csv` at 64 px, with processed PNGs
- the augmentation transform
- `docs/dataset_report.md`
- tests

**Acceptance criteria:**
- `check_manifest.py --check-duplicates` passes.
- No patient appears in two splits.
- Rerunning produces a byte-identical `real.csv`.
- Both classes appear in every split.
- Any limitation around missing patient IDs is documented.

## Member 2: Conditional GAN (required)

**Depends on:** M1 (use the smoke profile until then). **Blocks:** M4, and M5's GAN conditions.

**Implementation order:**

1. Generator and discriminator, working at 64 px. 128 px must also work through config.
2. Training loop:
   - train on `subsample_train_patients(real, gan.real_fraction, subset_seed)`
   - call `save_training_data`
   - run name `train_f<fraction>`
3. Make the smoke test pass for the train stage: `run_smoke_test.py`.
4. Train with fraction 1.0, and choose `best.pt` on train/val criteria only.
5. Sampling: call `inherit_training_data`. Set `samples_per_class` to at least `required_samples_per_class(...)`.
6. Train with fraction 0.25.

**Deliverables:**
- 2 GAN checkpoints
- `synthetic_gan_f1.csv` and `synthetic_gan_f0.25.csv`
- sample grids and loss curves
- tests

**Acceptance criteria:**
- Provenance is recorded and passes for the matching fraction.
- Samples are reproducible given a seed.
- Manifests pass `check_manifest.py`.
- Grids are visibly conditioned on the label and diverse.
- The pool is large enough for the filtered condition.

## Member 3: Conditional diffusion (stretch, independent)

**Depends on:** M1. Share the sampling and manifest helper with M2. **Blocks:** nothing in the core. It only adds the optional diffusion conditions.

**Implementation order:**

1. Noise schedule.
2. U-Net.
3. Training step with EMA.
4. Sampler.
5. Train with fraction 1.0 at 64 px.
6. Sample and write the manifest.
7. Fraction 0.25.

When both fractions are done and valid, propose `diffusion.enabled: true` in a PR. That expands the grid to 36 runs.

**Deliverables:**
- DDPM checkpoints
- `synthetic_diffusion_f<fraction>.csv`
- grids and the measured sampling time
- tests

**Acceptance criteria:**
- Same provenance, validity and determinism rules as M2.
- Never blocks or changes the core runs.

## Member 4: Quality assessment and filtering

**Depends on:** M1, and the M2 manifests (until then, use the smoke profile and `tests/helpers.synthetic_row`). **Blocks:** M5's `real_gan_filtered`.

**Implementation order:**

1. Autoencoder and its tests.
2. `train_autoencoder`, trained on `quality.real_fraction` (once for 1.0, once for 0.25), with `save_training_data`.
3. Metric functions.
4. Calibrate thresholds on **real val only**.
5. `assess_and_filter`, which calls `assert_run_within_patients` for its autoencoder.
6. Report the pass rate per class, so M2 can size generation.

**Deliverables:**
- 2 autoencoder checkpoints
- scored and filtered manifests for both fractions
- `quality_report.json`
- figures
- tests

**Acceptance criteria:**
- Test data is never used.
- The autoencoder matches the fraction of the generator it scores.
- Memorised copies are detected.
- Filtered manifests are valid.
- The report states that latent Fréchet distance replaces FID.

## Member 5: Classification, experiments, Grad-CAM, dashboard

**Depends on:** M1. `real_only` and `real_traditional_aug` need no generator. M2 and M4 are needed for the GAN conditions.

**Implementation order:**

1. ResNet18 (`weights=None`, 1 input channel) and its tests.
2. Train and evaluate: early stopping on `val_f1`, then one test evaluation.
3. Training-set builder, following the protocol in `experiment_design`:
   - `subsample_train_patients`
   - `added_image_counts`
   - `sample_added_rows`
   - the provenance checks
4. `run_experiments` over `experiment_grid(cfg)`. It must be resumable.
5. Analysis: mean ± std and paired differences from `real_only`, with the seed caveat.
6. Grad-CAM.
7. Streamlit dashboard.

**Deliverables:**
- `results/64/experiments.csv` with 24 rows
- plots
- Grad-CAM figures
- the dashboard
- tests

**Acceptance criteria:**
- Identical controls across conditions.
- Matched added counts.
- Provenance checks pass.
- Test is used once per run.
- Results reported as mean ± std over seeds 42, 123 and 456, with the variance caveat.
- The dashboard runs from files only.

## Milestones (suggested)

| Week | Goal |
|---|---|
| 1 | Dataset chosen. Module skeletons and tests on the smoke profile. M5 runs `real_only` end to end on dummy data. |
| 2 | `real.csv` (M1). GAN f=1.0 trains (M2). Autoencoder trains (M4). `real_only` and `real_traditional_aug` on real data (M5). |
| 3 | GAN f=1.0 and f=0.25 sampled. QA filtering works. `run_smoke_test.py` is all OK. |
| 4 | **All 24 core runs complete.** Analysis and Grad-CAM. |
| 5 | Dashboard and report. Optional extensions (diffusion conditions, 128 px, extra fractions) only if the core is finished. |

## Team rules

- Work on a feature branch and open a PR. CI must be green and one approval is needed, or two for shared files. Squash merge.
- Before opening a PR that touches a pipeline stage, run `python scripts/run_smoke_test.py`. A stage you have implemented must show OK.
- Never commit data, checkpoints or results. `tests/test_repo_hygiene.py` fails if you try.
- An interface change means updating `docs/data_contracts.md` in the same PR.
