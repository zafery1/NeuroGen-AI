# Member 5: Classification, experiments, Grad-CAM and dashboard

## Objective

Answer the research question. Train ResNet18 classifiers from scratch under each augmentation condition and each real-data fraction, evaluate them on the **unseen real test set**, explain predictions with Grad-CAM, and present everything in a Streamlit dashboard.

## Technologies

PyTorch and torchvision (`resnet18(weights=None)`), scikit-learn metrics, Grad-CAM implemented by hand with hooks, matplotlib, Streamlit, TensorBoard through `RunTracker`.

## Dependencies

- **Needs:**
  - `real.csv` (M1) and `build_train_transform` (M1)
  - `synthetic_gan_f<fraction>.csv` (M2), filtered by M4
  - `synthetic_diffusion_f<fraction>.csv` (M3, optional)
- **Start immediately** using dummy data and only the `real_only` condition. Add other conditions as their manifests arrive.

## Files you own

- `neurogen/classifier/model.py`, `train.py`, `evaluate.py`, `gradcam.py`, `experiments.py`
- `scripts/run_experiments.py`, `app/dashboard.py`
- the `classifier:` and `experiments:` sections of `config.yaml`
- `tests/test_classifier.py`

## Interfaces

**Model:** `resnet18(weights=None, num_classes=2)`. Replace `conv1` with a 1-input-channel conv. For 64 px inputs, consider a 3×3 stride-1 `conv1` and removing the max-pool. Document the choice. `classifier.pretrained` must stay `false`; `load_config` enforces this.

**The grid:** `experiment_grid(cfg)` from `neurogen.common.experiment_design`. By default it has 24 runs: fractions {0.25, 1.0} × the 4 core conditions × seeds {42, 123, 456}. The diffusion conditions join automatically only when `diffusion.enabled` is true (36 runs). Don't hard-code the grid.

**Training data for one run** (condition, real_fraction, seed). This follows the protocol in the `experiment_design` module docstring; `tests/test_smoke_pipeline.py` is a working reference.

1. `real_subset = subsample_train_patients(real, real_fraction, cfg["experiments"]["subset_seed"])`. It is nested and identical across conditions and classifier seeds, so comparisons are paired.
2. `counts = added_image_counts(real_subset, cfg["experiments"]["synthetic_to_real_ratio"])`. This is the number of images added per label, and it is **the same for every augmentation condition**.
3. Added images depend on `CONDITION_SOURCES[condition]`:
   - `real_only`: none.
   - `real_traditional_aug`: `added = sample_added_rows(real_subset, counts, seed)`. Use these as a second dataset with `build_train_transform(cfg)` applied: `ConcatDataset([ManifestDataset(real_subset), ManifestDataset(added, transform=aug)])`. The original real images are **not** augmented, just as in every other condition.
   - `real_gan`: `sample_added_rows(pool, counts, seed)`, with `pool = load_condition_pool(cfg, condition, fraction)`. That pool comes from the generator trained for this fraction. If the manifest is missing, or a filtered condition is still unscored, `MissingManifestError` says which file is expected and which command produces it. Let it stop the run.
   - `real_gan_filtered`: `sample_added_rows(passed_rows, counts, seed)`, using the **same generator run** and the same counts.
4. **Before using any synthetic rows**, run the provenance checks:
   - `assert_synthetic_within_patients(synthetic_rows, real_subset["patient_id"], cfg)` checks the generator.
   - For `*_filtered`, also run `assert_run_within_patients(cfg, "quality", <autoencoder run_id>, real_subset["patient_id"])`.

   Never catch and ignore these errors.
5. `InsufficientImagesError` means the filtered pool is too small. Ask M2 to generate more images (`required_samples_per_class`). Never add fewer images.
6. `combine_manifests([real_subset, added])` validates synthetic conditions, with no duplicates and synthetic rows in train only.

**Identical everywhere:** architecture, hyperparameters, epochs and early stopping, the selection metric (`val_f1`), and the val and test sets. Only the added images differ.

**Validation and test sets:** `ManifestDataset(real.csv, splits=["val"])` and `ManifestDataset(real.csv, splits=["test"])`. They are always real images and always the full split.

**Output:** `results/{size}/experiments.csv` (data_contracts.md §6), one row per run, plus a run directory per classifier.

## Suggested development order

1. **Model.** Unit-test that the output shape is `[B, 2]` at 64 and 128, and that no pretrained weights are loaded.
2. **`train.py`.**
   - Cross-entropy (with class weights if the data is imbalanced), AdamW and early stopping on `val_f1`.
   - Save `best.pt` using validation only.
   - After training, load `best.pt` and evaluate on test **once**.
   - Log train and val loss, `f1` and `auroc` to TensorBoard.
3. **`evaluate.py`.** Accuracy, precision, recall, F1, AUROC and the confusion matrix. Unit-test them against hand-computed examples.
4. **Training-set builder** (the protocol above). Unit-test that:
   - fractions are respected
   - patients don't leak
   - val/test never contain synthetic images
   - every augmentation condition gets identical per-label added counts
   - a 100%-fraction generator or autoencoder is rejected for the 25% condition
5. **`experiments.py`.**
   - Loop over `experiment_grid(cfg)` and append each row to `experiments.csv`.
   - Set `project.seed` to the run seed and call `set_seed` per run.
   - Skip runs that already exist, so an interrupted grid can resume.
   - If a manifest for an *enabled* condition is missing, stop with an error. Don't silently skip it.
   - Make `python scripts/run_smoke_test.py` reach OK for this stage.
6. **Analysis.**
   - Mean ± std over the 3 seeds per condition and fraction.
   - Plot F1 and AUROC against `real_fraction` for each condition.
   - Paired difference from `real_only` per seed and fraction.
   - With only 3 seeds, report effect sizes and consistency across seeds, not significance tests.
   - **State in every results table:** the seeds vary classifier initialisation, data order and the draw of added images. They do *not* measure variation from different patient subsets or independent GAN trainings, so the std understates the true uncertainty.
7. **Grad-CAM** (`gradcam.py`). Hook the last conv block (`layer4`) and overlay the map on the input. Unit-test that the map shape is `[H, W]` with values in [0,1]. Produce figures for correct and incorrect test predictions for `real_only` against the best augmented condition.
8. **Dashboard** (`app/dashboard.py`). It reads files only and never trains. Pages:
   - dataset summary (`split_summary`)
   - real vs synthetic sample grids
   - quality-score distributions (from M4's report)
   - results table and plots
   - Grad-CAM gallery

## Deliverables

- `results/64/experiments.csv` with all 24 core runs (36 if diffusion is enabled)
- Results plots and table
- Grad-CAM figures
- A working dashboard
- Tests:
  - model shapes
  - metrics
  - training-set builder leakage checks
  - Grad-CAM shape
  - a one-epoch smoke run on dummy data

## Acceptance criteria

- [ ] No pretrained weights, and `classifier.pretrained=false`.
- [ ] Test metrics are computed once per run, from the checkpoint selected on validation.
- [ ] Val and test contain only real images, and the same images for every condition.
- [ ] Every synthetic set passed `assert_synthetic_within_patients` for its fraction. No exceptions.
- [ ] Every row in `experiments.csv` can be traced to its classifier run and generation run.
- [ ] Results are reported as mean ± std over seeds 42, 123 and 456, with the variance caveat above.
- [ ] Every augmentation condition in a (fraction, seed) pair has identical added-image counts per label.
- [ ] `streamlit run app/dashboard.py` works from the results files.
- [ ] `pytest` passes.

## Pitfalls

- Early stopping or threshold tuning on test. This is the most common way projects like this get invalid results.
- Comparing conditions with different real subsets. Pair them by seed.
- Class imbalance. Report F1 and AUROC, not only accuracy.
- Running the whole grid on CPU. Estimate the time first. The core grid is 4 conditions × 2 fractions × 3 seeds = 24 runs, and the optional diffusion conditions add 12 more.

## Implementation notes (as built)

- **Model** (`classifier/model.py`): ResNet18, `weights=None`, 1-channel `conv1`. At ≤64 px: 3×3 stride-1 `conv1` and no max-pool, so `layer4` is 8×8 instead of 2×2 (keeps small tumors and gives usable Grad-CAM maps). At 128 px: standard 7×7 stride-2 stem.
- **Training** (`classifier/train.py`): cross-entropy with inverse-frequency class weights from each run's own training set, AdamW, early stopping on `val_f1`. Fixed threshold `classifier.decision_threshold` (0.5), never tuned. Test is evaluated once, from `best.pt`. Each run saves `added_images.csv` and `test_predictions.csv` in its run dir.
- **Training-set builder** (`classifier/training_set.py`): the `experiment_design` protocol, step by step. Provenance errors are never caught.
- **Which autoencoder filtered a manifest:** a `quality_run_id` column in the scored manifest if present, otherwise the latest `quality_*_train_f<fraction>` run. Either way `assert_run_within_patients` checks it.
- **Grid** (`classifier/experiments.py`): pre-flight plans *every* run first (all manifests, provenance, pool sizes, matched counts), so a missing input stops the grid before any compute is spent. Resumable.
- **Analysis** (`classifier/analysis.py`): `summary.csv`, `paired_differences*.csv`, `results_table.md`, `figures/metrics_vs_fraction.png` in `results/{size}/`. Effect size d_z and "seeds better" instead of significance tests; the variance caveat is in every table.
- **Slice-position shortcut** (`classifier/shortcut.py`, dataset report §5): every run also reports `test_band_auroc`, the AUROC on mid-stack test slices only (relative position in `classifier.position_band`, default 0.3–0.7). A position-only baseline (depth-3 tree on relative slice position, fitted on the same real training patients per fraction) is written to `position_baseline.csv` and shown in the table and plot. Relative position = `(slice_num - first) / (last - first)` over that patient's slices in `real.csv`.
- **Grad-CAM** (`classifier/gradcam.py`): hooks on `layer4`. Figures in `results/{size}/gradcam/`: `real_only` vs the augmented condition with the best mean **validation** F1 (never chosen on test), seed = first seed.

```bash
python scripts/run_experiments.py --dry-run                                     # check every input, train nothing
python scripts/run_experiments.py --set "experiments.conditions=[real_only]"    # before any synthetic manifests exist
python scripts/run_experiments.py                                               # full grid (resumable)
python scripts/run_experiments.py --analyze-only                                # rebuild tables, plots, Grad-CAM
streamlit run app/dashboard.py                                                  # add  -- --profile smoke  for smoke outputs
```
