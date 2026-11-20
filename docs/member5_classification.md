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

**Training data for one run** (condition, real_fraction, seed):

1. `real_subset = subsample_train_patients(real, real_fraction, cfg["experiments"]["subset_seed"])`. This is nested and identical across conditions and classifier seeds, so comparisons are paired.
2. Add synthetic rows according to the condition:
   - `*_filtered` means `require_quality_passed=True`
   - the number of synthetic rows is `synthetic_to_real_ratio` × the number of real train images, class-balanced, sampled with the seed
3. **Before using any synthetic rows**, call `assert_synthetic_within_patients(synthetic_rows, real_subset["patient_id"], cfg)`. It raises an error if the generator saw patients outside `real_subset`. Never catch and ignore this error. Pick the generator trained for this fraction or a smaller one.
4. `combine_manifests([...])` validates the result. Then use `ManifestDataset(combined, image_size, splits=["train"], transform=...)`.
5. Run `experiments.conditions` (core) by default. Run `experiments.optional_conditions` only when their manifests exist.
6. `real_traditional_aug` uses `build_train_transform(cfg)`. The other conditions use no augmentation, so each effect is isolated. Document this choice.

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
4. **Training-set builder** (the subsampling and synthetic mixing above). Unit-test that:
   - fractions are respected
   - patients don't leak
   - val/test never contain synthetic images
   - the same seed gives the same subset
   - a 100%-fraction generator is rejected for the 25% condition
5. **`experiments.py`.** Loop over `conditions × real_fractions × seeds`, append each row to `experiments.csv`, and skip runs that already exist so an interrupted grid can resume. Skip conditions whose manifest is missing and log a warning.
6. **Analysis.**
   - Mean ± std per condition and fraction.
   - Plot F1 and AUROC against `real_fraction` for each condition.
   - Paired difference from `real_only` per seed and fraction. A Wilcoxon signed-rank test is optional, given only 3 seeds; report effect sizes rather than over-claiming significance.
7. **Grad-CAM** (`gradcam.py`). Hook the last conv block (`layer4`) and overlay the map on the input. Unit-test that the map shape is `[H, W]` with values in [0,1]. Produce figures for correct and incorrect test predictions for `real_only` against the best augmented condition.
8. **Dashboard** (`app/dashboard.py`). It reads files only and never trains. Pages:
   - dataset summary (`split_summary`)
   - real vs synthetic sample grids
   - quality-score distributions (from M4's report)
   - results table and plots
   - Grad-CAM gallery

## Deliverables

- `experiments.csv` for the full grid at 64 px (128 px if time allows)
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
- [ ] Results are reported as mean ± std over at least 3 seeds.
- [ ] `streamlit run app/dashboard.py` works from the results files.
- [ ] `pytest` passes.

## Pitfalls

- Early stopping or threshold tuning on test. This is the most common way projects like this get invalid results.
- Comparing conditions with different real subsets. Pair them by seed.
- Class imbalance. Report F1 and AUROC, not only accuracy.
- Running the whole grid on CPU. Estimate the time first. The core grid is 4 conditions × 2 fractions × 3 seeds = 24 runs, and the optional diffusion conditions add 12 more.
