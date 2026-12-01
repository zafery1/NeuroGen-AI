# Dataset report (Member 1)

## 1. Source

| | |
|---|---|
| Dataset | LGG MRI Segmentation (Kaggle `mateuszbuda/lgg-mri-segmentation`), Buda et al. 2019 |
| Origin | The Cancer Imaging Archive (TCIA), TCGA lower-grade glioma collection |
| Patients | 110, from 5 institutions (CS 16, DU 45, EZ 1, FG 14, HT 34) |
| Format | 2D axial slices, 256×256 `.tif`, 3 channels: pre-contrast, FLAIR, post-contrast |
| Labels | Binary manual masks of the **FLAIR abnormality** on every slice |
| Patient IDs | **Available**: the folder name (`TCGA_<institution>_<patient>_<date>`) |
| License | Not stated in the dataset README. Data come from TCIA; check the TCIA data usage policy and cite Buda et al. (2019) and TCGA-LGG before publishing anything. |

Download it with `kagglehub` or from the Kaggle page, then copy **only the top-level `kaggle_3m/` folder** to `data/raw/kaggle_3m/`. The download also contains a second, nested copy (`lgg-mri-segmentation/kaggle_3m`). The pipeline reads only the top-level folder.

**Why not the Kaggle 4-class brain tumor dataset.** In our exploratory audit, image size alone gave the label away: most "no tumor" images were 512×512 and the tumor images were not. A model could score about 94% on that shortcut alone. That dataset also has no patient IDs, so a patient-level split is impossible.

## 2. Label

`label = 1` if the slice's mask has any non-zero pixel, else `0`.

The masks mark the FLAIR abnormality, which includes surrounding edema and not only the solid tumor. "Tumor" in this project therefore means "slice shows FLAIR abnormality."

## 3. Preprocessing decisions

Everything is in `neurogen/data/preprocess.py`, and every setting is in `config.yaml` under `data:`.

| Step | Decision | Evidence / reason |
|---|---|---|
| Channel | **FLAIR only** (channel 1), read directly | Tumor-to-background contrast in our audit was about 3.3× in FLAIR vs about 1.8× in the other channels. The masks are traced on FLAIR. For 15 patients (9 without post-contrast, 6 without pre-contrast), the missing channels are copies of FLAIR. `convert("L")` / `load_grayscale` is deliberately **not** used: it would blend all three sequences into one. |
| Brain crop | **None** (deviates from the guide) | Slices are already centred and the same size. A per-slice crop would zoom each slice by a different amount, so small top-of-head brains would be blown up and the same tumor would appear at different sizes. |
| Intensity | **Per-patient percentile scaling** (`patient_percentile`): `value × 255 / p99`, clipped. p99 is the 99th percentile of that patient's FLAIR brain pixels (`> brain_threshold = 25`) across all of their slices. The lower end stays 0. | **Patient brightness differs:** see §3.1. Per-image min–max was rejected because it makes healthy-tissue brightness depend on the label (a bright tumor pushes healthy tissue darker) and amplifies noise on near-empty slices. The percentile uses all brain pixels, tumor included, and no masks, so labels never influence the scaling. This follows the dataset authors' own per-volume percentile normalisation, adapted to 8-bit PNG. `none` (keep the 8-bit values) remains available. |
| Resize | LANCZOS to 64 (core) or 128, done in float, then clipped and rounded to `uint8` | Scaling happens before resizing, so clipping uses the original pixels. |
| Empty slices | **Dropped** (`drop_empty_slices`): slices with no FLAIR pixel above 25 | 168 slices, **all label 0**, contain only faint background noise and no brain. Tumor detection doesn't apply to them, and each one is a free "non-tumor" answer that inflates metrics. |
| Exact duplicates | Hash of the raw FLAIR pixels, keep the first | 30 exact duplicates were found, all of them blank slices. They are already removed by the empty-slice step, so 0 remain to remove. |
| Split | `patient_level_split`, 70/15/15, seed 42, stratified | Stratification by patient label has no effect here: every patient has tumor slices, so all patients are in one stratum. Every split still contains both classes, because every patient has both tumor and non-tumor slices. |
| Near-duplicates | Pixel correlation of every val/test slice against every train slice. Remove if `≥ near_duplicate_corr = 0.98`. | See §3.2. **0 removed.** |

### 3.1 Brightness by institution (median and p99 of FLAIR brain pixels per patient, tumor excluded; mean ± std over patients)

| Site | Patients | Median | p99 |
|---|---|---|---|
| CS | 16 | 63 ± 10 | 172 ± 18 |
| DU | 45 | 55 ± 10 | 148 ± 29 |
| FG | 14 | 57 ± 12 | 156 ± 23 |
| HT | 34 | 56 ± 10 | 152 ± 32 |
| EZ | 1 | 42 | 155 |

The differences between sites are moderate (CS is brighter). The differences between patients **within** a site are as large or larger: the p99 std is 20–30. The 8-bit dataset is therefore not on a common scale across patients, and per-patient scaling addresses both kinds of difference.

### 3.2 Near-duplicate check: why not a perceptual hash

The guide suggests an 8×8 mean-hash. On LGG it would have flagged **469 of 1,127** val/test slices as identical to a train slice (Hamming distance 0). Those pairs come from different patients and slice levels, with pixel correlation of only 0.2–0.8. At 8×8, every brain slice looks like "a bright oval in a dark frame." Removing those matches would have deleted most of val/test.

Pixel correlation over the full 64×64 image:
- the best match of each val/test slice to train has median 0.78, 99th percentile 0.94, and maximum **0.969**
- 0 pairs are at or above 0.98

The closest pairs are top-of-head slices from different patients. Visually they are similar anatomy, not copies. The threshold of 0.98 sits above that.

**Limitation:** correlation is least sensitive on top-of-head slices, where the brain is small and smooth and the image is mostly background.

## 4. Result (64 px)

3,929 raw slices → 168 empty slices dropped → **3,761 slices** from 110 patients. 1,373 are tumor (36.5%) and 2,388 non-tumor.

| split | label 0 | label 1 | total | patients | tumor share |
|---|---|---|---|---|---|
| train | 1697 | 937 | 2634 | 78 | 35.6% |
| val | 348 | 232 | 580 | 16 | 40.0% |
| test | 343 | 204 | 547 | 16 | 37.3% |

There are 18–81 slices per patient (median 32). `real.csv` passes `check_manifest.py --check-duplicates`. Reruns produce a byte-identical `real.csv`, and the 64 and 128 px runs produce identical ids and splits (both are covered by tests).

`real.csv` has one extra column, **`slice_num`**: the slice's position in the patient's stack. It is needed for the shortcut checks in §5.

## 5. Shortcut: slice position (important for Member 5)

Tumors sit in the middle of each patient's stack. Non-tumor slices span slices 1–81, and tumor slices span 5–58. Many non-tumor slices are skull-base slices (cerebellum, eye sockets), whose anatomy never appears in tumor slices.

From the exploratory notebook (a different split, so these numbers are evidence, not final results):
- About 75% of mid-stack slices (relative position 0.5–0.6) have tumor, versus about 0% at the ends.
- **A depth-3 decision tree that sees only relative slice position reaches 0.79 val accuracy and 0.84 AUC.** That matched the first ResNet18.
- Measured only on mid-stack slices (relative position 0.3–0.7, "band AUC"), where position can't separate the classes, the first ResNet scored only 0.63. With augmentation and longer training it reached about 0.79. Even inside the band, position alone still reaches about 0.60, so the shortcut is reduced there but not fully removed.

**Recommendation:** report band AUC next to the standard metrics for all 24 runs, and include the position-only baseline. Otherwise a gain from synthetic data could come from position cues rather than tumor detection.

## 6. Limitations

- **One tumor type:** lower-grade glioma only. Non-tumor slices come from patients who have a tumor elsewhere in the brain, not from healthy subjects.
- **The label is the FLAIR abnormality,** which includes edema, rather than the tumor core.
- **The slice-position shortcut** (§5) remains in the data. The metrics have to account for it.
- **FLAIR only, no skull stripping.** The skull ring is visible in every slice.
- **Small evaluation sets:** 16 patients each in val and test. Differences of a few AUC points between conditions may be within noise.
- **The near-duplicate check is weakest on top-of-head slices** (§3.2).
- **The intensity scaling uses p99,** so the brightest 1% of each patient's brain pixels saturate at 255. Some of those are tumor pixels.
