# [M1] Choose dataset and build raw index
Labels: member-1,data

**Owner:** Member 1 · **Guide:** docs/member1_data.md · **Depends on:** team decision on the dataset

## Context
Every other component needs real data. First we need to know which dataset we use, what its license allows, and whether it has patient IDs, since that decides how strong our leakage guarantees are.

## Tasks
- [ ] Agree on the dataset with the team. Record its source URL, license, 2D/3D format and patient-ID availability in `docs/dataset_report.md`.
- [ ] Download it manually into `data/raw/`. It must never be committed.
- [ ] Implement `build_raw_index(cfg)`, returning raw path, label (0/1) and patient_id (empty if unknown).
- [ ] Log class counts and the number of images per patient.
- [ ] Write tests using a fake raw folder in `tmp_path`.

## Acceptance criteria
- [ ] `build_raw_index` is deterministic: the same folder always gives the same rows in the same order.
- [ ] The dataset report records the license and patient-ID availability.
- [ ] `pytest` passes and no data is tracked by git.
