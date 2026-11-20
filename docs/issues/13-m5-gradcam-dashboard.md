# [M5] Grad-CAM and Streamlit dashboard
Labels: member-5,classifier,dashboard

**Owner:** Member 5 · **Guide:** docs/member5_classification.md · **Depends on:** #11 (Grad-CAM), #12 (dashboard results)

## Tasks
- [ ] Hand-written Grad-CAM using hooks on `layer4`. Test that the map is `[H,W]` with values in [0,1].
- [ ] Figures: correct and incorrect test predictions, `real_only` against the best augmented condition.
- [ ] `app/dashboard.py`, which reads files only:
  - dataset summary
  - real vs synthetic grids
  - QA score distributions
  - results table and plots
  - Grad-CAM gallery

## Acceptance criteria
- [ ] `streamlit run app/dashboard.py` works without training anything.
- [ ] The dashboard handles missing optional results (for example, no diffusion) gracefully.
