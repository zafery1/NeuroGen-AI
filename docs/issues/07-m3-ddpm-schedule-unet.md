# [M3] DDPM noise schedule and conditional U-Net (stretch goal)
Labels: member-3,diffusion,stretch

**Owner:** Member 3 · **Guide:** docs/member3_diffusion.md · **Depends on:** none

## Tasks
- [ ] `ddpm.py`: linear and cosine betas, `alphas_cumprod`, and `q_sample`.
- [ ] `UNet(cfg)(x_t, t, labels) -> eps_hat`, with a timestep embedding plus a label embedding, at 64 and 128 px.
- [ ] Tests: schedule monotonicity and value ranges; U-Net shapes; conditioning changes the output.

## Acceptance criteria
- [ ] Works at both sizes through config alone.
- [ ] `pytest` passes on CPU quickly.
