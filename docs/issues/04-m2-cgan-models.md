# [M2] Conditional generator and discriminator
Labels: member-2,gan

**Owner:** Member 2 · **Guide:** docs/member2_gan.md · **Depends on:** none (shared utilities are ready)

## Tasks
- [ ] `Generator(cfg)(z, labels) -> [B,1,H,W]` with a tanh output.
- [ ] `Discriminator(cfg)(x, labels) -> [B]` logits.
- [ ] Derive the number of blocks from `project.image_size`, so the same code works at 64 and 128 px.
- [ ] Tests on CPU with tiny batches: output shapes at 64 and 128, output range, and that different labels give different outputs.

## Acceptance criteria
- [ ] No pretrained weights anywhere.
- [ ] Both sizes work through config alone.
- [ ] `pytest` passes.
