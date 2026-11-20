# GitHub issues (ready to file)

There is one file per task. The first line is the title and the second line lists the labels. These files were **not** filed automatically, because the repository has no remote yet.

| # | Title | Owner |
|---|---|---|
| 01 | Choose dataset and build raw index | M1 |
| 02 | Preprocessing pipeline and patient-level real manifest | M1 |
| 03 | Traditional augmentation transform | M1 |
| 04 | Conditional generator and discriminator | M2 |
| 05 | cGAN training loop with provenance | M2 |
| 06 | GAN sampling and per-fraction manifests | M2 |
| 07 | DDPM noise schedule and U-Net (stretch) | M3 |
| 08 | DDPM training and sampling (stretch) | M3 |
| 09 | Convolutional autoencoder | M4 |
| 10 | Quality metrics, duplicates, filtering | M4 |
| 11 | ResNet18 classifier and training-set builder | M5 |
| 12 | Experiment grid and analysis | M5 |
| 13 | Grad-CAM and dashboard | M5 |

The `#NN` references inside the issues are these file numbers. GitHub assigns its own issue numbers, so edit the references after filing if they differ.

## Filing them with the GitHub CLI (after `git remote add` and `git push`)

```bash
for l in member-1 member-2 member-3 member-4 member-5 data gan diffusion quality classifier experiments dashboard stretch; do
  gh label create "$l" 2>/dev/null || true
done
for f in docs/issues/[0-9]*.md; do
  title=$(head -1 "$f" | sed 's/^# //')
  labels=$(sed -n '2s/^Labels: //p' "$f")
  tail -n +3 "$f" | gh issue create --title "$title" --label "$labels" --body-file -
done
```

Then assign each issue to its owner, either on GitHub or with `gh issue edit <n> --add-assignee <login>`.
