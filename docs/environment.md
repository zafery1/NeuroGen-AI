# Environment and platform-specific installation

## Reference environment (verified 2026-11-20)

| | version |
|---|---|
| Python | 3.11.5 |
| OS | macOS (Apple Silicon, arm64), MPS available |
| torch / torchvision | 2.15.0 / 0.29.2 |
| numpy / pandas / pillow | 2.4.6 / 3.1.1 / 13.0.0 |
| scikit-learn / scikit-image / scipy | 1.9.1 / 0.26.0 / 1.17.1 |
| matplotlib / tensorboard / tqdm | 3.11.2 / 2.21.0 / 4.70.1 |
| streamlit / PyYAML / pytest | 1.67.0 / 6.0.3 / 9.2.0 |

The complete list of installed packages is in [`requirements-lock.txt`](../requirements-lock.txt), generated with `pip freeze`.

- **`requirements.txt`** gives minimum versions. `pip install -e .` uses it. It contains **no platform-specific packages**: no CUDA wheels, nothing Mac-only.
- **`requirements-lock.txt`** gives the exact versions from the reference machine. It is optional; use it if a version difference causes a bug.
- **CI** installs the CPU build of PyTorch on Ubuntu, then `pip install -e .`, then runs `pytest` (see `.github/workflows/tests.yml`).

## Install PyTorch for your platform, then the project

Always create and activate the virtual environment first:

```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Windows (PowerShell): .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### macOS (Apple Silicon, MPS)

The default PyPI wheels include MPS support. No extra step is needed:

```bash
pip install -e .
python -c "import torch; print(torch.backends.mps.is_available())"   # True
```

### Linux or Windows with an NVIDIA GPU (CUDA)

1. Check your driver's supported CUDA version with `nvidia-smi`.
2. Copy the install command for your OS, *pip*, and CUDA version from <https://pytorch.org/get-started/locally/>. It looks like this:

   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cuXXX   # e.g. cu126
   ```

3. Install the project:

   ```bash
   pip install -e .   # keeps the CUDA torch already installed, because it satisfies torch>=2.2
   python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"   # True, <version>
   ```

Linux note: plain `pip install torch` from PyPI already installs a CUDA build plus `nvidia-*` packages, which is several GB. Step 2 lets you pick the CUDA version that matches your driver.

### CPU only (any OS, including CI and laptops without NVIDIA GPUs)

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e .
```

On Windows, the default PyPI torch wheel is already the CPU build.

## Verify

```bash
pytest                                                      # all tests pass on any platform
python -c "from neurogen.common import get_device; print(get_device())"
```

`get_device("auto")` chooses CUDA, then MPS, then CPU, so the same code runs everywhere. To force a device, use `--set project.device=cpu`.

## Platform notes

- **MPS:** a few operations are not implemented on MPS. If you hit `NotImplementedError` for an MPS op, run with `PYTORCH_ENABLE_MPS_FALLBACK=1` (that op then runs on CPU) and tell the team. Results on MPS are not bit-for-bit deterministic.
- **Windows:** DataLoader workers use *spawn*. Keep `project.num_workers: 0` unless the script's entry point is guarded by `if __name__ == "__main__":`, which every script in `scripts/` already is.
- **Deterministic CUDA:** `project.deterministic: true` sets `CUBLAS_WORKSPACE_CONFIG` and cuDNN flags. It is slower, so use it for final reruns, not for development.

## Updating dependencies

1. Add or raise the minimum version in `requirements.txt`. Don't add platform-specific packages.
2. Run `pip install -e . && pytest`.
3. Regenerate the lock file:

   ```bash
   pip freeze --exclude-editable > requirements-lock.txt
   ```

   Do this from a macOS or Linux CPU/MPS environment, and keep the header comment.
4. Open a PR. Dependency changes need two approvals, like changes to shared code.
