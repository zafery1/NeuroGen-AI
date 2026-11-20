"""Configuration loading.

The configuration is a plain nested ``dict`` loaded from ``config.yaml``.
``load_config`` additionally:

* applies a named profile from the ``profiles`` section (e.g. ``smoke``), then
  ``key.sub=value`` command-line overrides (values parsed as YAML),
* substitutes ``{image_size}`` in every entry of the ``paths`` section,
* validates the handful of settings that would silently break experiments.

Paths stay relative to the repository root; use :func:`resolve_path` to turn
them into absolute paths.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Iterable

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config.yaml"

SUPPORTED_IMAGE_SIZES = (64, 128)
SUPPORTED_DEVICES = ("auto", "cuda", "mps", "cpu")


class ConfigError(ValueError):
    """Raised when the configuration is missing keys or has invalid values."""


def _apply_override(cfg: dict[str, Any], override: str) -> None:
    if "=" not in override:
        raise ConfigError(f"Override must look like 'section.key=value', got: {override!r}")
    dotted_key, raw_value = override.split("=", 1)
    keys = dotted_key.strip().split(".")
    node: Any = cfg
    for key in keys[:-1]:
        if not isinstance(node, dict) or key not in node:
            raise ConfigError(f"Unknown config key in override: {dotted_key!r}")
        node = node[key]
    if not isinstance(node, dict) or keys[-1] not in node:
        # Refuse unknown keys so typos (e.g. gan.learning_rate) fail loudly.
        raise ConfigError(f"Unknown config key in override: {dotted_key!r}")
    node[keys[-1]] = yaml.safe_load(raw_value)


def validate_config(cfg: dict[str, Any]) -> None:
    """Raise :class:`ConfigError` if a critical setting is missing or invalid."""
    for section in ("project", "paths", "manifests", "data"):
        if section not in cfg:
            raise ConfigError(f"Missing config section: {section!r}")

    project = cfg["project"]
    if project.get("image_size") not in SUPPORTED_IMAGE_SIZES:
        raise ConfigError(
            f"project.image_size must be one of {SUPPORTED_IMAGE_SIZES}, got {project.get('image_size')!r}"
        )
    if project.get("device") not in SUPPORTED_DEVICES:
        raise ConfigError(f"project.device must be one of {SUPPORTED_DEVICES}, got {project.get('device')!r}")
    if not isinstance(project.get("seed"), int):
        raise ConfigError("project.seed must be an integer")

    ratios = cfg["data"].get("split_ratios", {})
    if set(ratios) != {"train", "val", "test"}:
        raise ConfigError("data.split_ratios must define exactly train, val and test")
    if any(r < 0 for r in ratios.values()) or abs(sum(ratios.values()) - 1.0) > 1e-6:
        raise ConfigError(f"data.split_ratios must be non-negative and sum to 1, got {ratios}")

    for section in ("gan", "diffusion", "quality"):
        fraction = cfg.get(section, {}).get("real_fraction", 1.0)
        if not isinstance(fraction, (int, float)) or not 0 < fraction <= 1:
            raise ConfigError(f"{section}.real_fraction must be in (0, 1], got {fraction!r}")
    experiments = cfg.get("experiments", {})
    for key in ("real_fractions", "optional_real_fractions"):
        for fraction in experiments.get(key, []):
            if not isinstance(fraction, (int, float)) or not 0 < fraction <= 1:
                raise ConfigError(f"experiments.{key} values must be in (0, 1], got {fraction!r}")
    ratio = experiments.get("synthetic_to_real_ratio", 1.0)
    if not isinstance(ratio, (int, float)) or not 0 < ratio <= 1:
        # > 1 would need augmented copies drawn with replacement, which breaks count matching.
        raise ConfigError(f"experiments.synthetic_to_real_ratio must be in (0, 1], got {ratio!r}")
    if not experiments.get("seeds", [0]) or not all(isinstance(s, int) for s in experiments.get("seeds", [])):
        raise ConfigError("experiments.seeds must be a non-empty list of integers")

    if cfg.get("classifier", {}).get("pretrained", False):
        raise ConfigError("classifier.pretrained must be false: all networks are trained from scratch")


def load_config(
    path: str | Path | None = None,
    overrides: Iterable[str] | None = None,
    profile: str | None = None,
) -> dict[str, Any]:
    """Load, override, resolve and validate the YAML configuration.

    Args:
        path: Path to a YAML file. Defaults to ``config.yaml`` at the repo root.
        overrides: Strings like ``"gan.lr_generator=0.0001"``; applied after the profile.
        profile: Name of an entry in the ``profiles`` section (e.g. ``"smoke"``).

    Returns:
        The configuration as a nested dict. ``cfg["active_profile"]`` records the profile.
    """
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with open(config_path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    if profile is not None:
        profiles = cfg.get("profiles", {})
        if profile not in profiles:
            raise ConfigError(f"Unknown profile {profile!r}; available: {sorted(profiles)}")
        for override in profiles[profile]:
            _apply_override(cfg, override)
    cfg["active_profile"] = profile

    for override in overrides or []:
        _apply_override(cfg, override)

    validate_config(cfg)

    image_size = cfg["project"]["image_size"]
    cfg["paths"] = {k: str(v).format(image_size=image_size) for k, v in cfg["paths"].items()}
    return cfg


def resolve_path(cfg: dict[str, Any], key: str, root: str | Path = REPO_ROOT) -> Path:
    """Return ``cfg["paths"][key]`` as an absolute path (relative paths are anchored at ``root``)."""
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else Path(root) / p


def manifest_path(
    cfg: dict[str, Any], name: str, fraction: float | None = None, root: str | Path = REPO_ROOT
) -> Path:
    """Absolute path of a standard manifest.

    Examples: ``manifest_path(cfg, "real")``, ``manifest_path(cfg, "gan", fraction=0.25)``
    -> ``.../synthetic_gan_f0.25.csv``. Synthetic manifests require ``fraction`` (the
    generator's ``real_fraction``).
    """
    template = cfg["manifests"][name]
    if "{fraction}" in template:
        if fraction is None:
            raise ConfigError(f"manifest {name!r} is per data fraction; pass fraction=...")
        return resolve_path(cfg, "manifest_dir", root) / template.format(fraction=f"{float(fraction):g}")
    return resolve_path(cfg, "manifest_dir", root) / template


def add_config_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add the standard ``--config``, ``--profile`` and ``--set`` arguments to a script's parser."""
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to config.yaml")
    parser.add_argument("--profile", default=None, help="Named profile from config.yaml, e.g. 'smoke'")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a config value, e.g. --set project.image_size=128 (repeatable)",
    )
    return parser


def config_from_args(args: argparse.Namespace) -> dict[str, Any]:
    """Load the config from arguments created by :func:`add_config_args`."""
    return load_config(args.config, args.overrides, profile=args.profile)
