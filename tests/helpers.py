"""Helpers for building manifest rows in tests."""


def make_row(**overrides) -> dict:
    """A valid real-image manifest row; override any field."""
    row = {
        "image_id": "real_0001",
        "image_path": "images/real_0001.png",
        "label": 0,
        "source": "real",
        "split": "train",
        "patient_id": "p1",
        "generation_run_id": "",
        "quality_status": "not_applicable",
    }
    row.update(overrides)
    return row


def synthetic_row(i: int = 0, **overrides) -> dict:
    """A valid GAN manifest row; override any field."""
    fields = {
        "image_id": f"gan_run1_{i:06d}",
        "image_path": f"synthetic/gan_{i:06d}.png",
        "source": "gan",
        "patient_id": "",
        "generation_run_id": "gan_20261120-120000_seed42",
        "quality_status": "pending",
    }
    fields.update(overrides)
    return make_row(**fields)
