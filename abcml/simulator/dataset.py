"""Dataset container with checksummed on-disk format (dataset.npz + manifest.json)."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATASET_VERSION = "sim-v3"
SERIES = (
    "units_sold", "units_returned", "received_qty", "stock_end", "stockout", "listed",
    "discount", "promo_kind",
    "oracle_latent_demand", "oracle_lost_demand", "oracle_rate",
    "oracle_weekday", "oracle_season", "oracle_calendar", "oracle_promo", "oracle_life",
)
SKU_FIELDS = ("variant_id", "product_id", "category", "sector", "launch_index")
DAY_FIELDS = ("dates", "store_open")


@dataclass
class SimDataset:
    config: dict
    arrays: dict

    def __getitem__(self, name: str) -> np.ndarray:
        return self.arrays[name]

    @property
    def shape(self) -> tuple:
        return self.arrays["units_sold"].shape

    def validate(self) -> None:
        skus, days = self.shape
        for name in SERIES:
            if self.arrays[name].shape != (skus, days):
                raise ValueError(f"{name} has shape {self.arrays[name].shape}, expected {(skus, days)}")
        for name in SKU_FIELDS:
            if len(self.arrays[name]) != skus:
                raise ValueError(f"{name} must have one value per SKU")
        for name in DAY_FIELDS:
            if len(self.arrays[name]) != days:
                raise ValueError(f"{name} must have one value per day")


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(dataset: SimDataset, out: Path, summary: dict | None = None) -> None:
    """Write a new dataset directory; refuses to overwrite."""
    dataset.validate()
    out.mkdir(parents=True, exist_ok=False)
    path = out / "dataset.npz"
    np.savez_compressed(path, **dataset.arrays)
    manifest = {
        "dataset_version": DATASET_VERSION,
        "config": dataset.config,
        "numpy_version": np.__version__,
        "shape": list(dataset.shape),
        "sha256": _digest(path),
        "summary": summary or {},
        "note": "Simulated data; oracle_* arrays are for diagnostics only and must never be model features.",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def load(directory: Path) -> SimDataset:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    path = directory / "dataset.npz"
    if _digest(path) != manifest["sha256"]:
        raise ValueError("dataset checksum mismatch")
    if manifest["dataset_version"] != DATASET_VERSION:
        raise ValueError(f"unsupported dataset version {manifest['dataset_version']}")
    with np.load(path, allow_pickle=False) as data:
        dataset = SimDataset(manifest["config"], {name: data[name] for name in data.files})
    dataset.validate()
    return dataset
