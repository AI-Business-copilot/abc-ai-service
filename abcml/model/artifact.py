"""On-disk model artifact with checksums and a feature-schema guard."""

import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from abcml.features import schema
from abcml.model.calibration import Calibration
from abcml.model.predictor import Predictor

ARTIFACT_VERSION = "forecast-model-v2"
DATASET_KIND = "synthetic-v3"
FILES = ("model.txt", "calibration.json")


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(out: Path, booster: lgb.Booster, calibration: Calibration, *, variant: str, offset: bool,
         params: dict, extra: dict | None = None, columns: list | None = None) -> None:
    """Write a new artifact directory; refuses to overwrite. `columns` are schema indices of a feature subset."""
    out.mkdir(parents=True, exist_ok=False)
    booster.save_model(str(out / "model.txt"))
    (out / "calibration.json").write_text(json.dumps(calibration.to_json()), encoding="utf-8")
    metadata = {
        "artifact_version": ARTIFACT_VERSION,
        "dataset_kind": DATASET_KIND,
        "schema_version": schema.SCHEMA_VERSION,
        "schema_hash": schema.schema_hash(),
        "feature_names": list(schema.FEATURE_NAMES),
        "feature_subset": None if columns is None else [schema.FEATURE_NAMES[index] for index in columns],
        "categorical_features": list(schema.CATEGORICAL_FEATURES),
        "horizon": schema.HORIZON,
        "variant": variant,
        "offset": offset,
        "params": params,
        "lightgbm_version": lgb.__version__,
        "numpy_version": np.__version__,
        "checksums": {name: _digest(out / name) for name in FILES},
        "extra": extra or {},
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")


def load(directory: Path) -> Predictor:
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if metadata["artifact_version"] != ARTIFACT_VERSION:
        raise ValueError("unsupported artifact version")
    current = metadata["schema_hash"] == schema.schema_hash() and metadata["feature_names"] == list(schema.FEATURE_NAMES)
    older = metadata.get("schema_version") in schema.READABLE_VERSIONS and set(metadata["feature_names"]) <= set(schema.FEATURE_NAMES) \
        and [name for name in schema.FEATURE_NAMES if name in set(metadata["feature_names"])] == metadata["feature_names"]
    if not current and not older:
        raise ValueError("model feature schema does not match this code version")
    for name in FILES:
        if _digest(directory / name) != metadata["checksums"][name]:
            raise ValueError(f"model checksum mismatch: {name}")
    booster = lgb.Booster(model_file=str(directory / "model.txt"))
    calibration = Calibration.from_json(json.loads((directory / "calibration.json").read_text(encoding="utf-8")))
    subset = metadata.get("feature_subset")
    if subset is None and not current:
        subset = metadata["feature_names"]  # a model of an older schema reads only the columns it had
    columns = None
    if subset is not None:
        unknown = set(subset) - set(schema.FEATURE_NAMES)
        if unknown:
            raise ValueError(f"model uses unknown features: {sorted(unknown)}")
        columns = [index for index, name in enumerate(schema.FEATURE_NAMES) if name in set(subset)]
        if booster.feature_name() != [schema.FEATURE_NAMES[index] for index in columns]:
            raise ValueError("model feature order does not match its metadata")
    return Predictor(booster, offset=metadata["offset"], calibration=calibration, metadata=metadata, columns=columns)
