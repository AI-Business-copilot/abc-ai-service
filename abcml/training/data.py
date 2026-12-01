"""Assemble training, validation and calibration tables from the reserved worlds."""

from datetime import timedelta
from pathlib import Path

import numpy as np

from abcml.features import builder, schema
from abcml.features.builder import FeatureFrame
from abcml.training import worlds

STRIDES = {worlds.TRAIN: 14, worlds.ABLATION: 14, worlds.VALIDATION: 7, worlds.CALIBRATION: 7, worlds.STRESS: 7,
           worlds.TEST: 7, worlds.INTEGRATION: 7}
# Frames are cached on disk; they are plain arrays and cheap to reload.
CACHE_NAME = "frames"


def frame_for(root: Path, seed: int, purpose: str, history_cap: int | None = None) -> FeatureFrame:
    """Feature table of one world restricted to the forecast days of its purpose."""
    stride = STRIDES[purpose]
    worlds.require_role(seed, purpose)
    suffix = "" if history_cap is None else f"-cap{history_cap}"
    path = root / CACHE_NAME / f"{purpose}-seed{seed}-stride{stride}{suffix}"
    if path.exists():
        return builder.load(path)
    ds = worlds.load_world(root, seed, purpose)
    start, end = worlds.PERIODS[purpose]
    frame = builder.build(ds, seed, stride=stride, seed=0, first_origin_date=start,
                          last_origin_date=end - timedelta(days=schema.HORIZON - 1), history_cap=history_cap)
    builder.save(frame, path, compress=False)
    return frame


def assemble(root: Path, purpose: str, seeds: tuple | None = None, history_cap: int | None = None) -> FeatureFrame:
    seeds = worlds.ROLE_SEEDS[purpose] if seeds is None else seeds
    frames = [frame_for(root, seed, purpose, history_cap) for seed in seeds]
    return frames[0] if len(frames) == 1 else builder.concatenate(frames)


def training_arrays(frame: FeatureFrame) -> tuple:
    """(X, y, baseline) of the rows whose label is an uncensored observation."""
    use = frame.valid
    return frame.X[use], frame.y[use], frame.baseline[use]


def subsample(arrays: tuple, fraction: float, seed: int = 0) -> tuple:
    count = len(arrays[1])
    keep = np.random.default_rng(seed).random(count) < fraction
    return tuple(array[keep] for array in arrays)
