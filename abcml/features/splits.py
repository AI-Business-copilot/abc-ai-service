"""Time-based splits with purging and a held-out product group."""

import hashlib
from dataclasses import dataclass
from datetime import date

import numpy as np

from abcml.features import schema
from abcml.features.builder import DAY_ORIGIN, FeatureFrame

HOLDOUT_SALT = "abcml-holdout-v1"


@dataclass(frozen=True)
class Period:
    name: str
    start: date | None  # first allowed forecast day; None = unbounded
    end: date  # last allowed forecast day


DEFAULT_PERIODS = (
    Period("train", None, date(2024, 12, 31)),
    Period("val", date(2025, 1, 1), date(2025, 12, 31)),
    Period("test", date(2026, 1, 1), date(2026, 12, 31)),
)


def _day(value: date) -> int:
    return int((np.datetime64(value) - DAY_ORIGIN).astype(int))


def holdout_products(frame: FeatureFrame, fraction: float = 0.2, salt: str = HOLDOUT_SALT) -> np.ndarray:
    """Row mask of products hashed into the held-out group; stable across runs and builds."""
    if not 0 <= fraction < 1:
        raise ValueError("fraction must be in [0, 1)")
    pairs = np.unique(np.column_stack([frame.meta["world_id"], frame.meta["product_index"]]), axis=0)
    chosen = set()
    for world, product in pairs:
        digest = hashlib.sha256(f"{salt}:{world}:{product}".encode()).digest()
        if int.from_bytes(digest[:8], "big") / 2 ** 64 < fraction:
            chosen.add((int(world), int(product)))
    keys = frame.meta["world_id"].astype(np.int64) * 1_000_003 + frame.meta["product_index"]
    held = np.array(sorted(world * 1_000_003 + product for world, product in chosen), dtype=np.int64)
    return np.isin(keys, held)


def split(frame: FeatureFrame, periods: tuple = DEFAULT_PERIODS, holdout_fraction: float = 0.2) -> dict:
    """Row masks per period. A row belongs to a period only if its whole forecast window lies inside it.

    Products in the held-out group are excluded from "train" and reported as "<period>_unseen".
    """
    held = holdout_products(frame, holdout_fraction)
    origin = frame.meta["origin_day"].astype(np.int64)
    last_step = origin + schema.HORIZON - 1
    masks = {}
    for period in periods:
        inside = last_step <= _day(period.end)
        if period.start is not None:
            inside &= origin >= _day(period.start)
        if period.name == "train":
            masks["train"] = inside & ~held
        else:
            masks[period.name] = inside & ~held
            masks[f"{period.name}_unseen"] = inside & held
    return masks
