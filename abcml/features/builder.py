"""Build model tables from simulated datasets, one row per (series, origin, horizon step)."""

import hashlib
import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np

from abcml.features import schema
from abcml.features.compute import compute_features
from abcml.features.series import SeriesBatch, category_ids
from abcml.simulator import diagnostics
from abcml.simulator.dataset import SimDataset

DAY_ORIGIN = np.datetime64("1970-01-01")
EVAL_WINDOWS = (7, 14, 28)
EVAL_SHIFTS = tuple(f"oracle_shift_{window}" for window in EVAL_WINDOWS)


class DatasetView:
    """Everything a batch may read from a dataset. Only history and the planned window are exposed.

    `history_cap` limits how many days before an origin are visible, as in a backend that only keeps a short
    window of sales; `days_listed` still reports the true age of the series. The list price is known on listed days;
    with `price_plan` the list price of the forecast days is known too (a change the shop scheduled), otherwise the
    forecast only learns of a change once it has happened.
    """

    def __init__(self, ds: SimDataset, history_cap: int | None = None, price_plan: bool = True):
        if history_cap is not None and not schema.MIN_HISTORY <= history_cap <= schema.HISTORY_DAYS:
            raise ValueError("history_cap must be between MIN_HISTORY and HISTORY_DAYS")
        self.history_cap = history_cap or schema.HISTORY_DAYS
        self.ds = ds
        self.dates = ds["dates"].astype("datetime64[D]")
        self.units = ds["units_sold"].astype(np.float32)
        self.stockout = ds["stockout"].astype(np.int8)
        self.listed = ds["listed"]
        self.discount = ds["discount"]
        self.price = np.where(ds["listed"], ds["regular_price"], np.nan).astype(np.float32)
        self.price_plan = price_plan
        self.store_open = ds["store_open"]
        self.listed_days = np.cumsum(self.listed, axis=1)  # listed days up to and including each day
        ids = [category_ids(name, sector) for name, sector in zip(ds["category"], ds["sector"])]
        # Each product group's daily totals over the whole shop, as the backend sends them: clean days only (listed, open,
        # in stock, no discount), units and product-days.
        _, self.group_of = np.unique(ds["category"], return_inverse=True)
        clean = ds["listed"] & ds["store_open"][None, :] & (self.stockout == 0) & (ds["discount"] == 0)
        groups = int(self.group_of.max()) + 1 if len(self.group_of) else 0
        self.group_units = np.zeros((groups, self.units.shape[1]), dtype=np.float32)
        self.group_products = np.zeros((groups, self.units.shape[1]), dtype=np.float32)
        for group in range(groups):
            members = self.group_of == group
            self.group_units[group] = (self.units[members] * clean[members]).sum(axis=0)
            self.group_products[group] = clean[members].sum(axis=0)
        self.category_id = np.array([pair[0] for pair in ids])
        self.sector_id = np.array([pair[1] for pair in ids])

    def listed_before(self, origin: int) -> np.ndarray:
        return self.listed_days[:, origin - 1] if origin > 0 else np.zeros(len(self.units), dtype=int)

    def _start(self, origin: int) -> int:
        return max(0, origin - self.history_cap)

    def _history(self, array: np.ndarray, sku: np.ndarray, origin: int, fill) -> np.ndarray:
        window = array[sku, self._start(origin):origin]
        pad = schema.HISTORY_DAYS - window.shape[1]
        return np.concatenate([np.full((len(sku), pad), fill, dtype=window.dtype), window], axis=1)

    def batch(self, sku: np.ndarray, origin: int) -> SeriesBatch:
        sku = np.asarray(sku)
        horizon = schema.HORIZON
        if origin + horizon > self.units.shape[1]:
            raise ValueError("forecast window exceeds the dataset")
        open_history = self.store_open[self._start(origin):origin]
        open_history = np.concatenate([np.ones(schema.HISTORY_DAYS - len(open_history), dtype=bool), open_history])
        listed = self._history(self.listed, sku, origin, False)
        # Before a series is listed there is no store calendar in a service payload; treat those days as open.
        store_open = np.where(listed, open_history[None, :], True)
        return SeriesBatch(
            origin=date.fromisoformat(str(self.dates[origin])),
            category_id=self.category_id[sku], sector_id=self.sector_id[sku],
            days_listed=self.listed_before(origin)[sku],
            units=self._history(self.units, sku, origin, 0.0),
            stockout=self._history(self.stockout, sku, origin, 0),
            listed=listed,
            store_open=store_open,
            discount=self._history(self.discount, sku, origin, 0.0),
            future_discount=self.discount[sku, origin:origin + horizon],
            future_open=np.repeat(self.store_open[None, origin:origin + horizon], len(sku), axis=0),
            regular_price=self._history(self.price, sku, origin, np.nan),
            future_regular_price=(self.ds["regular_price"][sku, origin:origin + horizon].astype(np.float32) if self.price_plan
                                  else np.full((len(sku), horizon), np.nan, dtype=np.float32)),
            group_units=self._history(self.group_units, self.group_of[sku], origin, 0.0),
            group_products=self._history(self.group_products, self.group_of[sku], origin, 0.0),
        )


def group_totals(ds: SimDataset, group: str, origin: int, history: int = schema.HISTORY_DAYS) -> list:
    """The daily totals of one product group a backend would send for a forecast at `origin`, read straight from the
    world (every product of the group, not only the forecast ones): units on clean days and how many products they
    counted, for the last `history` days (at most the model's window)."""
    start = max(0, origin - min(history, schema.HISTORY_DAYS))
    members = np.flatnonzero(ds["category"] == group)
    days = slice(start, origin)
    clean = (ds["listed"][members, days] & ds["store_open"][None, days] & ~ds["stockout"][members, days].astype(bool)
             & (ds["discount"][members, days] == 0))
    units = (ds["units_sold"][members, days] * clean).sum(axis=0)
    products = clean.sum(axis=0)
    dates = ds["dates"][days]
    return [{"date": str(day), "units": float(sold), "products": int(count)} for day, sold, count in zip(dates, units, products)]


def group_lookup_of(rows: list) -> dict:
    """{date: (units, products)} of `group_totals` rows, as the service reads them."""
    return {date.fromisoformat(row["date"]): (row["units"], row["products"]) for row in rows}


@dataclass
class FeatureFrame:
    names: tuple
    X: np.ndarray  # [N, F] float32
    y: np.ndarray  # [N] observed units on the target day
    valid: np.ndarray  # [N] target day is listed, open and not out of stock
    baseline: np.ndarray  # [N] positive rate used as log offset
    meta: dict  # world_id, sku_index, product_index, origin_index, origin_day, horizon_step, target_*
    eval_only: dict = field(default_factory=dict)  # oracle arrays, never features
    config: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.y)

    def select(self, mask: np.ndarray) -> "FeatureFrame":
        return FeatureFrame(
            self.names, self.X[mask], self.y[mask], self.valid[mask], self.baseline[mask],
            {key: value[mask] for key, value in self.meta.items()},
            {key: value[mask] for key, value in self.eval_only.items()}, self.config)


def _origins(rng: np.random.Generator, skus: int, first: int, last: int, stride: int, regular: bool = False) -> np.ndarray:
    """Per-series origins; random jitter covers every weekday, `regular` keeps a fixed phase per series instead."""
    slots = (last - first) // stride + 1
    base = first + stride * np.arange(slots)[None, :]
    if regular:
        return base + rng.integers(0, stride, (skus, 1))
    return base + rng.integers(0, stride, (skus, slots))


def build(ds: SimDataset, world_id: int = 0, *, stride: int = 14, seed: int = 0,
          first_origin_date: date | None = None, last_origin_date: date | None = None,
          regular: bool = False, history_cap: int | None = None, price_plan: bool = True) -> FeatureFrame:
    """Rows for origins at least MIN_HISTORY listed days after a series started.

    Origins of each series are `stride` days apart plus a random jitter in [0, stride), or with a fixed phase
    per series when `regular` is set (needed to replay periodic reviews).
    """
    if stride < 1:
        raise ValueError("stride must be positive")
    view = DatasetView(ds, history_cap, price_plan)
    skus, days = ds.shape
    horizon = schema.HORIZON
    last = days - horizon
    rng = np.random.default_rng([seed, world_id])
    origins = _origins(rng, skus, schema.MIN_HISTORY, last, stride, regular)
    lo = 0 if first_origin_date is None else int((np.datetime64(first_origin_date) - view.dates[0]).astype(int))
    hi = last if last_origin_date is None else int((np.datetime64(last_origin_date) - view.dates[0]).astype(int))
    by_origin = {}
    for sku in range(skus):
        for origin in origins[sku]:
            if max(lo, schema.MIN_HISTORY) <= origin <= min(hi, last):
                by_origin.setdefault(int(origin), []).append(sku)

    product_codes = np.unique(ds["product_id"], return_inverse=True)[1]
    chunks = {name: [] for name in ("X", "y", "valid", "baseline", "world_id", "sku_index", "product_index",
                                    "origin_index", "origin_day", "horizon_step", "target_stockout",
                                    "target_open", "target_listed", "oracle_rate", "oracle_latent_demand",
                                    *EVAL_SHIFTS)}
    steps = np.arange(horizon)
    shift_cache = (diagnostics.known_factors(ds), ~ds["stockout"] & ds["listed"])
    for origin in sorted(by_origin):
        sku = np.array(by_origin[origin])
        sku = sku[view.listed_before(origin)[sku] >= schema.MIN_HISTORY]
        if not len(sku):
            continue
        features, baseline = compute_features(view.batch(sku, origin))
        count = len(sku) * horizon
        target = origin + steps
        listed = view.listed[sku][:, target]
        is_open = np.repeat(view.store_open[None, target], len(sku), axis=0)
        stockout = view.stockout[sku][:, target] == 1
        chunks["X"].append(features.reshape(count, -1))
        chunks["y"].append(view.units[sku][:, target].reshape(count))
        chunks["valid"].append((listed & is_open & ~stockout).reshape(count))
        chunks["baseline"].append(np.repeat(baseline, horizon).astype(np.float32))
        chunks["world_id"].append(np.full(count, world_id, dtype=np.int16))
        chunks["sku_index"].append(np.repeat(sku, horizon).astype(np.int32))
        chunks["product_index"].append(np.repeat(product_codes[sku], horizon).astype(np.int32))
        chunks["origin_index"].append(np.full(count, origin, dtype=np.int32))
        chunks["origin_day"].append(np.full(count, (view.dates[origin] - DAY_ORIGIN).astype(int), dtype=np.int32))
        chunks["horizon_step"].append(np.tile(steps + 1, len(sku)).astype(np.int8))
        chunks["target_stockout"].append(stockout.reshape(count))
        chunks["target_open"].append(is_open.reshape(count))
        chunks["target_listed"].append(listed.reshape(count))
        chunks["oracle_rate"].append(ds["oracle_rate"][sku][:, target].reshape(count))
        chunks["oracle_latent_demand"].append(ds["oracle_latent_demand"][sku][:, target].reshape(count))
        for window in EVAL_WINDOWS:
            shift = diagnostics.window_shift(ds, sku, np.full(len(sku), origin), horizon=window, cache=shift_cache)
            chunks[f"oracle_shift_{window}"].append(np.repeat(shift, horizon).astype(np.float32))
    if not chunks["X"]:
        raise ValueError("no origins satisfy the requested range")
    joined = {name: np.concatenate(parts) for name, parts in chunks.items()}
    eval_only = {name: joined.pop(name) for name in ("oracle_rate", "oracle_latent_demand", *EVAL_SHIFTS)}
    config = {"world_id": world_id, "stride": stride, "seed": seed, "dataset_seed": ds.config.get("seed"),
              "history_cap": history_cap, "price_plan": price_plan}
    return FeatureFrame(schema.FEATURE_NAMES, joined.pop("X"), joined.pop("y"), joined.pop("valid"),
                        joined.pop("baseline"), joined, eval_only, config)


def concatenate(frames: list) -> FeatureFrame:
    first = frames[0]
    return FeatureFrame(
        first.names, np.concatenate([frame.X for frame in frames]), np.concatenate([frame.y for frame in frames]),
        np.concatenate([frame.valid for frame in frames]), np.concatenate([frame.baseline for frame in frames]),
        {key: np.concatenate([frame.meta[key] for frame in frames]) for key in first.meta},
        {key: np.concatenate([frame.eval_only[key] for frame in frames]) for key in first.eval_only},
        {"worlds": [frame.config for frame in frames]})


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(frame: FeatureFrame, out: Path, compress: bool = True) -> None:
    """Write a new directory; refuses to overwrite."""
    out.mkdir(parents=True, exist_ok=False)
    arrays = {"X": frame.X, "y": frame.y, "valid": frame.valid, "baseline": frame.baseline}
    arrays |= {f"meta_{key}": value for key, value in frame.meta.items()}
    arrays |= {f"eval_{key}": value for key, value in frame.eval_only.items()}
    (np.savez_compressed if compress else np.savez)(out / "frame.npz", **arrays)
    manifest = {
        "schema_version": schema.SCHEMA_VERSION, "schema_hash": schema.schema_hash(), "names": list(frame.names),
        "rows": len(frame), "sha256": _digest(out / "frame.npz"), "config": frame.config,
        "note": "eval_* arrays come from oracle simulator state and must never be used as features.",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def load(directory: Path) -> FeatureFrame:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["schema_hash"] != schema.schema_hash():
        raise ValueError("feature schema does not match this code version")
    if _digest(directory / "frame.npz") != manifest["sha256"]:
        raise ValueError("frame checksum mismatch")
    with np.load(directory / "frame.npz", allow_pickle=False) as data:
        meta = {name[5:]: data[name] for name in data.files if name.startswith("meta_")}
        eval_only = {name[5:]: data[name] for name in data.files if name.startswith("eval_")}
        return FeatureFrame(tuple(manifest["names"]), data["X"], data["y"], data["valid"], data["baseline"],
                            meta, eval_only, manifest["config"])
