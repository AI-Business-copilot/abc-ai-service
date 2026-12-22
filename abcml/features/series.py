"""Series input shared by the training builder and the service."""

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

from abcml.features import schema

UNKNOWN_STOCKOUT = -1


@dataclass
class SeriesBatch:
    """History before `origin` (oldest first, last column is origin-1) and the plan for the next days.

    stockout: 1 = out of stock at end of day, 0 = in stock, -1 = unknown.
    """

    origin: date
    category_id: np.ndarray  # [S]
    sector_id: np.ndarray  # [S]
    days_listed: np.ndarray  # [S] listed days before origin (may exceed HISTORY_DAYS)
    units: np.ndarray  # [S, HISTORY_DAYS]
    stockout: np.ndarray  # [S, HISTORY_DAYS] int8
    listed: np.ndarray  # [S, HISTORY_DAYS] bool
    store_open: np.ndarray  # [S, HISTORY_DAYS] bool
    discount: np.ndarray  # [S, HISTORY_DAYS] fraction 0..1
    future_discount: np.ndarray  # [S, HORIZON]
    future_open: np.ndarray  # [S, HORIZON] bool
    # List price before any discount; NaN = not known that day. Left out, nothing is known and the price features stay
    # neutral, as for a shop that never changed a price.
    regular_price: np.ndarray | None = None  # [S, HISTORY_DAYS]
    future_regular_price: np.ndarray | None = None  # [S, HORIZON] planned list price; NaN = the last known one
    # The SKU's group over the same window, whatever the SKU's own age: units sold on clean days (listed, open, in stock, no
    # discount) by all its products, and how many such product-days. Zeros = nothing known.
    group_units: np.ndarray | None = None  # [S, HISTORY_DAYS]
    group_products: np.ndarray | None = None  # [S, HISTORY_DAYS]

    def __post_init__(self):
        skus = len(self.category_id)
        if self.group_units is None:
            self.group_units = np.zeros((skus, schema.HISTORY_DAYS), dtype=np.float32)
        if self.group_products is None:
            self.group_products = np.zeros((skus, schema.HISTORY_DAYS), dtype=np.float32)
        if self.regular_price is None:
            self.regular_price = np.full((skus, schema.HISTORY_DAYS), np.nan, dtype=np.float32)
        if self.future_regular_price is None:
            self.future_regular_price = np.full((skus, schema.HORIZON), np.nan, dtype=np.float32)
        expected = {
            "sector_id": (skus,), "days_listed": (skus,),
            "units": (skus, schema.HISTORY_DAYS), "stockout": (skus, schema.HISTORY_DAYS),
            "listed": (skus, schema.HISTORY_DAYS), "store_open": (skus, schema.HISTORY_DAYS),
            "discount": (skus, schema.HISTORY_DAYS), "future_discount": (skus, schema.HORIZON),
            "future_open": (skus, schema.HORIZON), "regular_price": (skus, schema.HISTORY_DAYS),
            "future_regular_price": (skus, schema.HORIZON), "group_units": (skus, schema.HISTORY_DAYS),
            "group_products": (skus, schema.HISTORY_DAYS),
        }
        for name, shape in expected.items():
            if getattr(self, name).shape != shape:
                raise ValueError(f"{name} has shape {getattr(self, name).shape}, expected {shape}")

    @property
    def skus(self) -> int:
        return len(self.category_id)

    @property
    def clean(self) -> np.ndarray:
        """Days whose sales are an uncensored observation."""
        return self.listed & self.store_open & (self.stockout == 0)


def category_ids(category: str | None, sector: str | None = None) -> tuple:
    """Map names to ids; unknown names get the dedicated unknown id."""
    category_id = schema.CATEGORY_NAMES.index(category) if category in schema.CATEGORY_NAMES else schema.UNKNOWN_CATEGORY
    sector_id = schema.SECTOR_NAMES.index(sector) if sector in schema.SECTOR_NAMES else schema.UNKNOWN_SECTOR
    return category_id, sector_id


def group_arrays(as_of: date, group: dict | None) -> tuple:
    """The group's (units, product-days) for the HISTORY_DAYS days ending on as_of, from {date: (units, products)}."""
    units = np.zeros(schema.HISTORY_DAYS, dtype=np.float32)
    products = np.zeros(schema.HISTORY_DAYS, dtype=np.float32)
    if group:
        first = as_of - timedelta(days=schema.HISTORY_DAYS - 1)
        for day, (sold, count) in group.items():
            step = (day - first).days
            if 0 <= step < schema.HISTORY_DAYS:
                units[step], products[step] = sold, count
    return units, products


def batch_from_payload(as_of: date, category: str | None, sector: str | None, history: list, plan: list,
                       age_days: int | None = None, group: dict | None = None) -> SeriesBatch:
    """Build a one-series batch from service-style rows.

    history: consecutive days ending at as_of, each {date, units_sold, stockout (bool|None),
             optional discount, optional store_open, optional regular_price}.
    plan: the next HORIZON days, each {date, optional discount, optional store_open, optional regular_price}.
    age_days: true age of the series when `history` is shorter than its life (the backend keeps a short window).
    group: the daily totals of the series' group, {date: (units, products)}; days after as_of are ignored.
    The forecast origin is the day after as_of.
    """
    origin = as_of + timedelta(days=1)
    if len(plan) != schema.HORIZON:
        raise ValueError(f"plan must have {schema.HORIZON} days")
    for step, row in enumerate(history):
        expected = as_of - timedelta(days=len(history) - 1 - step)
        if row["date"] != expected:
            raise ValueError("history dates must be consecutive and end on as_of")
    for step, row in enumerate(plan):
        if row["date"] != origin + timedelta(days=step):
            raise ValueError("plan dates must start the day after as_of")
    length = schema.HISTORY_DAYS
    recent = history[-length:]
    pad = length - len(recent)

    def column(rows, name, default, dtype):
        values = [default if row.get(name) is None else row[name] for row in rows]
        return np.array(values, dtype=dtype)

    def padded(values: np.ndarray, fill) -> np.ndarray:
        return np.concatenate([np.full(pad, fill, dtype=values.dtype), values])

    stockout = np.array([UNKNOWN_STOCKOUT if row.get("stockout") is None else int(bool(row["stockout"]))
                         for row in recent], dtype=np.int8)
    category_id, sector_id = category_ids(category, sector)
    group_units, group_products = group_arrays(as_of, group)
    return SeriesBatch(
        origin=origin,
        category_id=np.array([category_id]), sector_id=np.array([sector_id]),
        days_listed=np.array([min(max(age_days or 0, len(history)), schema.MAX_DAYS_LISTED)]),
        units=padded(column(recent, "units_sold", 0.0, np.float32), 0.0)[None, :],
        stockout=padded(stockout, 0)[None, :],
        listed=padded(np.ones(len(recent), dtype=bool), False)[None, :],
        store_open=padded(column(recent, "store_open", True, bool), True)[None, :],
        discount=padded(column(recent, "discount", 0.0, np.float32), 0.0)[None, :],
        future_discount=column(plan, "discount", 0.0, np.float32)[None, :],
        future_open=column(plan, "store_open", True, bool)[None, :],
        regular_price=padded(column(recent, "regular_price", np.nan, np.float32), np.nan)[None, :],
        future_regular_price=column(plan, "regular_price", np.nan, np.float32)[None, :],
        group_units=group_units[None, :], group_products=group_products[None, :],
    )


_STACKED = ("category_id", "sector_id", "days_listed", "units", "stockout", "listed", "store_open", "discount",
            "future_discount", "future_open", "regular_price", "future_regular_price", "group_units", "group_products")


def stack_batches(batches: list) -> SeriesBatch:
    """Concatenate batches that share one origin into a single batch."""
    first = batches[0]
    if any(batch.origin != first.origin for batch in batches):
        raise ValueError("batches must share the same origin")
    return SeriesBatch(origin=first.origin,
                       **{name: np.concatenate([getattr(batch, name) for batch in batches]) for name in _STACKED})
