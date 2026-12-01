"""Comparison baselines: history-only methods, a calendar rule fitted by IPF, and the deployed v1 service."""

import numpy as np

from abcml.features import schema
from abcml.features.builder import DatasetView, FeatureFrame
from abcml.features.series import SeriesBatch
from abcml.simulator.dataset import SimDataset

ALPHA = 0.3  # SES smoothing, as in forecast_core
CROSTON_ALPHA = 0.1
CROSTON_BIAS = 0.95
IMPUTE_MIN_CLEAN = 7


def imputed_values(batch: SeriesBatch) -> np.ndarray:
    """Sales with out-of-stock days replaced by the mean of in-stock days (forecast_core.observed_values)."""
    units = batch.units.astype(np.float64)
    stockout = batch.stockout == 1
    clean = batch.listed & (batch.stockout == 0)
    count = clean.sum(axis=1)
    mean = (units * clean).sum(axis=1) / np.maximum(count, 1)
    replace = (count >= IMPUTE_MIN_CLEAN)[:, None] & batch.listed & stockout
    return np.where(replace, mean[:, None], units)


def history_rates(batch: SeriesBatch) -> dict:
    """Daily-rate forecasts of mean_28, SES, Croston-SBA and a 7-day repeat, as the v1 service computes them.

    The service has no store calendar, so closed days count as zero sales here.
    """
    values, listed = imputed_values(batch), batch.listed
    skus, length = values.shape
    listed_count = listed.sum(axis=1)
    first = length - listed_count  # listed days form a suffix of the window
    rates = {"mean_28": values[:, -28:].sum(axis=1) / 28, "seasonal_naive_7": values[:, -7:].sum(axis=1) / 7}

    head = np.minimum(7, listed_count)
    index = np.minimum(first[:, None] + np.arange(7)[None, :], length - 1)
    head_values = np.take_along_axis(values, index, axis=1) * (np.arange(7)[None, :] < head[:, None])
    level = head_values.sum(axis=1) / np.maximum(head, 1)
    size = np.zeros(skus)
    interval = np.zeros(skus)
    has_size = np.zeros(skus, dtype=bool)
    gap = np.ones(skus)
    for day in range(length):
        live = listed[:, day]
        value = values[:, day]
        level = np.where(live, ALPHA * value + (1 - ALPHA) * level, level)
        positive = live & (value > 0)
        size = np.where(positive & has_size, size + CROSTON_ALPHA * (value - size), np.where(positive, value, size))
        interval = np.where(positive & has_size, interval + CROSTON_ALPHA * (gap - interval),
                            np.where(positive, gap, interval))
        has_size |= positive
        gap = np.where(positive, 1.0, np.where(live, gap + 1, gap))
    rates["ses"] = level
    rates["croston_sba"] = np.where(has_size, CROSTON_BIAS * size / np.maximum(interval, 1e-12), 0.0)
    return rates


def window_forecasts(frame: FeatureFrame, datasets: dict, windows: tuple = (7, 14, 28)) -> dict:
    """{window: {method: total [n windows]}} of the history baselines for every window of a frame."""
    count = len(frame) // schema.HORIZON
    world = frame.meta["world_id"].reshape(count, -1)[:, 0]
    sku = frame.meta["sku_index"].reshape(count, -1)[:, 0]
    origin = frame.meta["origin_index"].reshape(count, -1)[:, 0]
    rates = {}
    views = {}
    for key in np.unique(np.column_stack([world, origin]), axis=0):
        w, o = int(key[0]), int(key[1])
        rows = np.flatnonzero((world == w) & (origin == o))
        if w not in views:
            views[w] = DatasetView(datasets[w])
        for method, value in history_rates(views[w].batch(sku[rows], o)).items():
            rates.setdefault(method, np.zeros(count))[rows] = value
    return {window: {method: value * window for method, value in rates.items()} for window in windows}


# ----------------------------------------------------------------------------- calendar rule


def _event_columns() -> list:
    return [index for index, name in enumerate(schema.FEATURE_NAMES) if name in schema.EVENT_COLUMNS]


_DISCOUNT_EDGES = np.array([1e-9, 0.1, 0.2, 0.3, 0.4])
_EVENT_EDGES = np.arange(-25, 21, 5)


def rule_codes(x: np.ndarray) -> list:
    """Category codes (0 = no effect) of the factors used by the calendar rule, one int array per factor."""
    index = {name: position for position, name in enumerate(schema.FEATURE_NAMES)}
    codes = [x[:, index["weekday"]].astype(np.int8) + 1,
             np.searchsorted(_DISCOUNT_EDGES, x[:, index["discount"]], side="left").astype(np.int8) * (x[:, index["discount"]] > 0),
             x[:, index["is_public_holiday"]].astype(np.int8), x[:, index["is_salary_window"]].astype(np.int8)]
    for column in _event_columns():
        offset = x[:, column]
        bucket = np.searchsorted(_EVENT_EDGES, offset, side="right")  # 1.. inside the grid
        inside = ~np.isnan(offset) & (offset >= _EVENT_EDGES[0]) & (offset < _EVENT_EDGES[-1] + 5)
        codes.append(np.where(inside, bucket, 0).astype(np.int8))
    return codes


class CalendarRule:
    """baseline * product of factors for weekday, discount depth, holidays, salary window and event offsets.

    Fitted by iterative proportional fitting of a log-linear Poisson model; unlike the ML model it has no
    per-series elasticity and no interactions.
    """

    def __init__(self, factors: list | None = None):
        self.factors = factors

    def fit(self, x: np.ndarray, y: np.ndarray, baseline: np.ndarray, iterations: int = 12) -> "CalendarRule":
        codes = rule_codes(x)
        sizes = [int(code.max()) + 1 for code in codes]
        factors = [np.ones(size) for size in sizes]
        prediction = baseline.astype(np.float64)
        y = y.astype(np.float64)
        for _ in range(iterations):
            for code, factor in zip(codes, factors):
                without = prediction / factor[code]
                observed = np.bincount(code, weights=y, minlength=len(factor))
                expected = np.bincount(code, weights=without, minlength=len(factor))
                updated = np.where(expected > 0, observed / np.maximum(expected, 1e-12), 1.0)
                prediction = without * updated[code]
                factor[:] = updated
        self.factors = [factor.tolist() for factor in factors]
        return self

    def rates(self, x: np.ndarray, baseline: np.ndarray) -> np.ndarray:
        result = baseline.astype(np.float64).copy()
        for code, factor in zip(rule_codes(x), self.factors):
            table = np.ones(max(len(factor), int(code.max()) + 1))
            table[:len(factor)] = factor
            result *= table[code]
        return result
