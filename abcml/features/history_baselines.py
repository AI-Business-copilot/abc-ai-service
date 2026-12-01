"""History-only baselines (mean_28, SES, Croston-SBA, 7-day repeat) computed the way the v1 service does."""

import numpy as np

from abcml.features.series import SeriesBatch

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


