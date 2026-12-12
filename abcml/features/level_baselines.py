"""Simple history-only forecasts of a series' ordinary level, and the kind of demand it has.

Unlike `history_rates` (the v1 service's baselines, which average every day), these read only plain days: listed,
open, in stock and not on promotion. They estimate what the product sells on an ordinary day, the part of a forecast
that a simple method can judge as well as the model. Promotions and calendar events are left to the model.
"""

import numpy as np

from abcml.features import schema
from abcml.features.series import SeriesBatch

PROMOTION_DEPTH = 0.05  # a day at least this deep is a promotion day
ADI_CUT, CV2_CUT = 1.32, 0.49  # Syntetos-Boylan cut-offs on the mean gap between sales and the spread of their sizes
CLASSES = ("smooth", "erratic", "intermittent", "lumpy")
RECENT_DAYS = 28
WIDE_DAYS = 56
MIN_PLAIN = 7  # plain days needed in the recent window before its mean is used, else the wider window
SES_ALPHA = 0.2
CROSTON_ALPHA = 0.1
CROSTON_BIAS = 0.95  # SBA correction
WEEKDAY_PRIOR_DAYS = 3  # each weekday's mean is pulled toward the overall mean as if it had this many more days
REFERENCE_MIN_PLAIN = 14  # plain days in the last eight weeks before the weekday line is shown as the usual sales


def plain_days(batch: SeriesBatch) -> np.ndarray:
    """[S, HISTORY_DAYS] days whose sales show the ordinary level."""
    return batch.clean & (batch.discount < PROMOTION_DEPTH)


def demand_class(batch: SeriesBatch) -> np.ndarray:
    """[S] index into CLASSES from the plain days: how often the product sells and how much each sale varies."""
    plain = plain_days(batch)
    units = batch.units.astype(np.float64)
    days = plain.sum(axis=1)
    selling = plain & (units > 0)
    sales = selling.sum(axis=1)
    adi = np.where(sales > 0, days / np.maximum(sales, 1), np.inf)
    size_mean = (units * selling).sum(axis=1) / np.maximum(sales, 1)
    size_var = ((units - size_mean[:, None]) ** 2 * selling).sum(axis=1) / np.maximum(sales - 1, 1)
    cv2 = np.where(sales >= 2, size_var / np.maximum(size_mean, 1e-12) ** 2, 0.0)
    frequent, steady = adi < ADI_CUT, cv2 < CV2_CUT
    return np.where(frequent, np.where(steady, 0, 1), np.where(steady, 2, 3))


def level_rates(batch: SeriesBatch) -> dict:
    """Units per ordinary day from plain days: a recent mean, SES and Croston-SBA. Arrays [S]."""
    plain = plain_days(batch)
    units = batch.units.astype(np.float64)
    skus, length = units.shape

    def window_mean(days: int) -> tuple:
        mask = plain[:, -days:]
        count = mask.sum(axis=1)
        return (units[:, -days:] * mask).sum(axis=1) / np.maximum(count, 1), count

    recent, recent_count = window_mean(RECENT_DAYS)
    wide, wide_count = window_mean(WIDE_DAYS)
    everything = (units * plain).sum(axis=1) / np.maximum(plain.sum(axis=1), 1)
    mean = np.where(recent_count >= MIN_PLAIN, recent, np.where(wide_count >= MIN_PLAIN, wide, everything))

    level = everything.copy()
    size, interval = np.zeros(skus), np.zeros(skus)
    has_size = np.zeros(skus, dtype=bool)
    gap = np.ones(skus)
    for day in range(length):
        live = plain[:, day]
        if not live.any():
            continue
        value = units[:, day]
        level = np.where(live, SES_ALPHA * value + (1 - SES_ALPHA) * level, level)
        positive = live & (value > 0)
        size = np.where(positive & has_size, size + CROSTON_ALPHA * (value - size), np.where(positive, value, size))
        interval = np.where(positive & has_size, interval + CROSTON_ALPHA * (gap - interval), np.where(positive, gap, interval))
        has_size |= positive
        gap = np.where(positive, 1.0, np.where(live, gap + 1, gap))
    croston = np.where(has_size, CROSTON_BIAS * size / np.maximum(interval, 1e-12), 0.0)
    return {"mean": mean, "ses": level, "croston": croston}


def weekday_daily(batch: SeriesBatch) -> np.ndarray:
    """[S, HORIZON] the 'usual for this weekday' forecast: each weekday's plain-day mean over the last eight weeks,
    pulled toward the overall mean when a weekday has few days; closed days are zero."""
    plain = plain_days(batch)[:, -WIDE_DAYS:]
    units = batch.units[:, -WIDE_DAYS:].astype(np.float64)
    first = (batch.origin.weekday() - WIDE_DAYS) % 7  # weekday of the oldest day in the window
    weekdays = (first + np.arange(WIDE_DAYS)) % 7
    overall = (units * plain).sum(axis=1) / np.maximum(plain.sum(axis=1), 1)
    rates = np.zeros((batch.skus, 7))
    for weekday in range(7):
        mask = plain & (weekdays == weekday)[None, :]
        rates[:, weekday] = ((units * mask).sum(axis=1) + WEEKDAY_PRIOR_DAYS * overall) / (mask.sum(axis=1) + WEEKDAY_PRIOR_DAYS)
    future = (batch.origin.weekday() + np.arange(schema.HORIZON)) % 7
    return rates[:, future] * batch.future_open


def reference_ready(batch: SeriesBatch) -> np.ndarray:
    """[S] whether enough recent plain days back the weekday line for it to stand for the usual sales: a product new to
    the shop, or on promotion most of the time, has too few."""
    return plain_days(batch)[:, -WIDE_DAYS:].sum(axis=1) >= REFERENCE_MIN_PLAIN
