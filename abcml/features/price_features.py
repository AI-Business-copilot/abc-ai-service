"""List price features (features-v2): where the list price stands against the recent past, and how long ago it changed.

The list price is the price before any discount; discounts have their own features. A day whose price is not known
takes the last known one. A series with no known price at all gets the neutral values of a price that never changed,
so the model forecasts it as before.
"""

import numpy as np

from abcml.features import schema

CHANGE_TOLERANCE = 0.01  # |log| step below this is rounding, not a change
SINCE_CAP = 120  # days since the last change are capped here; the change size is dropped beyond it


def _forward_fill(values: np.ndarray) -> np.ndarray:
    """Carry the last known value forward along the days; leading unknown days stay NaN."""
    known = ~np.isnan(values)
    index = np.where(known, np.arange(values.shape[1])[None, :], 0)
    np.maximum.accumulate(index, axis=1, out=index)
    filled = np.take_along_axis(values, index, axis=1)
    return np.where(known.cumsum(axis=1) > 0, filled, np.nan)


def _recent_mean(history: np.ndarray, days: int, fallback: np.ndarray) -> np.ndarray:
    window = history[:, -days:]
    count = (~np.isnan(window)).sum(axis=1)
    total = np.nansum(window, axis=1)
    return np.where(count > 0, total / np.maximum(count, 1), fallback)


def price_features(history_price: np.ndarray, future_price: np.ndarray) -> dict:
    skus, horizon = future_price.shape
    history = history_price.astype(np.float64)
    history[~(history > 0)] = np.nan
    filled = _forward_fill(history)
    now = filled[:, -1]
    known = ~np.isnan(now)
    current = np.where(known, now, 1.0)
    mean28 = _recent_mean(history, 28, current)
    mean56 = _recent_mean(history, 56, current)

    planned = future_price.astype(np.float64)
    planned[~(planned > 0)] = np.nan
    planned = _forward_fill(np.concatenate([current[:, None], planned], axis=1))[:, 1:]

    # Last change up to each forecast day, over the history and the plan together.
    # Days before the first known price take that first price, so the start of the record is not read as a change.
    first = _forward_fill(history[:, ::-1])[:, ::-1]
    past = np.where(np.isnan(filled), first, filled)
    past = np.where(np.isnan(past), current[:, None], past)
    path = np.log(np.concatenate([past, planned], axis=1))
    step = np.diff(path, axis=1, prepend=path[:, :1])
    changed = np.abs(step) > CHANGE_TOLERANCE
    positions = np.where(changed, np.arange(path.shape[1])[None, :], -1)
    last = np.maximum.accumulate(positions, axis=1)[:, -horizon:]
    target = history.shape[1] + np.arange(horizon)[None, :]
    since = np.where(last >= 0, target - last, SINCE_CAP).astype(np.float64)
    size = np.where(last >= 0, np.take_along_axis(step, np.maximum(last, 0), axis=1), 0.0)
    recent = since < SINCE_CAP
    neutral = ~known[:, None]
    return {
        "price_ratio_28": np.where(known, current / mean28, 1.0),
        "price_ratio_56": np.where(known, current / mean56, 1.0),
        "future_price_ratio": np.where(neutral, 1.0, planned / current[:, None]),
        "future_price_vs_28": np.where(neutral, 1.0, planned / mean28[:, None]),
        "days_since_price_change": np.where(neutral | ~recent, SINCE_CAP, since),
        "last_price_change_pct": np.where(neutral | ~recent, 0.0, size),
    }
