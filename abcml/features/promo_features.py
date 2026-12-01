"""Promotion and store-closure features of the forecast days.

Only the planned discounts of the forecast window and the discounts of the history are used,
never anything beyond the window, so the service can reproduce them from its payload.
"""

import numpy as np

from abcml.features import schema

PAST_DAYS = 30
SINCE_END_CAP = 14


def _first_hit(hits: list, default: float) -> np.ndarray:
    """hits[k-1] is a bool [S, H] for k=1..; return the smallest k with a hit, else default."""
    result = np.full(hits[0].shape, default, dtype=np.float64)
    pending = np.ones(hits[0].shape, dtype=bool)
    for step, hit in enumerate(hits, start=1):
        found = pending & hit
        result[found] = step
        pending &= ~found
    return result


def closure_features(history_open: np.ndarray, future_open: np.ndarray) -> dict:
    horizon = future_open.shape[1]
    closed = ~np.concatenate([history_open[:, -PAST_DAYS:], future_open], axis=1)
    closed = np.concatenate([closed, np.zeros((closed.shape[0], schema.CLOSURE_CAP), dtype=bool)], axis=1)
    cap = schema.CLOSURE_CAP
    since = _first_hit([closed[:, PAST_DAYS - k:PAST_DAYS - k + horizon] for k in range(1, cap + 1)], cap)
    until = _first_hit([closed[:, PAST_DAYS + k:PAST_DAYS + k + horizon] for k in range(1, cap + 1)], cap)
    return {"days_since_closed": since, "days_until_closed": until}


def promo_features(history_discount: np.ndarray, future_discount: np.ndarray) -> dict:
    skus, horizon = future_discount.shape
    amount = np.concatenate([history_discount[:, -PAST_DAYS:], future_discount,
                             np.zeros((skus, PAST_DAYS + horizon))], axis=1).astype(np.float64)
    on = amount > 0
    today = on[:, PAST_DAYS:PAST_DAYS + horizon]

    def window(array: np.ndarray, shift: int) -> np.ndarray:
        return array[:, PAST_DAYS + shift:PAST_DAYS + shift + horizon]

    run = today.astype(np.float64)
    alive = today.copy()
    for step in range(1, PAST_DAYS):
        alive &= window(on, -step)
        run += alive
    left = np.zeros((skus, horizon))
    alive = today.copy()
    for step in range(1, horizon + 1):
        alive &= window(on, step)
        left += alive
    since = np.full((skus, horizon), np.nan)
    depth = np.full((skus, horizon), np.nan)
    pending = ~today
    for step in range(1, SINCE_END_CAP + 1):
        found = pending & window(on, -step)
        since[found] = step
        depth[found] = window(amount, -step)[found]
        pending &= ~found
    until = np.full((skus, horizon), np.nan)
    next_depth = np.full((skus, horizon), np.nan)
    pending = np.ones((skus, horizon), dtype=bool)
    for step in range(1, horizon + 1):
        found = pending & window(on, step) & ~window(on, step - 1)
        until[found] = step
        next_depth[found] = window(amount, step)[found]
        pending &= ~found
    return {
        "discount": future_discount.astype(np.float64),
        "promo_run_length": run,
        "promo_days_left": left,
        "days_since_promo_end": since,
        "last_promo_depth": depth,
        "days_to_next_promo": until,
        "next_promo_depth": next_depth,
        "mean_discount_horizon": np.repeat(future_discount.mean(axis=1, keepdims=True), horizon, axis=1),
    }
