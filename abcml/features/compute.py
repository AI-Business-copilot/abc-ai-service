"""Single entry point that turns a SeriesBatch into model features."""

import numpy as np

from abcml.features import calendar_features, group_features, history_features, price_features, promo_features, schema
from abcml.features.series import SeriesBatch


def compute_features(batch: SeriesBatch) -> tuple:
    """Return (X [S, HORIZON, F] float32 in schema order, baseline [S] float64)."""
    skus, horizon = batch.skus, schema.HORIZON
    history = history_features.history_features(batch)  # [S] or [S, H]
    history |= group_features.group_features(batch.origin, batch.group_units, batch.group_products)
    calendar = calendar_features.future_calendar(batch.origin, horizon)  # [H], shared by all series
    planned = {
        **promo_features.closure_features(batch.store_open, batch.future_open),
        **promo_features.promo_features(batch.discount, batch.future_discount),
        **price_features.price_features(batch.regular_price, batch.future_regular_price),
    }  # [S, H] or [S]
    if set(history) | set(calendar) | set(planned) != set(schema.FEATURE_NAMES):
        raise RuntimeError("computed features do not match the schema")
    matrix = np.empty((skus, horizon, len(schema.FEATURE_NAMES)), dtype=np.float32)
    for index, name in enumerate(schema.FEATURE_NAMES):
        if name in calendar:
            values = np.asarray(calendar[name], dtype=np.float64)[None, :]
        else:
            values = np.asarray(history[name] if name in history else planned[name], dtype=np.float64)
            if values.ndim == 1:
                values = values[:, None]
        matrix[:, :, index] = values
    return matrix, history_features.baseline_rate(history)
