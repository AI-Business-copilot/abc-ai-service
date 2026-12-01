"""Features computed from the history of each series (days before the origin)."""

import numpy as np

from abcml.features import schema
from abcml.features.series import SeriesBatch

SINCE_CAP = 90
UPLIFT_DAYS = 112
UPLIFT_PRIOR_DAYS = 2
UPLIFT_MIN_PROMO, UPLIFT_MIN_NORMAL = 3, 14
UPLIFT_FLOOR = 0.02
BASELINE_DAYS = 56
NONPROMO_MIN_DAYS = 14
WEEKS = 8
LAG_DAYS = 364


def _mean(values: np.ndarray, mask: np.ndarray, minimum: int = schema.MIN_CLEAN) -> tuple:
    count = mask.sum(axis=-1)
    total = (values * mask).sum(axis=-1)
    return np.where(count >= minimum, total / np.maximum(count, 1), np.nan), count


def _days_since(event: np.ndarray) -> np.ndarray:
    reversed_event = event[:, ::-1]
    found = reversed_event.any(axis=1)
    return np.where(found, np.minimum(reversed_event.argmax(axis=1) + 1, SINCE_CAP), SINCE_CAP).astype(float)


def _ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denominator > 0, numerator / denominator, np.nan)


def _shrunk(values: np.ndarray, mask: np.ndarray) -> tuple:
    count = mask.sum(axis=1)
    total = (values * mask).sum(axis=1)
    return (total + schema.PRIOR_DAYS * schema.PRIOR_RATE) / (count + schema.PRIOR_DAYS), count


def history_features(batch: SeriesBatch) -> dict:
    """Return {name: array [S] or [S, HORIZON]} for the level, weekday, promo_hist, static and yearly groups."""
    length, horizon = schema.HISTORY_DAYS, schema.HORIZON
    units = batch.units.astype(np.float64)
    clean = batch.clean
    live = batch.listed & batch.store_open
    features = {}

    means = {}
    for days in (7, 14, 28, 56):
        means[days], count = _mean(units[:, -days:], clean[:, -days:])
        features[f"mean_{days}"] = means[days]
        if days == 28:
            features["clean_count_28"] = count
    recent_units, recent_clean = units[:, -28:], clean[:, -28:]
    center = np.where(np.isnan(means[28]), 0.0, means[28])[:, None]
    count = recent_clean.sum(axis=1)
    variance = (((recent_units - center) ** 2) * recent_clean).sum(axis=1) / np.maximum(count - 1, 1)
    features["std_28"] = np.where(count >= schema.MIN_CLEAN, np.sqrt(variance), np.nan)
    features["active_share_28"] = np.where(
        count >= schema.MIN_CLEAN, ((recent_units > 0) & recent_clean).sum(axis=1) / np.maximum(count, 1), np.nan)
    features["days_since_sale"] = _days_since(live & (units > 0))
    features["trend_7_28"] = _ratio(means[7], means[28])
    features["trend_14_56"] = _ratio(means[14], means[56])
    recent_live = live[:, -28:]
    features["stockout_share_28"] = ((batch.stockout[:, -28:] == 1) & recent_live).sum(axis=1) / np.maximum(
        recent_live.sum(axis=1), 1)
    features["days_since_stockout"] = _days_since((batch.stockout == 1) & live)

    window = slice(-BASELINE_DAYS, None)
    baseline_all, count_all = _shrunk(units[:, window], clean[:, window])
    nonpromo = clean[:, window] & (batch.discount[:, window] == 0)
    baseline_nonpromo, count_nonpromo = _shrunk(units[:, window], nonpromo)
    features.update(baseline_all=baseline_all, baseline_nonpromo=baseline_nonpromo,
                    baseline_count=count_all, nonpromo_count=count_nonpromo)

    # Same weekday as each target day over the last 8 weeks, only days before the origin.
    steps = np.arange(horizon)
    weeks = steps[:, None] // 7 + 1 + np.arange(WEEKS)[None, :]
    index = length + steps[:, None] - 7 * weeks  # [H, WEEKS]
    weekday_mean, weekday_count = _mean(units[:, index], clean[:, index], minimum=2)
    features["same_weekday_mean_8w"] = weekday_mean
    features["weekday_ratio_hist"] = _ratio(weekday_mean, means[56][:, None])
    features["same_weekday_count"] = weekday_count

    promo_days = batch.listed[:, -28:]
    listed_count = np.maximum(promo_days.sum(axis=1), 1)
    features["hist_promo_share_28"] = ((batch.discount[:, -28:] > 0) & promo_days).sum(axis=1) / listed_count
    features["hist_mean_discount_28"] = (batch.discount[:, -28:] * promo_days).sum(axis=1) / listed_count
    recent_discount = batch.discount[:, -UPLIFT_DAYS:]
    on = clean[:, -UPLIFT_DAYS:] & (recent_discount > 0)
    off = clean[:, -UPLIFT_DAYS:] & (recent_discount == 0)
    on_count, off_count = on.sum(axis=1), off.sum(axis=1)
    on_total, off_total = (units[:, -UPLIFT_DAYS:] * on).sum(axis=1), (units[:, -UPLIFT_DAYS:] * off).sum(axis=1)
    floor = np.maximum(off_total / np.maximum(off_count, 1), UPLIFT_FLOOR)
    enough = (on_count >= UPLIFT_MIN_PROMO) & (off_count >= UPLIFT_MIN_NORMAL)
    features["promo_uplift_112"] = np.where(
        enough, (on_total + UPLIFT_PRIOR_DAYS * floor) / ((on_count + UPLIFT_PRIOR_DAYS) * floor), np.nan)
    features["promo_uplift_n"] = on_count
    features["hist_discount_on_promo_112"] = np.where(
        on_count > 0, (recent_discount * on).sum(axis=1) / np.maximum(on_count, 1), np.nan)

    features["category_id"] = batch.category_id
    features["sector_id"] = batch.sector_id
    features["days_listed"] = np.minimum(batch.days_listed, schema.MAX_DAYS_LISTED)

    # Sales around the same date last year (days before the origin only).
    lag_index = length + steps[:, None] - LAG_DAYS + np.arange(-3, 4)[None, :]  # [H, 7]
    lag_mean, _ = _mean(units[:, lag_index], clean[:, lag_index])
    base_slice = slice(length - LAG_DAYS - 28, length - LAG_DAYS)
    lag_level, _ = _mean(units[:, base_slice], clean[:, base_slice])
    features["lag364_mean_7"] = lag_mean
    features["lag364_level"] = lag_level
    features["lag364_ratio"] = _ratio(lag_mean, lag_level[:, None])
    return features


def baseline_rate(features: dict) -> np.ndarray:
    """Rate used as log offset: the non-promotion baseline when it has enough days, else the overall one."""
    enough = features["nonpromo_count"] >= NONPROMO_MIN_DAYS
    return np.where(enough, features["baseline_nonpromo"], features["baseline_all"])
