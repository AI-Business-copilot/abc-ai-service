"""Season of a product group a year ago, read from the whole group rather than the one product.

The input is one daily series per group over the shop's history window: the units its products sold on clean days (listed,
open, not out of stock, no discount) and how many products such days counted. Rates are units per product-day, so a group
that added products is not read as a busier season. The SKU's own year-ago features stay; these say what the group did.
"""

from datetime import date, timedelta
from functools import lru_cache

import numpy as np

from abcml import vn_calendar
from abcml.features import schema
from abcml.simulator.config import EVENTS

LAG_DAYS = 364
BASE_DAYS = 28
LAG_HALF_WIDTH = 3  # days either side of the same date a year ago, as `lag364_mean_7`
RECENT_DAYS, RECENT_BASE_DAYS = 7, 28  # this year: the last week against the four weeks before it
PRIOR_PRODUCT_DAYS = 7.0  # pseudo product-days at the reference rate that pull a thin window towards no change
MIN_BASE_PRODUCT_DAYS = 14
MIN_WINDOW_PRODUCT_DAYS = 3
RATIO_CLIP = (0.2, 5.0)


@lru_cache(maxsize=8192)
def _is_event_day(day: date) -> bool:
    for year in (day.year - 1, day.year, day.year + 1):
        if not vn_calendar.TABLE_FIRST_YEAR <= year <= vn_calendar.TABLE_LAST_YEAR:
            continue
        for name, when in vn_calendar.event_dates(year).items():
            spec = EVENTS.get(name)
            if spec is not None and -spec.pre <= (day - when).days < spec.during + spec.post:
                return True
    return False


@lru_cache(maxsize=512)
def event_mask(origin: date) -> np.ndarray:
    """[HISTORY_DAYS] True on the history days that fall in an event's build-up, days or after days."""
    first = origin - timedelta(days=schema.HISTORY_DAYS)
    mask = np.array([_is_event_day(first + timedelta(days=step)) for step in range(schema.HISTORY_DAYS)])
    mask.setflags(write=False)
    return mask


def _ratio(units_window, products_window, units_base, products_base):
    """Pooled rate of a window over the pooled reference rate, shrunk towards 1; NaN without enough product-days."""
    with np.errstate(divide="ignore", invalid="ignore"):
        reference = units_base / products_base
        rate = (units_window + PRIOR_PRODUCT_DAYS * reference) / (products_window + PRIOR_PRODUCT_DAYS)
        ratio = np.clip(rate / reference, *RATIO_CLIP)
    enough = (products_base >= MIN_BASE_PRODUCT_DAYS) & (units_base > 0) & (products_window >= MIN_WINDOW_PRODUCT_DAYS)
    return np.where(enough, ratio, np.nan)


def group_features(origin: date, units: np.ndarray, products: np.ndarray) -> dict:
    """units, products: [S, HISTORY_DAYS] of each SKU's group (zeros where unknown). Returns [S, H] or [S] arrays."""
    length, horizon = schema.HISTORY_DAYS, schema.HORIZON
    units = np.asarray(units, dtype=np.float64)
    products = np.asarray(products, dtype=np.float64)
    ordinary = ~event_mask(origin)
    lag_index = length + np.arange(horizon)[:, None] - LAG_DAYS + np.arange(-LAG_HALF_WIDTH, LAG_HALF_WIDTH + 1)[None, :]
    # The four weeks just before the first day any window reads, so the reference and the season never share a day.
    base_end = length - LAG_DAYS - LAG_HALF_WIDTH
    base = slice(base_end - BASE_DAYS, base_end)
    features = {}
    for suffix, keep in (("", np.ones(length, dtype=bool)), ("_noevent", ordinary)):
        u, p = units * keep, products * keep
        lag_u, lag_p = u[:, lag_index].sum(axis=2), p[:, lag_index].sum(axis=2)
        base_u, base_p = u[:, base].sum(axis=1), p[:, base].sum(axis=1)
        features[f"group_lag364_ratio{suffix}"] = _ratio(lag_u, lag_p, base_u[:, None], base_p[:, None])
        if not suffix:
            features["group_lag364_products"] = np.where(base_p > 0, base_p / BASE_DAYS, np.nan)
            features["group_lag364_days"] = lag_p
    u, p = units * ordinary, products * ordinary
    recent = slice(length - RECENT_DAYS, length)
    before = slice(length - RECENT_DAYS - RECENT_BASE_DAYS, length - RECENT_DAYS)
    features["group_recent_ratio"] = _ratio(u[:, recent].sum(axis=1), p[:, recent].sum(axis=1),
                                            u[:, before].sum(axis=1), p[:, before].sum(axis=1))
    return features
