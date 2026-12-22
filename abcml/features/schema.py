"""Feature schema: names, groups, constants and a hash that artifacts must match."""

import hashlib
import json

from abcml import vn_calendar

SCHEMA_VERSION = "features-v3"  # v2 (2026-12-21): list price features; v3 (2026-12-22): group season features
# Older schemas whose models this code still serves: v3 only added the group_season group, every v2 feature is computed as
# before, so a v2 model reads its own columns by name.
READABLE_VERSIONS = ("features-v2",)
HORIZON = 28  # days forecast after the origin
HISTORY_DAYS = 400  # fixed window; shorter histories are left-padded as "not listed"
MIN_HISTORY = 28  # minimum listed days before an origin, same as the service
MIN_CLEAN = 3  # clean days needed before a window mean is trusted
PRIOR_RATE = 0.5  # units/day pseudo-observation that keeps baselines positive
PRIOR_DAYS = 3
EVENT_CLIP = 45  # event offsets beyond this many days are missing
CLOSURE_CAP = 30
MAX_DAYS_LISTED = 730

CATEGORY_NAMES = (
    "ao_thun", "ao_khoac", "quan_jean", "vay_dam", "phu_kien", "cham_soc_da", "trang_diem", "nuoc_hoa_qua_tang",
)
SECTOR_NAMES = ("fashion", "cosmetics")
# The sector of each product group, as the simulated worlds the model learned from have it. The service is told the group
# only, so the sector is taken from here; a request without a known group stays unknown in both.
CATEGORY_SECTORS = {
    "ao_thun": "fashion", "ao_khoac": "fashion", "quan_jean": "fashion", "vay_dam": "fashion", "phu_kien": "fashion",
    "cham_soc_da": "cosmetics", "trang_diem": "cosmetics", "nuoc_hoa_qua_tang": "cosmetics",
}
UNKNOWN_CATEGORY = len(CATEGORY_NAMES)
UNKNOWN_SECTOR = len(SECTOR_NAMES)

CALENDAR_COLUMNS = (
    "weekday", "is_weekend", "day_of_month", "days_to_month_end", "month", "day_of_year",
    "is_public_holiday", "is_salary_window",
)
EVENT_COLUMNS = tuple(f"event_offset_{name}" for name in vn_calendar.EVENT_IDS)

FEATURE_GROUPS = {
    "level": (
        "mean_7", "mean_14", "mean_28", "mean_56", "clean_count_28", "std_28", "active_share_28",
        "days_since_sale", "trend_7_28", "trend_14_56", "stockout_share_28", "days_since_stockout",
        "baseline_all", "baseline_nonpromo", "baseline_count", "nonpromo_count",
    ),
    "weekday": ("same_weekday_mean_8w", "weekday_ratio_hist", "same_weekday_count"),
    "promo_hist": (
        "hist_promo_share_28", "hist_mean_discount_28", "promo_uplift_112", "promo_uplift_n",
        "hist_discount_on_promo_112",
    ),
    "static": ("category_id", "sector_id", "days_listed"),
    "yearly": ("lag364_mean_7", "lag364_level", "lag364_ratio"),
    # The product's group a year ago (and this past week), from the group's daily totals the backend sends.
    "group_season": ("group_lag364_ratio", "group_lag364_ratio_noevent", "group_lag364_products", "group_lag364_days",
                     "group_recent_ratio"),
    "calendar": ("horizon_step",) + CALENDAR_COLUMNS,
    "event": EVENT_COLUMNS,
    "closure": ("days_since_closed", "days_until_closed"),
    "promo_future": (
        "discount", "promo_run_length", "promo_days_left", "days_since_promo_end", "last_promo_depth",
        "days_to_next_promo", "next_promo_depth", "mean_discount_horizon",
    ),
    "price_hist": ("price_ratio_28", "price_ratio_56"),
    "price_future": ("future_price_ratio", "future_price_vs_28", "days_since_price_change", "last_price_change_pct"),
}
# Groups computed from information known about the forecast window itself.
FUTURE_GROUPS = ("calendar", "event", "closure", "promo_future", "price_future")
FEATURE_NAMES = tuple(name for names in FEATURE_GROUPS.values() for name in names)
CATEGORICAL_FEATURES = ("category_id", "sector_id")
NEVER_MISSING = (
    "baseline_all", "baseline_nonpromo", "baseline_count", "nonpromo_count", "clean_count_28",
    "days_since_sale", "days_since_stockout", "stockout_share_28", "hist_promo_share_28", "hist_mean_discount_28",
    "promo_uplift_n", "same_weekday_count", "category_id", "sector_id", "days_listed", "group_lag364_days",
    "days_since_closed", "days_until_closed", "discount", "promo_run_length", "promo_days_left",
    "mean_discount_horizon",
) + FEATURE_GROUPS["calendar"] + FEATURE_GROUPS["price_hist"] + FEATURE_GROUPS["price_future"]

if len(set(FEATURE_NAMES)) != len(FEATURE_NAMES):
    raise RuntimeError("duplicate feature names")


def columns(*groups: str) -> list:
    """Column indices of the given groups, in schema order."""
    selected = {name for group in groups for name in FEATURE_GROUPS[group]}
    return [index for index, name in enumerate(FEATURE_NAMES) if name in selected]


def without(*groups: str) -> list:
    """Column indices of every feature not in the given groups."""
    dropped = {name for group in groups for name in FEATURE_GROUPS[group]}
    return [index for index, name in enumerate(FEATURE_NAMES) if name not in dropped]


def schema_hash() -> str:
    payload = {
        "version": SCHEMA_VERSION, "groups": {key: list(value) for key, value in FEATURE_GROUPS.items()},
        "constants": [HORIZON, HISTORY_DAYS, MIN_HISTORY, MIN_CLEAN, PRIOR_RATE, PRIOR_DAYS, EVENT_CLIP,
                      CLOSURE_CAP, MAX_DAYS_LISTED], "categories": list(CATEGORY_NAMES),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
