"""Dataset diagnostics. Oracle arrays are used here only to check that the world is learnable."""

import numpy as np

from abcml.simulator.dataset import SimDataset

STABLE_SHIFT = 0.10  # |log change| of the known factors between history and forecast window
SHIFTED_SHIFT = 0.25
HEADROOM_SHIFTED_GAIN = 0.15  # oracle must cut observed WAPE by this much in shifted windows
HEADROOM_STABLE_TOLERANCE = 1.02  # and must not be worse than mean_28 in stable windows


def summarize(ds: SimDataset) -> dict:
    units, discount = ds["units_sold"], ds["discount"]
    live = ds["listed"] & ds["store_open"][None, :]
    # 1970-01-01 was a Thursday, so Monday = 0 needs an offset of 3.
    weekday = (ds["dates"].astype("datetime64[D]").astype(int) + 3) % 7
    overall = float(units[live].mean())
    profile = [float(units[:, weekday == day][live[:, weekday == day]].mean()) / overall for day in range(7)]
    promo_days = (discount > 0) & live
    calendar = ds["oracle_calendar"][live]
    return {
        "skus": int(units.shape[0]),
        "days": int(units.shape[1]),
        "store_closed_days": int((~ds["store_open"]).sum()),
        "mean_units_per_live_day": overall,
        "zero_sales_share": float((units[live] == 0).mean()),
        "stockout_share": float(ds["stockout"][live].mean()),
        "promo_day_share": float(promo_days.sum() / live.sum()),
        "mean_promo_multiplier_on_promo_days": float(ds["oracle_promo"][promo_days].mean()),
        "calendar_multiplier_p05_p95": [float(np.percentile(calendar, 5)), float(np.percentile(calendar, 95))],
        "weekday_profile_monday_first": [round(value, 3) for value in profile],
        "lost_demand_share": float(ds["oracle_lost_demand"][live].sum() / max(ds["oracle_latent_demand"][live].sum(), 1)),
    }


def _wape(forecast: np.ndarray, actual: np.ndarray) -> float | None:
    total = actual.sum()
    return float(np.abs(forecast - actual).sum() / total) if total > 0 else None


def known_factors(ds: SimDataset) -> np.ndarray:
    """Oracle product of the factors a forecaster with the calendar, promotion and price plan could know."""
    return ds["oracle_weekday"] * ds["oracle_season"] * ds["oracle_calendar"] * ds["oracle_promo"] \
        * ds["oracle_price"] * ds["store_open"][None, :]


def _shift(known_past: np.ndarray, clean_past: np.ndarray, known_future: np.ndarray) -> np.ndarray:
    """|log change| of the known factors between the clean history days and the forecast days."""
    past = (known_past * clean_past).sum(axis=1) / np.maximum(clean_past.sum(axis=1), 1)
    future = known_future.sum(axis=1) / known_future.shape[1]
    return np.abs(np.log(np.maximum(future, 1e-9) / np.maximum(past, 1e-9)))


def window_shift(ds: SimDataset, sku: np.ndarray, origin: np.ndarray, horizon: int = 7, history: int = 28,
                 cache: tuple | None = None) -> np.ndarray:
    """Shift of each (sku, origin) window; used to group evaluation windows into stable and shifted.

    `cache` is the optional pair (known_factors(ds), clean mask) to avoid recomputing it for every call.
    """
    known, clean = cache if cache is not None else (known_factors(ds), ~ds["stockout"] & ds["listed"])
    rows = np.asarray(sku)[:, None]
    past = np.asarray(origin)[:, None] + np.arange(-history, 0)[None, :]
    future = np.asarray(origin)[:, None] + np.arange(horizon)[None, :]
    return _shift(known[rows, past], clean[rows, past], known[rows, future])


def headroom(ds: SimDataset, horizon: int = 7, stride: int = 7, history: int = 28, min_clean: int = 14) -> dict:
    """Compare mean_28 with a forecaster that knows the future calendar, promotions and closures.

    The oracle rescales the recent clean level by the known factors, so it bounds what a model
    using future covariates can gain; it also knows per-SKU sensitivities. Windows are grouped by
    how much the known factors change between the history and the forecast window, because only
    shifted windows can benefit. "observed" targets are noisy sales; "expected" targets are the
    noise-free demand rate.
    """
    units, rate = ds["units_sold"].astype(float), ds["oracle_rate"].astype(float)
    listed, stockout = ds["listed"], ds["stockout"]
    known = known_factors(ds)
    clean = ~stockout & listed
    rows = []
    for origin in range(history, units.shape[1] - horizon + 1, stride):
        past, future = slice(origin - history, origin), slice(origin, origin + horizon)
        clean_past = clean[:, past]
        clean_count = clean_past.sum(axis=1)
        clean_units = (units[:, past] * clean_past).sum(axis=1)
        baseline = clean_units / np.maximum(clean_count, 1) * horizon
        known_past = (known[:, past] * clean_past).sum(axis=1)
        known_future = known[:, future].sum(axis=1)
        oracle = np.where(known_past > 0, clean_units / np.maximum(known_past, 1e-9), 0) * known_future
        shift = _shift(known[:, past], clean_past, known[:, future])
        usable = (clean_count >= min_clean) & listed[:, past].all(axis=1) & listed[:, future].all(axis=1) \
            & ~stockout[:, future].any(axis=1)
        rows.append(np.column_stack([
            shift[usable], units[:, future].sum(axis=1)[usable], rate[:, future].sum(axis=1)[usable],
            baseline[usable], oracle[usable]]))
    data = np.concatenate(rows)
    shift = data[:, 0]
    groups = {"stable": shift < STABLE_SHIFT, "shifted": shift >= SHIFTED_SHIFT}
    result = {}
    for name, mask in groups.items():
        part = data[mask]
        entry = {"windows": int(len(part))}
        for label, column in (("observed", 1), ("expected", 2)):
            base, oracle = _wape(part[:, 3], part[:, column]), _wape(part[:, 4], part[:, column])
            entry[label] = {"mean_28_wape": base, "oracle_wape": oracle,
                            "oracle_gain": None if not base else 1 - oracle / base}
        result[name] = entry
    shifted, stable = result["shifted"]["observed"], result["stable"]["observed"]
    result["passes"] = bool(
        shifted["oracle_gain"] is not None and shifted["oracle_gain"] >= HEADROOM_SHIFTED_GAIN
        and stable["oracle_wape"] <= stable["mean_28_wape"] * HEADROOM_STABLE_TOLERANCE)
    return result
