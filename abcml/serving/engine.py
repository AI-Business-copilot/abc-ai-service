"""Forecast engine of the v2 API: model forecast, per-series backtest, fallback, confidence and explanations."""

from dataclasses import dataclass, replace
from datetime import date, timedelta

import numpy as np

from abcml import vn_calendar
from abcml.features import price_features, schema
from abcml.features.compute import compute_features
from abcml.features.history_baselines import history_rates
from abcml.features.level_baselines import reference_ready, weekday_daily
from abcml.features.series import SeriesBatch, batch_from_payload, stack_batches
from abcml.model.calibration import WINDOWS
from abcml.model.predictor import Predictor
from abcml.serving.adjustments import day_multipliers, weekday_multipliers

MODEL_NAME = "LIGHTGBM_V2"
FALLBACK_NAME = "MEAN_28"
REFERENCE_NAME = "WEEKDAY_MEAN"  # the line shown next to the forecast: what the product usually sells on that weekday
SIMPLE_METHODS = ("weekday", "ses", "croston")  # scored in the backtest beside mean_28, for the shop's comparison of methods
MAX_TRAINED_DISCOUNT = 0.5
BACKTEST_STEP = 7
# Days of a backtest week that must have ended in stock for it to be scored. Only the days that ran out of stock (or whose
# stock is unknown) are left out, from the forecast and from what sold alike: a product that sells out often still gets its
# weeks scored, instead of the check keeping only the weeks it had stock throughout.
MIN_SCORED_DAYS = 4
MIN_HISTORY_DAYS = schema.MIN_HISTORY
DRIVER_MIN_EFFECT = 0.03
# A list price more than this far from today's is simulated at this distance: the training worlds change a price by at
# most 20% at a time.
MAX_TRAINED_PRICE_STEP = 0.2
PRICE_COLUMNS = ("price_ratio_28", "price_ratio_56", "future_price_ratio", "future_price_vs_28", "days_since_price_change",
                 "last_price_change_pct")



def price_moved(features: np.ndarray) -> np.ndarray:
    """Series whose list price features are not those of a price that never changed, on any forecast day."""
    names = {name: position for position, name in enumerate(schema.FEATURE_NAMES)}
    columns = features[:, :, [names[name] for name in PRICE_COLUMNS]]
    neutral = np.array([1.0, 1.0, 1.0, 1.0, price_features.SINCE_CAP, 0.0])
    return (np.abs(columns - neutral) > 1e-9).any(axis=(1, 2))


def last_price_change(history: np.ndarray, plan: np.ndarray, origin: date) -> dict | None:
    """The newest change of the list price over the history and the plan of one series: its first day and the prices
    before and after; None when the known prices never change. Unknown days do not break a run of the same price."""
    prices = np.concatenate([history, plan]).astype(np.float64)
    known = np.flatnonzero(prices > 0)
    if known.size < 2:
        return None
    steps = np.abs(np.diff(np.log(prices[known]))) > price_features.CHANGE_TOLERANCE
    if not steps.any():
        return None
    after = int(np.flatnonzero(steps)[-1]) + 1
    day = origin + timedelta(days=int(known[after]) - history.size)
    return {"change_date": day.isoformat(), "from_price": float(prices[known[after - 1]]), "to_price": float(prices[known[after]])}


def current_price(batch: SeriesBatch) -> float | None:
    """Today's list price: the plan's first day, else the last known one of the history; None when neither is known."""
    planned = float(batch.future_regular_price[0, 0])
    if planned > 0:
        return planned
    known = batch.regular_price[0][batch.regular_price[0] > 0]
    return float(known[-1]) if known.size else None


def group_lookup(groups: list) -> dict:
    """{group_id: {date: (units, products)}} of a request's group totals."""
    return {group.group_id: {day.date: (day.units, day.products) for day in group.history} for group in groups}


@dataclass(frozen=True)
class EngineConfig:
    backtest_windows: int = 6  # as many weeks as the shop's check of published forecasts keeps, so both read alike
    gate_ratio: float | None = None  # fall back when model WAPE > ratio * mean_28 WAPE over enough windows
    sparse_rate: float | None = 0.2  # units/day of mean_28 below which the series is too sparse for the model to beat it
    gate_min_windows: int = 3
    min_clean_28: int = 7
    min_clean_56: int = 14
    confidence_cuts: tuple = (1.02, 1.75)  # relative P10-P90 width of the 14-day total (terciles on validation worlds)


def _plan_row(day) -> dict:
    return {"date": day.date, "discount": day.discount, "store_open": day.store_open, "regular_price": day.regular_price}


def _history_as_plan(day) -> dict:
    return {"date": day.date, "discount": day.discount or 0.0, "store_open": True if day.store_open is None else day.store_open,
            "regular_price": day.regular_price}


def _history_row(day) -> dict:
    return {"date": day.date, "units_sold": day.units_sold, "stockout": day.stockout, "discount": day.discount,
            "store_open": day.store_open, "regular_price": day.regular_price}


def _clean(day) -> bool:
    return day.stockout is False and day.store_open is not False


def _metrics(actual: list, forecast: list) -> dict | None:
    if not actual:
        return None
    actual, forecast = np.array(actual, dtype=float), np.array(forecast, dtype=float)
    total = actual.sum()
    error = np.abs(forecast - actual)
    return {"wape": float(error.sum() / total) if total > 0 else None, "mae": float(error.mean()),
            "bias": float((forecast - actual).sum() / total) if total > 0 else None}


def _served_backtest(backtest: dict, by_model: bool) -> dict:
    """The backtest as returned: with the score of the forecast as served (the model with the shop's corrections of each
    window's time, or the 28-day mean with the product's level correction) when the request carried those corrections."""
    result = {key: value for key, value in backtest.items() if not key.startswith("_")}
    if "_served" in backtest:
        way = "MODEL" if by_model else "FALLBACK"
        result["served"] = backtest["_served"][way]
        result["weeks"] = [{**week, "served": backtest["_served_weeks"][way][position]} for position, week in enumerate(backtest.get("weeks", []))]
    return result


def shapley_pair(both: np.ndarray, without_a: np.ndarray, without_b: np.ndarray, neither: np.ndarray) -> tuple:
    """What each of two factors added, crediting each the average of switching it off first and last.

    The two shares always add up to `both - neither`, whether the factors add up, saturate or feed each other: with 10 units
    on a plain day, 15 with the promotion alone, 13 with the event alone and 18 with both, the promotion added 5 and the event 3.
    """
    return ((both - without_a) + (without_b - neither)) / 2, ((both - without_b) + (without_a - neither)) / 2


def events_in_window(origin: date, horizon: int = schema.HORIZON) -> list:
    """Calendar events dated inside the forecast window, plus Tet when it starts within three weeks after it."""
    found = []
    for year in {origin.year, (origin + timedelta(days=horizon + 21)).year}:
        if not vn_calendar.TABLE_FIRST_YEAR <= year <= vn_calendar.TABLE_LAST_YEAR:
            continue
        for name, day in vn_calendar.event_dates(year).items():
            offset = (day - origin).days
            if name == "tet_eve":
                continue
            if 0 <= offset < horizon or (name == "tet" and horizon <= offset <= horizon + 21):
                found.append({"id": name, "date": day.isoformat(), "days_from_origin": offset})
    return sorted(found, key=lambda item: item["days_from_origin"])


class Engine:
    def __init__(self, predictor: Predictor, config: EngineConfig = EngineConfig(), model_version: str = "v2"):
        self.predictor = predictor
        self.config = config
        self.model_version = model_version

    # ------------------------------------------------------------------ preparation
    def _supported(self, as_of: date) -> bool:
        origin, last = as_of + timedelta(days=1), as_of + timedelta(days=schema.HORIZON)
        return vn_calendar.SUPPORTED_FIRST <= origin and last <= vn_calendar.SUPPORTED_LAST

    def _prepare(self, variant, as_of: date, min_days: int, groups: dict | None = None) -> dict:
        """Validate one variant; returns {"result": ...} when it cannot be forecast, else {"batch": ..., "warnings": ...}."""
        history = variant.history
        if not history:
            return {"result": {"variant_id": variant.variant_id, "status": "INSUFFICIENT_DATA", "series_days": 0, "reason": "SHORT_HISTORY"}}
        for step, day in enumerate(history):
            if day.date != as_of - timedelta(days=len(history) - 1 - step):
                return {"result": {"variant_id": variant.variant_id, "status": "INVALID_HISTORY",
                                   "message": "history dates must be consecutive and end on as_of"}}
        for step, day in enumerate(variant.plan):
            if day.date != as_of + timedelta(days=1 + step):
                return {"result": {"variant_id": variant.variant_id, "status": "INVALID_HISTORY",
                                   "message": "plan dates must start the day after as_of"}}
        if len(history) < max(MIN_HISTORY_DAYS, min_days):
            return {"result": {"variant_id": variant.variant_id, "status": "INSUFFICIENT_DATA", "series_days": len(history), "reason": "SHORT_HISTORY"}}
        recent = history[-28:]
        if sum(_clean(day) for day in recent) < self.config.min_clean_28:
            return {"result": {"variant_id": variant.variant_id, "status": "INSUFFICIENT_DATA", "series_days": len(history), "reason": "CENSORED_HISTORY"}}
        warnings = []
        plan = []
        for day in variant.plan:
            row = _plan_row(day)
            if row["discount"] > MAX_TRAINED_DISCOUNT:
                row["discount"] = MAX_TRAINED_DISCOUNT
                if "PROMOTION_DEPTH_CLIPPED" not in warnings:
                    warnings.append("PROMOTION_DEPTH_CLIPPED")
            plan.append(row)
        rows = [_history_row(day) for day in history]
        group = (groups or {}).get(variant.group_id) if variant.group_id else None
        batch = batch_from_payload(as_of, variant.category, schema.CATEGORY_SECTORS.get(variant.category), rows, plan, variant.age_days,
                                   group)
        return {"batch": batch, "plan": plan, "warnings": warnings, "history": history, "variant": variant, "group": group}

    # ------------------------------------------------------------------ backtest
    def _backtest(self, prepared: list, as_of: date) -> list:
        """Per prepared variant: the model, mean_28 and the simple methods compared on up to six past 7-day windows.

        Each method is summed over the same days of a window, the ones that ended in stock (`days` of them, at least
        MIN_SCORED_DAYS), and compared with what sold on those days."""
        collected = [{"as_of": [], "days": [], "actual": [], "model": [], "baseline": [], "served_model": [], "served_fallback": [],
                      **{name: [] for name in SIMPLE_METHODS}} for _ in prepared]
        for step in range(1, self.config.backtest_windows + 1):
            members = []
            for index, item in enumerate(prepared):
                history = item["history"]
                cut = len(history) - BACKTEST_STEP * step
                if cut < MIN_HISTORY_DAYS:
                    continue
                window = history[cut:cut + BACKTEST_STEP]
                scored = np.array([day.stockout is False for day in window], dtype=float)
                if scored.sum() < MIN_SCORED_DAYS:
                    continue
                # The horizon after the cut: the days already lived as they really were, then the plan; past four windows the
                # lived days alone fill it.
                future = ([_history_as_plan(day) for day in history[cut:]] + list(item["plan"]))[:schema.HORIZON]
                rows = [_history_row(day) for day in history[:cut]]
                category = item["variant"].category
                batch = batch_from_payload(history[cut - 1].date, category, schema.CATEGORY_SECTORS.get(category), rows, future,
                                           item["variant"].age_days, item["group"])
                sold = sum(day.units_sold for day, counted in zip(window, scored) if counted)
                members.append((index, batch, sold, history[cut - 1].date, scored))
            if not members:
                continue
            stacked = stack_batches([member[1] for member in members])
            mask = np.stack([member[4] for member in members])  # [members, 7]: 1 on the days scored
            features, base = compute_features(stacked)
            head = features[:, :BACKTEST_STEP].reshape(len(members) * BACKTEST_STEP, -1)
            rates = self.predictor.rates(head, np.repeat(base, BACKTEST_STEP)).reshape(len(members), BACKTEST_STEP)
            daily = rates * stacked.future_open[:, :BACKTEST_STEP]
            rates = history_rates(stacked)
            baseline = rates["mean_28"]
            counted = mask.sum(axis=1)
            open_days = (stacked.future_open[:, :BACKTEST_STEP] * mask).sum(axis=1)
            simple = {"weekday": (weekday_daily(stacked)[:, :BACKTEST_STEP] * mask).sum(axis=1),
                      "ses": rates["ses"] * open_days, "croston": rates["croston_sba"] * open_days}
            for position, (index, _, actual, cut_day, _) in enumerate(members):
                collected[index]["as_of"].append(cut_day)
                collected[index]["days"].append(int(counted[position]))
                collected[index]["actual"].append(actual)
                collected[index]["model"].append(float((daily[position, :BACKTEST_STEP] * mask[position]).sum()))
                collected[index]["baseline"].append(float(baseline[position] * counted[position]))
                past = prepared[index]["variant"].backtest_corrections
                if past is not None:
                    # The forecast as it would have been served then: the corrections of that time, never today's.
                    entry = next((item for item in past if item.as_of == cut_day), None)
                    scale = entry.calibration_scale if entry is not None and entry.calibration_scale is not None else 1.0
                    multipliers = day_multipliers(cut_day + timedelta(days=1), stacked.future_discount[position, :BACKTEST_STEP],
                                                  entry.adjustments if entry is not None else None, base=daily[position, :BACKTEST_STEP])
                    collected[index]["served_model"].append(float((daily[position, :BACKTEST_STEP] * multipliers * mask[position]).sum()) * scale)
                    collected[index]["served_fallback"].append(float(baseline[position] * counted[position]) * scale)
                for name in SIMPLE_METHODS:
                    collected[index][name].append(float(simple[name][position]))
        results = []
        for slot, item in zip(prepared, collected):
            result = {"count": len(item["actual"]), "actual": float(sum(item["actual"])),
                      "model": _metrics(item["actual"], item["model"]), "mean_28": _metrics(item["actual"], item["baseline"]),
                      **{name: _metrics(item["actual"], item[name]) for name in SIMPLE_METHODS}}
            # Each scored week, newest first, so the owner can see where each method was off and not only by how much.
            result["weeks"] = [{"as_of": item["as_of"][week].isoformat(), "days": item["days"][week], "actual": float(item["actual"][week]),
                                "model": item["model"][week], "mean_28": item["baseline"][week],
                                **{name: item[name][week] for name in SIMPLE_METHODS}}
                               for week in range(len(item["actual"]))]
            if slot["variant"].backtest_corrections is not None:
                # Both ways the product could be served; `run` keeps the one its forecast takes.
                result["_served"] = {"MODEL": _metrics(item["actual"], item["served_model"]),
                                     "FALLBACK": _metrics(item["actual"], item["served_fallback"])}
                result["_served_weeks"] = {"MODEL": item["served_model"], "FALLBACK": item["served_fallback"]}
            results.append(result)
        return results

    # ------------------------------------------------------------------ explanations
    def _drivers(self, batch: SeriesBatch, features: np.ndarray, daily: np.ndarray, origin: date, adjustments: list) -> list:
        """What moved each forecast, as served with the shop's own factors (`adjustments`, one per series or None).

        A promotion inside an event phase is moved by both at once, and switching one off first or last gives it a different
        share. Each is credited the average of the two orders (its Shapley value), so the shares add up to what the two did
        together; `overlap_days` counts the promotion days the event also moved, where the split is the model's estimate.
        Promotion is measured on the first 14 days (the replenishment horizon); events and closures on all 28.
        `price` is what the list price features moved: the forecast against the same one made as if the price had never
        changed (a recent change, or a planned one), on the first 14 days like promotion. It is not part of the split.
        """
        skus, horizon = batch.skus, schema.HORIZON
        _, baseline = compute_features(batch)
        flat_baseline = np.repeat(baseline, horizon)

        def counterfactual(matrix: np.ndarray, future_open: np.ndarray) -> np.ndarray:
            rates = self.predictor.rates(matrix.reshape(skus * horizon, -1), flat_baseline)
            return rates.reshape(skus, horizon) * future_open

        names = {name: position for position, name in enumerate(schema.FEATURE_NAMES)}

        def without_events_of(matrix: np.ndarray) -> np.ndarray:
            stripped = matrix.copy()
            for name in schema.EVENT_COLUMNS:
                stripped[:, :, names[name]] = np.nan
            stripped[:, :, names["is_public_holiday"]] = 0
            return counterfactual(stripped, batch.future_open)

        zeros = np.zeros_like(batch.future_discount)

        def served(units: np.ndarray, row: int, discounts: np.ndarray, with_events: bool) -> np.ndarray:
            return units[row] * day_multipliers(origin, discounts[row], adjustments[row], with_events, base=units[row])

        without_events = without_events_of(features)
        promo_active = (batch.future_discount > 0).any(axis=1)
        closed = ~batch.future_open.all(axis=1)
        without_promo = neither = without_open = None
        if promo_active.any():
            promo_off, _ = compute_features(SeriesBatch(**{**batch.__dict__, "future_discount": zeros}))
            without_promo, neither = counterfactual(promo_off, batch.future_open), without_events_of(promo_off)
        if closed.any():
            without_open = self.predictor.daily(SeriesBatch(**{**batch.__dict__, "future_open": np.ones_like(batch.future_open)}))[1]
        priced = price_moved(features)
        without_price = None
        if priced.any():
            unknown = {"regular_price": np.full_like(batch.regular_price, np.nan),
                       "future_regular_price": np.full_like(batch.future_regular_price, np.nan)}
            unpriced, _ = compute_features(SeriesBatch(**{**batch.__dict__, **unknown}))
            without_price = counterfactual(unpriced, batch.future_open)
        results = []
        for row in range(skus):
            drivers = []
            full = served(daily, row, batch.future_discount, True)
            no_events = served(without_events, row, batch.future_discount, False)
            total14, total28 = full[:14].sum(), full.sum()
            event_share = full - no_events
            if promo_active[row]:
                no_promo = served(without_promo, row, zeros, True)
                no_both = served(neither, row, zeros, False)
                promo_share, event_share = shapley_pair(full, no_promo, no_events, no_both)
                promoted = batch.future_discount[row] > 0
                moved = np.abs(full - no_events) >= DRIVER_MIN_EFFECT * np.maximum(full, 1e-9)
                overlap = promoted & moved
                rest14 = total14 - promo_share[:14].sum()
                if rest14 > 0:
                    drivers.append({"key": "promotion", "effect": float(promo_share[:14].sum() / rest14), "max_discount": float(batch.future_discount[row].max()),
                                    "days_in_14": int(promoted[:14].sum()), "overlap_days": int(overlap[:14].sum())})
            rest28 = total28 - event_share.sum()
            if rest28 > 0:
                effect = float(event_share.sum() / rest28)
                if abs(effect) >= DRIVER_MIN_EFFECT:
                    driver = {"key": "events", "effect": effect}
                    if promo_active[row]:
                        driver["overlap_days"] = int(overlap.sum())
                    drivers.append(driver)
            if closed[row] and without_open[row].sum() > 0:
                drivers.append({"key": "closure", "effect": float(total28 / without_open[row].sum() - 1)})
            if priced[row]:
                unchanged14 = served(without_price, row, batch.future_discount, True)[:14].sum()
                if unchanged14 > 0 and abs(total14 / unchanged14 - 1) >= DRIVER_MIN_EFFECT:
                    driver = {"key": "price", "effect": float(total14 / unchanged14 - 1)}
                    change = last_price_change(batch.regular_price[row], batch.future_regular_price[row], origin)
                    if change:
                        driver.update(change)
                    drivers.append(driver)
            results.append(sorted(drivers, key=lambda item: -abs(item["effect"])))
        return results

    # ------------------------------------------------------------------ confidence
    def _confidence(self, quantiles: dict | None, total14: float, backtest: dict) -> str | None:
        if not quantiles:
            return None
        width = (quantiles["d14"]["p90"] - quantiles["d14"]["p10"]) / max(total14, 1e-9)
        high, medium = self.config.confidence_cuts
        level = "HIGH" if width <= high else "MEDIUM" if width <= medium else "LOW"
        return level

    # ------------------------------------------------------------------ price response
    def price_response(self, request) -> dict:
        """Expected units over the period starting at plan index 1 for each discount applied to every day of it.

        The model gives the shape (how much sales change with the discount); when the series is too thin for the model
        to be trusted on its own, its relative change is applied to the mean_28 level instead.
        """
        as_of, horizon = request.as_of, schema.HORIZON
        head = {"request_id": request.request_id, "as_of": as_of.isoformat(), "api_version": "v2",
                "model_version": self.model_version, "days": request.days}
        if not self._supported(as_of):
            return {**head, "status": "UNAVAILABLE", "reason": "CALENDAR_UNSUPPORTED"}
        prepared = self._prepare(request.variant, as_of, 28, group_lookup(request.groups))
        if "result" in prepared:
            outcome = prepared["result"]
            return {**head, "status": "UNAVAILABLE", "reason": outcome.get("reason") or "INVALID_HISTORY"}
        batch, history = prepared["batch"], prepared["history"]
        start = 1
        end = min(start + request.days, horizon)
        beyond = start + request.days - end  # days after the 28-day plan reuse its last day, like next_day_forecast
        by_price = bool(request.list_prices)
        variants = []
        if by_price:
            current = current_price(batch)
            if current is None:
                return {**head, "status": "UNAVAILABLE", "reason": "PRICE_UNKNOWN"}
            levels = sorted(set(request.list_prices) | {current})
            low, high = current * (1 - MAX_TRAINED_PRICE_STEP), current * (1 + MAX_TRAINED_PRICE_STEP)
            applied = [min(max(level, low), high) for level in levels]
            for price in applied:
                planned = batch.future_regular_price.copy()
                planned[:, start:] = price  # a lasting change: it holds past the period too
                variants.append(replace(batch, future_regular_price=planned))
            zero = levels.index(current)
            clipped = levels[0] < low or levels[-1] > high
            moved = np.abs(np.array(applied) / current - 1) > 1e-9
        else:
            levels = sorted(set(request.discounts) | {0.0})
            applied = [min(level, MAX_TRAINED_DISCOUNT) for level in levels]
            for rate in applied:
                discount = batch.future_discount.copy()
                discount[:, start:end] = rate
                variants.append(replace(batch, future_discount=discount))
            zero = levels.index(0.0)
            clipped = max(levels) > MAX_TRAINED_DISCOUNT
            moved = np.array(applied) > 0
        stacked = stack_batches(variants)
        _, daily = self.predictor.daily(stacked)
        # The shop's corrections follow each discount: a promotion factor only lifts the days the discount is deep enough.
        origin = as_of + timedelta(days=1)
        daily = daily * np.stack([day_multipliers(origin, stacked.future_discount[row], request.variant.adjustments, base=daily[row])
                                  for row in range(stacked.skus)])
        model_total = daily[:, start:end].sum(axis=1) + daily[:, horizon - 1] * beyond
        # The shop's promotion factor is one number measured on its own promotions (mostly 15-25% off); below 1 it can put a
        # shallow discount under keeping the price. A deeper discount never sells less: it takes at least what a shallower
        # one (or none) does, so where the shop's promotions did not lift sales a light discount reads as adding nothing.
        # A higher list price, likewise, never sells more than a lower one.
        model_total = np.minimum.accumulate(model_total) if by_price else np.maximum.accumulate(model_total)
        reference = history_rates(stack_batches([batch]))["mean_28"][0]
        open_days = batch.future_open[0, start:end].sum() + batch.future_open[0, horizon - 1] * beyond
        clean56 = sum(_clean(day) for day in history[-56:])
        reason = "MODEL"
        if clean56 < self.config.min_clean_56:
            reason = "FEW_CLEAN_DAYS"
        elif self.config.sparse_rate is not None and reference < self.config.sparse_rate:
            reason = "LOW_VOLUME"
        ratio = model_total / model_total[zero] if model_total[zero] > 0 else np.ones_like(model_total)
        units = model_total if reason == "MODEL" else float(reference * open_days) * ratio
        eventful = moved | bool((~batch.future_open[0, start:end]).any())
        bands = np.zeros((len(levels), 2))
        if self.predictor.calibration is not None:
            matrix = self.predictor.calibration.quantiles(request.days, units, eventful)
            lows, highs = self.predictor.calibration.levels.index(0.10), self.predictor.calibration.levels.index(0.90)
            bands = np.stack([matrix[:, lows], matrix[:, highs]], axis=1)
        return {
            **head, "status": "OK", "model": MODEL_NAME if reason == "MODEL" else FALLBACK_NAME, "selection_reason": reason,
            "clipped": bool(clipped), "series_days": len(history), "warnings": prepared["warnings"],
            "levels": [{"list_price" if by_price else "discount": level, "units": float(units[i]), "uplift": float(ratio[i] - 1),
                        "low": float(bands[i, 0]), "high": float(bands[i, 1])} for i, level in enumerate(levels)],
            **({"current_price": current} if by_price else {}),
        }

    # ------------------------------------------------------------------ main entry
    def run(self, request) -> dict:
        as_of = request.as_of
        scale = request.calibration.scale if request.calibration else 1.0
        supported = self._supported(as_of)
        groups = group_lookup(request.groups)
        slots = [self._prepare(variant, as_of, request.min_series_days, groups) for variant in request.variants]
        prepared = [item for item in slots if "batch" in item]
        results = {}
        for item in slots:
            if "result" in item:
                results[item["result"]["variant_id"]] = item["result"]
        if prepared:
            stacked = stack_batches([item["batch"] for item in prepared])
            backtests = self._backtest(prepared, as_of) if supported else [{"count": 0, "actual": 0.0, "model": None, "mean_28": None, "weeks": [], **{name: None for name in SIMPLE_METHODS}}] * len(prepared)
            if supported:
                features, daily_model = self.predictor.daily(stacked)
            else:
                features, daily_model = None, np.zeros((stacked.skus, schema.HORIZON))
            baseline = history_rates(stacked)["mean_28"]
            daily_fallback = baseline[:, None] * stacked.future_open
            reference, has_reference = weekday_daily(stacked), reference_ready(stacked)
            clean56 = [sum(_clean(day) for day in item["history"][-56:]) for item in prepared]
            reasons = []
            for index, item in enumerate(prepared):
                reason = "MODEL"
                bt = backtests[index]
                if not supported:
                    reason = "CALENDAR_UNSUPPORTED"
                elif clean56[index] < self.config.min_clean_56:
                    reason = "FEW_CLEAN_DAYS"
                elif self.config.sparse_rate is not None and baseline[index] < self.config.sparse_rate:
                    reason = "LOW_VOLUME"
                elif (self.config.gate_ratio is not None and bt["count"] >= self.config.gate_min_windows
                      and bt["model"] and bt["mean_28"] and bt["model"]["wape"] is not None and bt["mean_28"]["wape"]
                      and bt["model"]["wape"] > self.config.gate_ratio * bt["mean_28"]["wape"]):
                    reason = "BACKTEST_WORSE"
                reasons.append(reason)
            use_model = np.array([reason == "MODEL" for reason in reasons])
            # The shop's weekday, promotion and event corrections were measured on the model's forecasts, so only those take them.
            origin = as_of + timedelta(days=1)
            multipliers = np.stack([
                day_multipliers(origin, stacked.future_discount[index], item["variant"].adjustments, base=daily_model[index]) if use_model[index] else np.ones(schema.HORIZON)
                for index, item in enumerate(prepared)])
            chosen = np.where(use_model[:, None], daily_model * multipliers, daily_fallback)
            # A product's own correction applies to whichever forecast it gets; the shop-level one only to model forecasts.
            scales = np.array([
                item["variant"].calibration_scale if item["variant"].calibration_scale is not None else (scale if use_model[index] else 1.0)
                for index, item in enumerate(prepared)])
            summaries = self.predictor.summarize(chosen, stacked, scales)
            drivers = [[] for _ in prepared]
            if supported and use_model.any():
                drivers = self._drivers(stacked, features, daily_model, origin,
                                        [item["variant"].adjustments if use_model[index] else None for index, item in enumerate(prepared)])
            for index, item in enumerate(prepared):
                variant, history, summary, bt = item["variant"], item["history"], summaries[index], backtests[index]
                daily = summary["daily"]
                warnings = list(item["warnings"])
                if reasons[index] != "MODEL" and summary.get("quantiles"):
                    warnings.append("FALLBACK_INTERVALS_APPROXIMATE")
                recent = history[-28:]
                results[variant.variant_id] = {
                    "variant_id": variant.variant_id, "status": "OK", "series_days": len(history),
                    "model": MODEL_NAME if reasons[index] == "MODEL" else FALLBACK_NAME, "selection_reason": reasons[index],
                    "daily": daily, "totals": summary["totals"], "segments": summary["segments"],
                    "quantiles": summary.get("quantiles"), "daily_sigma": summary.get("daily_sigma", 0.0),
                    "next_day_forecast": {"status": "OK", "policy": "next-day-v1", "totals": {
                        "d7": float(sum(daily[1:8])), "d14": float(sum(daily[1:15])),
                        "d28": float(sum(daily[1:28]) + daily[27])}},
                    "confidence": self._confidence(summary.get("quantiles"), summary["totals"]["d14"], bt) if reasons[index] == "MODEL" else "LOW",
                    "backtest": _served_backtest(bt, reasons[index] == "MODEL"),
                    "comparison": [
                        {"model": FALLBACK_NAME, "totals": {f"d{w}": float(daily_fallback[index, :w].sum() * (1.0 if reasons[index] == "MODEL" else scales[index])) for w in WINDOWS},
                         "count": bt["count"], **(bt["mean_28"] or {"mae": None, "wape": None, "bias": None})},
                        {"model": MODEL_NAME, "totals": {f"d{w}": float(sum(daily_model[index, :w] * multipliers[index, :w]) * (scales[index] if reasons[index] == "MODEL" else 1)) for w in WINDOWS},
                         "count": bt["count"], **(bt["model"] or {"mae": None, "wape": None, "bias": None})}],
                    # Not a forecast: the usual sales of each weekday on plain days, so the owner can see what the forecast adds.
                    # Null when too few plain days back it.
                    "reference": {"method": REFERENCE_NAME, "daily": [float(value) for value in reference[index]],
                                  "totals": {f"d{w}": float(reference[index, :w].sum()) for w in WINDOWS}} if has_reference[index] else None,
                    "drivers": drivers[index] if reasons[index] == "MODEL" else [], "events": events_in_window(as_of + timedelta(days=1)),
                    "active_share": sum(day.units_sold > 0 for day in recent) / len(recent),
                    "stockout_share": sum(day.stockout is True for day in recent) / len(recent),
                    "calibration_scale": float(scales[index]),
                    "factor_multipliers": [float(value) for value in multipliers[index]],
                    # The weekday part of each day's multiplier, rescaled for this product so each week keeps its total; null
                    # when no weekday factor applies.
                    "weekday_multipliers": [float(value) for value in weekday_multipliers(origin, schema.HORIZON, item["variant"].adjustments, daily_model[index])]
                    if use_model[index] and item["variant"].adjustments is not None and item["variant"].adjustments.weekday is not None else None,
                    "warnings": warnings,
                }
        return {"request_id": request.request_id, "as_of": as_of.isoformat(), "api_version": "v2",
                "model_version": self.model_version, "dataset_kind": self.predictor.metadata.get("dataset_kind", "synthetic-v3"),
                "feature_schema": schema.schema_hash(), "results": [results[v.variant_id] for v in request.variants]}
