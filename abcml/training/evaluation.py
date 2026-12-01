"""Comparison of forecasting methods on windows, by calendar context and series group."""

from pathlib import Path

import numpy as np

from abcml.features import schema
from abcml.features.builder import EVAL_WINDOWS, FeatureFrame
from abcml.model.calibration import LEVELS, Calibration
from abcml.training import evaluate

HORIZON = schema.HORIZON
GIFT_EVENTS = ("valentine", "womens_day_intl", "womens_day_vn", "mothers_day", "teachers_day", "christmas", "trung_thu")
SHOPPING_EVENTS = ("double_9_9", "double_10_10", "singles_day", "double_12_12", "black_friday")
NEW_SKU_DAYS = 90
_INDEX = {name: position for position, name in enumerate(schema.FEATURE_NAMES)}
CONTEXTS = ("all", "plain", "promo_light", "promo_deep", "tet_pre", "tet_post", "gift", "shopping", "school", "closure")


def _first_rows(frame: FeatureFrame, name: str) -> np.ndarray:
    return frame.X[::HORIZON, _INDEX[name]]


def context_masks(frame: FeatureFrame, window: int) -> dict:
    """Window groups defined only from information known at forecast time (plan, calendar, closures)."""
    count = len(frame) // HORIZON
    grid = frame.X.reshape(count, HORIZON, -1)[:, :window]

    def column(name: str) -> np.ndarray:
        return grid[:, :, _INDEX[name]]

    def near(event: str, low: int, high: int) -> np.ndarray:
        offset = column(f"event_offset_{event}")
        return ((offset >= low) & (offset <= high)).any(axis=1)

    discount = column("discount")
    promo = (discount > 0).any(axis=1)
    deep = (discount > 0.15).any(axis=1)
    closure = (~frame.meta["target_open"].reshape(count, HORIZON)[:, :window]).any(axis=1)
    masks = {
        "all": np.ones(count, dtype=bool), "promo_light": promo & ~deep, "promo_deep": deep,
        "tet_pre": near("tet", -21, -1), "tet_post": near("tet", 0, 14),
        "gift": np.any([near(event, -5, 2) for event in GIFT_EVENTS], axis=0),
        "shopping": np.any([near(event, -2, 3) for event in SHOPPING_EVENTS], axis=0),
        "school": near("back_to_school", -14, 5), "closure": closure,
    }
    masks["plain"] = ~(promo | masks["tet_pre"] | masks["tet_post"] | masks["gift"] | masks["shopping"]
                       | masks["school"] | closure)
    return masks


def series_masks(frame: FeatureFrame, window: int) -> dict:
    """Window groups by series properties at the origin and by category."""
    baseline = frame.baseline[::HORIZON]
    masks = {
        "new_sku": _first_rows(frame, "days_listed") < NEW_SKU_DAYS,
        "sparse": _first_rows(frame, "active_share_28") < 0.3,
        "high_volume": baseline * window >= 10,
        "stockout_prone": _first_rows(frame, "stockout_share_28") > 0.10,
        "fashion": _first_rows(frame, "sector_id") == 0, "cosmetics": _first_rows(frame, "sector_id") == 1,
    }
    category = _first_rows(frame, "category_id")
    masks |= {name: category == index for index, name in enumerate(schema.CATEGORY_NAMES)}
    return masks


def build_table(frame: FeatureFrame, model_rates: dict, history_totals: dict | None = None) -> dict:
    """Window arrays with one total per method: models (daily rates), history baselines and anything extra."""
    first = next(iter(model_rates.values()))
    table = evaluate.window_table(frame, first)
    for window in EVAL_WINDOWS:
        table[window].pop("model")
    for name, rates in model_rates.items():
        totals = evaluate.window_table(frame, rates)
        for window in EVAL_WINDOWS:
            table[window][name] = totals[window]["model"]
    for window, methods in (history_totals or {}).items():
        table[window].update(methods)
    return table


def report(table: dict, methods: tuple, groups_for, windows: tuple = EVAL_WINDOWS) -> dict:
    """WAPE and bias per window, group and method; `groups_for(window)` returns {name: mask}."""
    result = {}
    for window in windows:
        data = table[window]
        result[str(window)] = {}
        for name, mask in groups_for(window).items():
            use = data["usable"] & mask
            entry = {"windows": int(use.sum())}
            for target in ("actual", "expected"):
                entry[target] = {
                    method: {"wape": evaluate._wape(data[method][use], data[target][use]),
                             "bias": evaluate._bias(data[method][use], data[target][use])}
                    for method in methods if method in data}
            result[str(window)][name] = entry
    return result


def shift_groups(table: dict, window: int) -> dict:
    shift = table[window]["shift"]
    return {"stable": shift < 0.10, "shifted": shift >= 0.25}


def interval_report(calibration: Calibration, table: dict, model: str, groups_for, windows: tuple = EVAL_WINDOWS) -> dict:
    """Coverage, relative width and scaled pinball loss of the model's intervals."""
    columns = {level: position for position, level in enumerate(LEVELS)}
    result = {}
    for window in windows:
        data = table[window]
        quantiles = calibration.quantiles(window, data[model], data["eventful"])
        result[str(window)] = {}
        for name, mask in groups_for(window).items():
            use = data["usable"] & mask
            if not use.any():
                result[str(window)][name] = {"windows": 0}
                continue
            actual, q = data["actual"][use], quantiles[use]
            inside = (actual >= q[:, columns[0.1]]) & (actual <= q[:, columns[0.9]])
            wide = (actual >= q[:, columns[0.05]]) & (actual <= q[:, columns[0.95]])
            pinball = 0.0
            for level in (0.1, 0.5, 0.9):
                gap = actual - q[:, columns[level]]
                pinball += np.maximum(level * gap, (level - 1) * gap).sum()
            total = max(actual.sum(), 1e-9)
            result[str(window)][name] = {
                "windows": int(use.sum()), "p10_p90": float(inside.mean()), "p05_p95": float(wide.mean()),
                "width_p10_p90": float((q[:, columns[0.9]] - q[:, columns[0.1]]).sum() / total),
                "pinball": float(pinball / 3 / total),
            }
    return result


def gain_table(rep: dict, model: str, reference: str = "mean_28", target: str = "actual") -> dict:
    """1 - WAPE(model) / WAPE(reference) per window and group."""
    result = {}
    for window, groups in rep.items():
        result[window] = {}
        for name, entry in groups.items():
            ref, value = entry[target].get(reference), entry[target].get(model)
            ok = ref and value and ref["wape"] and value["wape"] is not None
            result[window][name] = (1 - value["wape"] / ref["wape"]) if ok else None
    return result


# ----------------------------------------------------------------------------- deployed v1 service


def v1_forecasts(frame: FeatureFrame, datasets: dict, model_dir: Path, sample: int = 6000, seed: int = 0) -> tuple:
    """Run the deployed v1 service logic on a random sample of windows.

    Returns ({window: {"v1_service": totals, "v1_lightgbm": totals}} with NaN where unavailable, sample mask).
    """
    import forecast_core
    from service import load_model

    metadata, models = load_model(model_dir)
    impute = metadata["impute_censored_history"]
    count = len(frame) // HORIZON
    chosen = np.random.default_rng(seed).choice(count, size=min(sample, count), replace=False)
    world = frame.meta["world_id"].reshape(count, -1)[:, 0]
    sku = frame.meta["sku_index"].reshape(count, -1)[:, 0]
    origin = frame.meta["origin_index"].reshape(count, -1)[:, 0]
    totals = {window: {"v1_service": np.full(count, np.nan), "v1_lightgbm": np.full(count, np.nan)} for window in EVAL_WINDOWS}
    mask = np.zeros(count, dtype=bool)
    lengths = {7: 0, 14: 1, 28: 2}
    for position in chosen:
        ds = datasets[int(world[position])]
        s, o = int(sku[position]), int(origin[position])
        first = max(int(np.argmax(ds["listed"][s])), o - schema.HISTORY_DAYS)
        rows = [{"units_sold": int(ds["units_sold"][s, t]), "stockout": bool(ds["stockout"][s, t])} for t in range(first, o)]
        recent = rows[-28:]
        if len(rows) < 28 or sum(row["stockout"] is False for row in recent) < 7:
            continue
        scores = forecast_core.rolling_backtest(rows, models, impute)
        selected = forecast_core.select_method(scores)
        predictions = forecast_core.compare_methods(models, rows, impute)
        mask[position] = True
        for window, index in lengths.items():
            totals[window]["v1_service"][position] = predictions[selected][index]
            totals[window]["v1_lightgbm"][position] = predictions["lightgbm"][index]
    return totals, mask
