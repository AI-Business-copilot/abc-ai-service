"""Shared forecasting and backtesting logic used by the service and research."""

import math

import numpy as np

from features import MIN_HISTORY, feature_vector, observed_values

HORIZONS = (7, 14, 28)
METHODS = ("mean_28", "ses", "croston_sba", "lightgbm")


def baseline(history: list[dict], method: str, impute: bool) -> float:
    values = observed_values(history, impute)
    if method == "mean_28":
        return sum(values[-28:]) / 28
    if method == "ses":
        level = sum(values[: min(7, len(values))]) / min(7, len(values))
        for value in values:
            level = 0.3 * value + 0.7 * level
        return level
    if method == "croston_sba":
        size = interval = None
        gap = 1
        for value in values:
            if value > 0:
                size = value if size is None else size + 0.1 * (value - size)
                interval = gap if interval is None else interval + 0.1 * (gap - interval)
                gap = 1
            else:
                gap += 1
        return 0.0 if size is None else 0.95 * size / interval
    raise ValueError(f"unknown baseline {method}")


def predict(models: list, history: list[dict], impute: bool) -> list[float]:
    features = np.asarray([feature_vector(history, impute)], dtype=float)
    segments = [float(model.predict(features, num_threads=1)[0]) for model in models]
    if not all(math.isfinite(value) for value in segments):
        raise ValueError("model returned a non-finite forecast")
    segments = [max(0.0, value) for value in segments]
    return [segments[0], segments[0] + segments[1], sum(segments)]


def predict_method(method: str, models: list, history: list[dict], impute: bool) -> list[float]:
    if method == "lightgbm":
        return predict(models, history, impute)
    rate = baseline(history, method, impute)
    return [rate * horizon for horizon in HORIZONS]


def compare_methods(models: list, history: list[dict], impute: bool) -> dict:
    return {method: predict_method(method, models, history, impute) for method in METHODS}


def rolling_backtest(history: list[dict], models: list, impute: bool) -> dict:
    """Compare all methods on the same fully observed seven-day windows."""
    pairs = {method: [] for method in METHODS}
    for offset in range(1, 5):
        cut = len(history) - 7 * offset
        if cut < MIN_HISTORY:
            break
        future = history[cut:cut + 7]
        if (any(row.get("stockout") is None for row in history[:cut])
                or any(row.get("stockout") is not False for row in future)):
            continue
        actual = sum(row["units_sold"] for row in future)
        for method, forecast in compare_methods(models, history[:cut], impute).items():
            pairs[method].append((actual, forecast[0]))
    return {method: metrics(values) for method, values in pairs.items()}


def select_method(scores: dict) -> str:
    """Require two windows and a 10% improvement over the mean before switching."""
    baseline_score = scores["mean_28"]
    if baseline_score["count"] < 2 or baseline_score["wape"] is None:
        return "mean_28"
    best = "mean_28"
    best_wape = baseline_score["wape"]
    for method in METHODS[1:]:
        score = scores[method]["wape"]
        if score is not None and score < baseline_score["wape"] * 0.9 and score < best_wape:
            best, best_wape = method, score
    return best


def metrics(pairs: list[tuple[float, float]]) -> dict:
    if not pairs:
        return {"count": 0, "mae": None, "wape": None, "bias": None}
    actual = sum(a for a, _ in pairs)
    absolute = sum(abs(p - a) for a, p in pairs)
    signed = sum(p - a for a, p in pairs)
    return {
        "count": len(pairs),
        "mae": absolute / len(pairs),
        "wape": absolute / actual if actual > 0 else None,
        "bias": signed / actual if actual > 0 else None,
    }
