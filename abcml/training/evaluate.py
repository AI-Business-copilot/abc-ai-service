"""Metrics on daily rows and on 7/14/28-day windows."""

import numpy as np

from abcml.features import schema
from abcml.features.builder import EVAL_WINDOWS, FeatureFrame
from abcml.simulator import diagnostics

HORIZON = schema.HORIZON
_DISCOUNT = schema.FEATURE_NAMES.index("discount")
_MEAN_28 = schema.FEATURE_NAMES.index("mean_28")


def poisson_deviance(y: np.ndarray, rate: np.ndarray) -> float:
    """Mean Poisson deviance per row."""
    rate = np.maximum(rate, 1e-9)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / rate), 0.0)
    return float(np.mean(2 * (term - (y - rate))))


def window_table(frame: FeatureFrame, rates: np.ndarray) -> dict:
    """Per (series, origin) window arrays for each window length, from daily rates [rows]."""
    count = len(frame) // HORIZON
    if count * HORIZON != len(frame):
        raise ValueError("frame must contain complete 28-day windows")

    def grid(values: np.ndarray) -> np.ndarray:
        return values.reshape(count, HORIZON)

    is_open, listed, stockout = (grid(frame.meta[name]) for name in ("target_open", "target_listed", "target_stockout"))
    origin = grid(frame.meta["origin_index"])
    if not (origin == origin[:, :1]).all():
        raise ValueError("rows of a window must share one origin")
    rate = grid(rates) * is_open
    actual, expected, discount = grid(frame.y), grid(frame.eval_only["oracle_rate"]), grid(frame.X[:, _DISCOUNT])
    mean_28 = grid(frame.X[:, _MEAN_28])[:, 0]
    baseline = grid(frame.baseline)[:, 0]
    table = {}
    for window in EVAL_WINDOWS:
        cut = slice(0, window)
        table[window] = {
            "actual": actual[:, cut].sum(axis=1), "expected": expected[:, cut].sum(axis=1),
            "model": rate[:, cut].sum(axis=1), "mean_28": mean_28 * window, "baseline_only": baseline * window,
            "usable": listed[:, cut].all(axis=1) & ~stockout[:, cut].any(axis=1) & ~np.isnan(mean_28),
            "shift": grid(frame.eval_only[f"oracle_shift_{window}"])[:, 0],
            "eventful": (discount[:, cut] > 0).any(axis=1) | (~is_open[:, cut]).any(axis=1),
            "world": grid(frame.meta["world_id"])[:, 0], "sku": grid(frame.meta["sku_index"])[:, 0], "origin": origin[:, 0],
        }
    return table


def _wape(forecast: np.ndarray, actual: np.ndarray) -> float | None:
    total = actual.sum()
    return float(np.abs(forecast - actual).sum() / total) if total > 0 else None


def _bias(forecast: np.ndarray, actual: np.ndarray) -> float | None:
    total = actual.sum()
    return float((forecast - actual).sum() / total) if total > 0 else None


def window_report(table: dict, methods: tuple = ("mean_28", "baseline_only", "model")) -> dict:
    """WAPE and bias per window length and group; the group is defined by the oracle factor shift."""
    report = {}
    for window, data in table.items():
        groups = {
            "all": np.ones_like(data["usable"]), "stable": data["shift"] < diagnostics.STABLE_SHIFT,
            "shifted": data["shift"] >= diagnostics.SHIFTED_SHIFT,
        }
        report[str(window)] = {}
        for name, mask in groups.items():
            use = data["usable"] & mask
            entry = {"windows": int(use.sum())}
            for target in ("actual", "expected"):
                entry[target] = {method: {"wape": _wape(data[method][use], data[target][use]),
                                          "bias": _bias(data[method][use], data[target][use])} for method in methods}
            report[str(window)][name] = entry
    return report


def gain(report: dict, window: int, group: str, target: str = "actual", method: str = "model",
         reference: str = "mean_28") -> float | None:
    entry = report[str(window)][group][target]
    base, value = entry[reference]["wape"], entry[method]["wape"]
    return None if not base or value is None else 1 - value / base
