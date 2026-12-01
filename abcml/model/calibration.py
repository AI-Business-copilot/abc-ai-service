"""Distribution-free prediction intervals for window totals (numpy only; used by the service)."""

import numpy as np

LEVELS = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
MIN_PER_BIN = 400
MAX_BINS = 16
MIN_STRATUM = 600
FLOOR = 1e-3
RATIO_FLOOR = 0.05
STRATA = ("plain", "eventful")
WINDOWS = (7, 14, 28)


def is_eventful(discount: np.ndarray, store_open: np.ndarray) -> np.ndarray:
    """Windows with a planned promotion or a closed day; both are known at forecast time. Inputs [n, days]."""
    return (discount > 0).any(axis=1) | (~store_open).any(axis=1)


def _fit_table(predicted: np.ndarray, actual: np.ndarray, rng: np.random.Generator) -> dict:
    # Totals are integers; quantiles of the raw counts sit on atoms and the closed interval over-covers.
    # Spreading each count uniformly over +-0.5 makes the distribution continuous.
    actual = actual + rng.uniform(-0.5, 0.5, len(actual))
    order = np.argsort(predicted, kind="stable")
    predicted, actual = predicted[order], actual[order]
    bins = max(1, min(MAX_BINS, len(predicted) // MIN_PER_BIN))
    centers, quantiles = [], []
    for part_p, part_y in zip(np.array_split(predicted, bins), np.array_split(actual, bins)):
        center = float(np.median(part_p))
        # Quantiles of the ratio remove the spread of predictions inside a bin, which would otherwise widen the interval.
        ratio = part_y / np.maximum(part_p, RATIO_FLOOR)
        centers.append(center)
        quantiles.append(center * np.quantile(ratio, LEVELS))
    quantiles = np.maximum.accumulate(np.array(quantiles), axis=0)  # nondecreasing across bins
    centers = np.maximum.accumulate(np.array(centers) + 1e-9 * np.arange(len(centers)))
    return {"centers": centers.tolist(), "quantiles": quantiles.tolist()}


class Calibration:
    """Conditional quantiles of the realised window total given the predicted total."""

    def __init__(self, tables: dict, levels: tuple = LEVELS):
        self.tables = tables
        self.levels = tuple(levels)

    @classmethod
    def fit(cls, predicted: dict, actual: dict, eventful: dict, seed: int = 0) -> "Calibration":
        """Each argument maps window length to an array over windows (uncensored windows only)."""
        rng = np.random.default_rng(seed)
        tables = {}
        for window in WINDOWS:
            p, y, flag = (np.asarray(values[window]) for values in (predicted, actual, eventful))
            overall = _fit_table(p, y, rng)
            tables[str(window)] = {
                "plain": _fit_table(p[~flag], y[~flag], rng) if (~flag).sum() >= MIN_STRATUM else overall,
                "eventful": _fit_table(p[flag], y[flag], rng) if flag.sum() >= MIN_STRATUM else overall,
            }
        return cls(tables)

    def quantiles(self, window: int, predicted: np.ndarray, eventful: np.ndarray) -> np.ndarray:
        """Array [n, len(levels)] of window-total quantiles."""
        predicted = np.asarray(predicted, dtype=float)
        result = np.zeros((len(predicted), len(self.levels)))
        for name, mask in (("plain", ~np.asarray(eventful)), ("eventful", np.asarray(eventful))):
            if not mask.any():
                continue
            table = self.tables[str(window)][name]
            centers, quant = np.array(table["centers"]), np.maximum(np.array(table["quantiles"]), 0)
            x = np.log(np.maximum(predicted[mask], FLOOR))
            xs = np.log(np.maximum(centers, FLOOR))
            for index in range(len(self.levels)):
                # Interpolating log(1 + q) against log(prediction) keeps the quantile monotone in the prediction.
                values = np.expm1(np.interp(x, xs, np.log1p(quant[:, index])))
                # Outside the fitted range scale proportionally so the quantile stays monotone in the prediction.
                below, above = predicted[mask] < centers[0], predicted[mask] > centers[-1]
                values = np.where(below, quant[0, index] * predicted[mask] / max(centers[0], FLOOR), values)
                values = np.where(above, quant[-1, index] * predicted[mask] / centers[-1], values)
                result[mask, index] = values
        return np.maximum.accumulate(np.maximum(result, 0), axis=1)

    def to_json(self) -> dict:
        return {"levels": list(self.levels), "tables": self.tables}

    @classmethod
    def from_json(cls, data: dict) -> "Calibration":
        return cls(data["tables"], tuple(data["levels"]))
