"""Forecast from a SeriesBatch with a trained booster; depends only on numpy and lightgbm."""

import numpy as np

from abcml.features import schema
from abcml.features.compute import compute_features
from abcml.features.series import SeriesBatch
from abcml.model.calibration import Calibration, WINDOWS, is_eventful

Z_80 = 1.2816  # P90 of the standard normal; used for the daily sigma approximation
SEGMENTS = {"days_1_7": (0, 7), "days_8_14": (7, 14), "days_15_28": (14, 28)}


class Predictor:
    def __init__(self, booster, *, offset: bool, calibration: Calibration | None = None, metadata: dict | None = None):
        self.booster = booster
        self.offset = offset
        self.calibration = calibration
        self.metadata = metadata or {}

    def rates(self, matrix: np.ndarray, baseline: np.ndarray) -> np.ndarray:
        """Expected units per day for feature rows [N, F]; baseline [N] is the log offset when the model uses it."""
        raw = self.booster.predict(matrix, raw_score=True)
        rate = np.exp(raw + np.log(baseline)) if self.offset else np.exp(raw)
        return np.maximum(rate, 0.0)

    def forecast(self, batch: SeriesBatch) -> list:
        features, baseline = compute_features(batch)
        skus, horizon = batch.skus, schema.HORIZON
        daily = self.rates(features.reshape(skus * horizon, -1), np.repeat(baseline, horizon))
        daily = daily.reshape(skus, horizon) * batch.future_open
        quantiles = {}
        if self.calibration is not None:
            for window in WINDOWS:
                total = daily[:, :window].sum(axis=1)
                flag = is_eventful(batch.future_discount[:, :window], batch.future_open[:, :window])
                quantiles[window] = self.calibration.quantiles(window, total, flag)
        results = []
        for index in range(skus):
            totals = {f"d{window}": float(daily[index, :window].sum()) for window in WINDOWS}
            entry = {
                "daily": daily[index].tolist(), "totals": totals,
                "segments": {name: float(daily[index, start:end].sum()) for name, (start, end) in SEGMENTS.items()},
            }
            if quantiles:
                levels = self.calibration.levels
                entry["quantiles"] = {f"d{window}": {f"p{int(round(level * 100)):02d}": float(values[index, position])
                                                     for position, level in enumerate(levels)}
                                      for window, values in quantiles.items()}
                spread = entry["quantiles"]["d7"]["p90"] - entry["quantiles"]["d7"]["p10"]
                entry["daily_sigma"] = spread / (2 * Z_80) / np.sqrt(7)
            results.append(entry)
        return results
