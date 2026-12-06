"""Forecast from a SeriesBatch with a trained booster; depends only on numpy and lightgbm."""

import numpy as np

from abcml.features import schema
from abcml.features.compute import compute_features
from abcml.features.series import SeriesBatch
from abcml.model.calibration import Calibration, WINDOWS, is_eventful

Z_80 = 1.2816  # P90 of the standard normal; used for the daily sigma approximation
SEGMENTS = {"days_1_7": (0, 7), "days_8_14": (7, 14), "days_15_28": (14, 28)}


class Predictor:
    def __init__(self, booster, *, offset: bool, calibration: Calibration | None = None, metadata: dict | None = None,
                 columns: list | None = None):
        self.booster = booster
        self.offset = offset
        self.calibration = calibration
        self.metadata = metadata or {}
        self.columns = columns  # schema column indices the model was trained on; None means all

    @property
    def feature_names(self) -> tuple:
        return schema.FEATURE_NAMES if self.columns is None else tuple(schema.FEATURE_NAMES[i] for i in self.columns)

    def _inputs(self, matrix: np.ndarray) -> np.ndarray:
        return matrix if self.columns is None else matrix[:, self.columns]

    def rates(self, matrix: np.ndarray, baseline: np.ndarray) -> np.ndarray:
        """Expected units per day for feature rows [N, F]; baseline [N] is the log offset when the model uses it."""
        raw = self.booster.predict(self._inputs(matrix), raw_score=True)
        rate = np.exp(raw + np.log(baseline)) if self.offset else np.exp(raw)
        return np.maximum(rate, 0.0)

    def contributions(self, matrix: np.ndarray) -> np.ndarray:
        """TreeSHAP contributions [N, features] on the log scale (the expected value column is dropped)."""
        return self.booster.predict(self._inputs(matrix), pred_contrib=True)[:, :-1]

    def daily(self, batch: SeriesBatch) -> tuple:
        """(features [S, H, F], daily expected units [S, H]) with closed days forced to zero."""
        features, baseline = compute_features(batch)
        skus, horizon = batch.skus, schema.HORIZON
        daily = self.rates(features.reshape(skus * horizon, -1), np.repeat(baseline, horizon))
        return features, daily.reshape(skus, horizon) * batch.future_open

    def summarize(self, daily: np.ndarray, batch: SeriesBatch, scale=1.0) -> list:
        """Totals, segments and calibrated quantiles of daily forecasts; `scale` is a level correction, one for all or one per series."""
        factor = np.asarray(scale, dtype=float)
        daily = daily * (factor[:, None] if factor.ndim else factor)
        quantiles = {}
        if self.calibration is not None:
            for window in WINDOWS:
                total = daily[:, :window].sum(axis=1)
                flag = is_eventful(batch.future_discount[:, :window], batch.future_open[:, :window])
                quantiles[window] = self.calibration.quantiles(window, total, flag)
        results = []
        for index in range(batch.skus):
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

    def forecast(self, batch: SeriesBatch) -> list:
        return self.summarize(self.daily(batch)[1], batch)
