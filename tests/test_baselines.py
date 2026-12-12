import unittest

import numpy as np

import forecast_core
from abcml import features as ft
from abcml.features import builder, schema
from abcml.simulator import SimConfig, generate
from abcml.training import baselines


class HistoryBaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = generate(SimConfig(products=12, variants_per_product=2, days=520, seed=7))
        cls.view = builder.DatasetView(cls.ds)

    def rows(self, sku: int, origin: int) -> list:
        ds = self.ds
        first = int(np.argmax(ds["listed"][sku]))
        start = max(first, origin - schema.HISTORY_DAYS)
        return [{"units_sold": int(ds["units_sold"][sku, t]), "stockout": bool(ds["stockout"][sku, t])}
                for t in range(start, origin)]

    def test_vectorised_methods_match_the_deployed_forecast_core(self):
        rng = np.random.default_rng(0)
        checked = 0
        for _ in range(40):
            sku, origin = int(rng.integers(0, self.ds.shape[0])), int(rng.integers(60, self.ds.shape[1] - 28))
            if self.view.listed_before(origin)[sku] < schema.MIN_HISTORY:
                continue
            rates = baselines.history_rates(self.view.batch(np.array([sku]), origin))
            history = self.rows(sku, origin)
            for method in ("mean_28", "ses", "croston_sba"):
                expected = forecast_core.baseline(history, method, True)
                self.assertAlmostEqual(float(rates[method][0]), expected, places=9, msg=f"{method} sku {sku} origin {origin}")
            self.assertAlmostEqual(float(rates["seasonal_naive_7"][0]),
                                   sum(forecast_core.observed_values(history, True)[-7:]) / 7, places=9)
            checked += 1
        self.assertGreater(checked, 20)

    def test_window_forecasts_cover_every_window(self):
        frame = ft.build(self.ds, 0, stride=14, seed=3)
        totals = baselines.window_forecasts(frame, {0: self.ds})
        count = len(frame) // schema.HORIZON
        for window in (7, 14, 28):
            for method in ("mean_28", "ses", "croston_sba", "seasonal_naive_7"):
                self.assertEqual(totals[window][method].shape, (count,))
                self.assertTrue(np.isfinite(totals[window][method]).all())
        first = 5
        sku, origin = int(frame.meta["sku_index"][first * 28]), int(frame.meta["origin_index"][first * 28])
        expected = baselines.history_rates(self.view.batch(np.array([sku]), origin))["ses"][0]
        self.assertAlmostEqual(float(totals[14]["ses"][first]), float(expected) * 14, places=9)


class CalendarRuleTests(unittest.TestCase):
    def test_recovers_known_multiplicative_factors(self):
        rng = np.random.default_rng(0)
        n = 400_000
        x = np.zeros((n, len(schema.FEATURE_NAMES)), dtype=np.float32)
        index = {name: position for position, name in enumerate(schema.FEATURE_NAMES)}
        x[:, index["weekday"]] = rng.integers(0, 7, n)
        x[:, index["discount"]] = rng.choice([0, 0, 0, 0.15, 0.25], n)
        for column in schema.EVENT_COLUMNS:
            x[:, index[column]] = np.nan
        tet = rng.random(n) < 0.1
        x[tet, index["event_offset_tet"]] = rng.integers(-12, -2, tet.sum())
        weekday_factor = np.array([0.9, 0.9, 1.0, 1.0, 1.2, 1.4, 1.3])
        discount_factor = {0: 1.0, 0.15: 1.5, 0.25: 2.0}
        truth = (weekday_factor[x[:, index["weekday"]].astype(int)]
                 * np.array([discount_factor[round(float(d), 2)] for d in x[:, index["discount"]]])
                 * np.where(tet, 1.8, 1.0))
        baseline = rng.uniform(0.5, 3.0, n)
        y = rng.poisson(baseline * truth)
        rule = baselines.CalendarRule().fit(x, y, baseline)
        rates = rule.rates(x, baseline)
        self.assertLess(abs(rates.sum() / y.sum() - 1), 0.01)
        for mask in (tet, ~tet, x[:, index["discount"]] > 0, x[:, index["weekday"]] == 5):
            self.assertLess(abs(rates[mask].sum() / (baseline * truth)[mask].sum() - 1), 0.03)
        self.assertTrue((rates >= 0).all())


class LevelBaselineTests(unittest.TestCase):
    @staticmethod
    def batch(units, discount=None):
        from datetime import date, timedelta
        from abcml.features.series import batch_from_payload
        as_of = date(2026, 3, 1)
        days = len(units)
        history = [{"date": as_of - timedelta(days=days - 1 - i), "units_sold": value, "stockout": False,
                    "discount": 0.0 if discount is None else discount[i]} for i, value in enumerate(units)]
        plan = [{"date": as_of + timedelta(days=1 + i)} for i in range(schema.HORIZON)]
        return batch_from_payload(as_of, None, None, history, plan)

    def test_demand_class_follows_the_syntetos_boylan_cut_offs(self):
        from abcml.features.level_baselines import CLASSES, demand_class
        cases = {"smooth": [3, 4] * 30, "erratic": [1, 9] * 30, "intermittent": [2, 0, 0] * 20, "lumpy": [1, 0, 0, 9, 0, 0] * 10}
        for expected, units in cases.items():
            self.assertEqual(CLASSES[demand_class(self.batch(units))[0]], expected, expected)

    def test_levels_read_only_plain_days(self):
        from abcml.features.level_baselines import level_rates
        units = [2] * 60
        discount = [0.0] * 60
        for i in range(40, 50):
            units[i], discount[i] = 10, 0.3
        rates = level_rates(self.batch(units, discount))
        for name in ("mean", "ses"):
            self.assertAlmostEqual(rates[name][0], 2.0, places=6)
        self.assertAlmostEqual(rates["croston"][0], 1.9, places=6)


if __name__ == "__main__":
    unittest.main()
