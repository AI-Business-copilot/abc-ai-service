import unittest

import numpy as np

from abcml.training import business


def constant_demand(series=3, days=120, rate=2.0):
    return np.full((series, days), rate)


def windows(series, days, review=7):
    origins = np.arange(0, days - 14, review)
    sku = np.repeat(np.arange(series), len(origins))
    return sku, np.tile(origins, series)


class ReplenishmentTests(unittest.TestCase):
    def run_levels(self, levels, **kwargs):
        demand = constant_demand()
        sku, origin = windows(3, 120)
        targets = {f"s{level}": np.full(len(sku), float(level)) for level in levels}
        return business.simulate(demand, sku, origin, targets, first_day=0, **kwargs)

    def test_larger_targets_buy_more_fill_with_more_inventory(self):
        result = self.run_levels((8, 20, 28, 60))
        fills = [result[f"s{level}"]["fill_rate"] for level in (8, 20, 28, 60)]
        stock = [result[f"s{level}"]["average_inventory"] for level in (8, 20, 28, 60)]
        self.assertEqual(fills, sorted(fills))
        self.assertEqual(stock, sorted(stock))
        self.assertGreater(result["s60"]["fill_rate"], 0.999)
        self.assertLess(result["s8"]["fill_rate"], 0.7)
        self.assertTrue(all(0 <= value <= 1 for value in fills))

    def test_exact_cover_of_the_lead_plus_review_demand_serves_constant_demand(self):
        result = self.run_levels((28,))
        self.assertGreater(result["s28"]["fill_rate"], 0.99)

    def test_empty_days_fall_as_targets_rise(self):
        result = self.run_levels((8, 40))
        self.assertGreater(result["s8"]["empty_day_share"], result["s40"]["empty_day_share"])

    def test_fill_at_inventory_interpolates_inside_the_range_only(self):
        points = [(10.0, 0.80), (20.0, 0.90), (40.0, 0.95)]
        self.assertAlmostEqual(business.fill_at_inventory(points, 15.0), 0.85)
        self.assertIsNone(business.fill_at_inventory(points, 5.0))
        self.assertIsNone(business.fill_at_inventory(points, 50.0))

    def test_compare_against_a_reference_family(self):
        results = {"m@P50": {"fill_rate": 0.9, "average_inventory": 20.0, "empty_day_share": 0.1},
                   "r@z0": {"fill_rate": 0.8, "average_inventory": 10.0, "empty_day_share": 0.2},
                   "r@z1": {"fill_rate": 0.88, "average_inventory": 30.0, "empty_day_share": 0.1}}
        rows = business.compare(results, {"m@P50": "m", "r@z0": "r", "r@z1": "r"}, "m", "r")
        self.assertAlmostEqual(rows["m@P50"]["reference_fill_at_same_inventory"], 0.84)
        self.assertAlmostEqual(rows["m@P50"]["fill_gain"], 0.06)

    def test_policy_targets(self):
        n = 4
        matrix = np.tile(np.arange(7, dtype=float), (n, 1)) + 10
        targets, family = business.policy_targets({"m": np.ones(n)}, {"m": matrix}, np.full(n, 1.0), np.full(n, 2.0),
                                                  np.full(n, 20.0), 14, {0.5: 3, 0.75: 4, 0.9: 5, 0.95: 6})
        self.assertEqual(family["m@P90"], "m")
        np.testing.assert_array_equal(targets["m@P90"], matrix[:, 5])
        self.assertAlmostEqual(float(targets["mean_28@z1.28"][0]), 14 + 1.28 * 2 * np.sqrt(14))
        self.assertAlmostEqual(float(targets["calendar_rule@z0.0"][0]), 20.0)
        self.assertEqual(family["calendar_rule@z0.67"], "calendar_rule")


if __name__ == "__main__":
    unittest.main()
