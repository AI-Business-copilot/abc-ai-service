import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from abcml import features as ft
from abcml import vn_calendar
from abcml.features import schema
from abcml.model.calibration import Calibration, WINDOWS
from abcml.simulator import SimConfig, generate
from abcml.training import baselines, evaluation, evaluate

H = schema.HORIZON


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = generate(SimConfig(products=16, variants_per_product=2, days=700, seed=5))
        cls.frame = ft.build(cls.ds, 0, stride=7, seed=1)
        cls.rates = cls.frame.baseline.astype(float)
        cls.history = baselines.window_forecasts(cls.frame, {0: cls.ds})
        cls.table = evaluation.build_table(cls.frame, {"flat": cls.rates}, cls.history)

    def window_days(self, row: int, window: int) -> list:
        origin = int(self.frame.meta["origin_index"][row * H])
        return [date.fromisoformat(str(self.ds["dates"][origin + step])) for step in range(window)]

    def test_context_masks_follow_the_plan_and_calendar(self):
        for window in (7, 28):
            masks = evaluation.context_masks(self.frame, window)
            count = len(self.frame) // H
            for row in np.random.default_rng(window).choice(count, 60, replace=False):
                origin, sku = int(self.frame.meta["origin_index"][row * H]), int(self.frame.meta["sku_index"][row * H])
                days = self.window_days(row, window)
                promo = bool((self.ds["discount"][sku, origin:origin + window] > 0).any())
                tet_pre = any(-21 <= vn_calendar.event_offset(day, "tet") <= -1 for day in days)
                closed = bool((~self.ds["store_open"][origin:origin + window]).any())
                self.assertEqual(bool(masks["tet_pre"][row]), tet_pre)
                self.assertEqual(bool(masks["closure"][row]), closed)
                self.assertEqual(bool(masks["promo_light"][row] or masks["promo_deep"][row]), promo)
                if masks["plain"][row]:
                    self.assertFalse(promo or tet_pre or closed)
            self.assertTrue(masks["all"].all())
            self.assertGreater(masks["plain"].sum(), 0)
            self.assertGreater(masks["promo_light"].sum() + masks["promo_deep"].sum(), 0)

    def test_series_masks(self):
        masks = evaluation.series_masks(self.frame, 7)
        count = len(self.frame) // H
        self.assertEqual(sum(int(masks[name].sum()) for name in schema.CATEGORY_NAMES), count)
        self.assertEqual(int((masks["fashion"] | masks["cosmetics"]).sum()), count)

    def test_report_counts_and_gain(self):
        groups = lambda window: {"all": np.ones(len(self.table[window]["usable"]), dtype=bool), **evaluation.shift_groups(self.table, window)}
        rep = evaluation.report(self.table, ("mean_28", "flat", "ses"), groups)
        for window in (7, 14, 28):
            entry = rep[str(window)]
            self.assertEqual(entry["all"]["windows"], int(self.table[window]["usable"].sum()))
            self.assertLessEqual(entry["stable"]["windows"] + entry["shifted"]["windows"], entry["all"]["windows"])
            self.assertIsNotNone(entry["all"]["actual"]["ses"]["wape"])
        gains = evaluation.gain_table(rep, "mean_28", reference="mean_28")
        self.assertAlmostEqual(gains["7"]["all"], 0.0)

    def test_interval_report_structure(self):
        usable = {w: self.table[w]["usable"] for w in WINDOWS}
        calibration = Calibration.fit({w: self.table[w]["flat"][usable[w]] for w in WINDOWS},
                                      {w: self.table[w]["actual"][usable[w]] for w in WINDOWS},
                                      {w: self.table[w]["eventful"][usable[w]] for w in WINDOWS})
        groups = lambda window: {"all": np.ones(len(self.table[window]["usable"]), dtype=bool)}
        rep = evaluation.interval_report(calibration, self.table, "flat", groups)
        for window in ("7", "14", "28"):
            entry = rep[window]["all"]
            self.assertTrue(0.6 < entry["p10_p90"] <= 1.0 and entry["p10_p90"] <= entry["p05_p95"] + 1e-9)
            self.assertGreater(entry["width_p10_p90"], 0)
            self.assertGreater(entry["pinball"], 0)

    def test_v1_bridge_on_a_sample(self):
        model_dir = Path("artifacts/run-next-day-42")
        if not (model_dir / "metadata.json").exists():
            self.skipTest("v1 artifact is not available")
        totals, mask = evaluation.v1_forecasts(self.frame, {0: self.ds}, model_dir, sample=40, seed=0)
        self.assertGreater(mask.sum(), 10)
        service = [totals[w]["v1_service"][mask] for w in (7, 14, 28)]
        self.assertTrue((service[0] <= service[1] + 1e-9).all() and (service[1] <= service[2] + 1e-9).all())
        self.assertTrue(np.isnan(totals[7]["v1_service"][~mask]).all())


if __name__ == "__main__":
    unittest.main()
