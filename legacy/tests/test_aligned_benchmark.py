import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np

from aligned_benchmark import features, run, score, select, training_arrays, windows
from hm_data import file_hash


class AlignedBenchmarkTests(unittest.TestCase):
    def rows(self, count=100):
        first = date(2025, 1, 1)
        return [(first + timedelta(days=i), i, False) for i in range(count)]

    def test_training_targets_use_shifted_segments_without_crossing_cutoff(self):
        rows = self.rows()
        key = ("test", "sku")
        candidates, _ = windows({key: rows}, rows[60][0], rows[88][0], 1, True, True)
        self.assertEqual(len(candidates), 1)
        self.assertEqual(len(candidates[0][2]), 60)
        x, y = training_arrays(candidates * 20, True)
        self.assertEqual(y["operational"][0][0], sum(range(60, 67)))
        self.assertEqual(y["next_day"][0][0], sum(range(61, 68)))
        self.assertEqual(y["next_day"][2][0], sum(range(75, 89)))
        changed = rows[:89] + [(day, 999, stock) for day, _, stock in rows[89:]]
        after, _ = windows({key: changed}, rows[60][0], rows[88][0], 1, True, True)
        xx, yy = training_arrays(after * 20, True)
        np.testing.assert_array_equal(x, xx)
        for policy in y:
            for before, after in zip(y[policy], yy[policy]):
                np.testing.assert_array_equal(before, after)

    def test_stock_guard_unknown_history_and_missing_targets(self):
        key = ("test", "sku")
        rows = self.rows()
        rows[10] = (rows[10][0], 10, None)
        candidates, _ = windows({key: rows}, rows[60][0], rows[60][0], 1, True, False)
        self.assertEqual(len(candidates[0][2]), 49)
        rows[59] = (rows[59][0], 59, None)
        candidates, counts = windows({key: rows}, rows[60][0], rows[60][0], 1, True, False)
        self.assertFalse(candidates)
        self.assertEqual(counts["unusable_recent_stock"], 1)
        observed = [(day, value, None) for day, value, _ in rows]
        candidates, _ = windows({key: observed}, rows[60][0], rows[60][0], 1, False, False)
        self.assertEqual(len(candidates), 1)
        self.assertTrue(all(row["stockout"] is None for row in candidates[0][2]))

    def test_target_support_and_next_day_skip_first_day(self):
        key = ("test", "sku")
        rows = self.rows()
        rows[60] = (rows[60][0], 60, True)
        candidates, _ = windows({key: rows}, rows[60][0], rows[60][0], 1, True, False)
        result = score(candidates, rows[88][0], {}, {key: "x"}, True)
        self.assertFalse(any(row["policy"] == "operational" and row["group"] == "all" for row in result))
        next_day = next(row for row in result if row["policy"] == "next_day"
                        and row["horizon"] == 7 and row["group"] == "all" and row["method"] == "mean_28")
        self.assertEqual(next_day["count"], 1)
        self.assertAlmostEqual(next_day["mae"], abs(sum(range(61, 68)) - 7 * sum(range(32, 60)) / 28))

    def test_imputation_does_not_invent_observed_inventory(self):
        history = [{"units_sold": 1, "stockout": False} for _ in range(28)]
        history[-1] = {"units_sold": 0, "stockout": True}
        simulated = features(history, True)
        observed = features([{"units_sold": row["units_sold"], "stockout": None}
                             for row in history], False)
        self.assertGreater(simulated[0], observed[0])

    def test_service_selector_is_past_only_and_compared_on_same_windows(self):
        key = ("test", "sku")
        rows = self.rows()
        candidates, _ = windows({key: rows}, rows[60][0], rows[60][0], 1, True, False)
        choices = {"mean_28": {"count": 2, "wape": 1.0}, "ses": {"count": 2, "wape": 0.1},
                   "croston_sba": {"count": 2, "wape": 0.7}, "lightgbm": {"count": 2, "wape": 0.6}}

        def fake_predict(method, models, history, impute):
            self.assertEqual(method, "ses")
            self.assertEqual(len(history), 60)
            self.assertEqual(history[-1]["units_sold"], 59)
            return [1, 2, 3] if models == "current" else [10, 20, 30]

        with patch("aligned_benchmark.rolling_backtest", return_value=choices) as backtest, \
             patch("aligned_benchmark.predict_method", side_effect=fake_predict):
            result = score(candidates, rows[88][0], {}, {key: "x"}, True, ("current", "next", True))
        self.assertEqual(backtest.call_args.args[0][-1]["units_sold"], 59)
        for policy, expected in (("operational", abs(sum(range(60, 67)) - 1)),
                                 ("next_day", abs(sum(range(61, 68)) - 10))):
            selector = next(row for row in result if row["policy"] == policy and row["horizon"] == 7
                            and row["group"] == "all" and row["method"] == "service_selector")
            mean = next(row for row in result if row["policy"] == policy and row["horizon"] == 7
                        and row["group"] == "all" and row["method"] == "mean_28")
            self.assertEqual(selector["mae"], expected)
            self.assertEqual(selector["selected_methods"], {"ses": 1})
            self.assertEqual(selector["count"], mean["count"])
        with self.assertRaisesRegex(ValueError, "known simulated inventory"):
            score(candidates, rows[88][0], {}, {key: "x"}, False, ("current", "next", True))

    def test_selection_rejects_missing_and_mismatched_support(self):
        rows = []
        for policy in ("operational", "next_day"):
            for horizon in (7, 14, 28):
                for method, wape in (("linear", 0.3), ("log", 0.2)):
                    rows.append({"policy": policy, "horizon": horizon, "group": "all",
                                 "method": method, "wape": wape, "count": 10,
                                 "series": 5, "origin_dates": 2})
        self.assertEqual(select(rows, ("linear", "log"))["method"], "log")
        self.assertEqual(select(rows[:-1], ("linear", "log"))["status"], "insufficient_support")
        rows[-1]["count"] = 9
        with self.assertRaisesRegex(ValueError, "support differs"):
            select(rows, ("linear", "log"))

    def test_test_products_cannot_change_training_or_validation(self):
        first = date(2020, 1, 1)

        def inputs(test_value, manifest):
            splits, groups = {}, {}
            for split in ("train", "validation", "test"):
                splits[split] = {}
                for i in range(5):
                    key = ("source", f"{split}-{i}")
                    groups[key] = "test"
                    splits[split][key] = [
                        (first + timedelta(days=j), (j % 5 + 1) * (test_value if split == "test" else 1), None)
                        for j in range(180)
                    ]
            return manifest, {}, groups, splits, {}

        def simulated(*args, **kwargs):
            start = date(2025, 1, 1)
            return {"variants": [{"variant_id": str(i), "scenario": "test", "days": [
                {"date": (start + timedelta(days=j)).isoformat(), "units_sold": j % 3 + 1, "stockout": False}
                for j in range(168)]} for i in range(5)]}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("manifest.json", "daily.csv", "strata.csv", "profiles.json"):
                (root / name).write_text(name, encoding="utf-8")
            manifest = {
                "target": "recorded_purchase_events", "normalized_sha256": file_hash(root / "daily.csv"),
                "strata_sha256": file_hash(root / "strata.csv"),
                "train_end": (first + timedelta(days=99)).isoformat(),
                "validation_end": (first + timedelta(days=139)).isoformat(),
                "test_end": (first + timedelta(days=179)).isoformat(),
            }
            with patch("aligned_benchmark.load_transfer_inputs",
                       side_effect=[inputs(1, manifest), inputs(20, manifest)]), \
                 patch("aligned_benchmark.generate", side_effect=simulated), \
                 patch("aligned_benchmark.generate_sparse_stress", side_effect=simulated):
                before = run(root, root / "profiles.json", root / "before.json", 42, 5, 5, 168)
                after = run(root, root / "profiles.json", root / "after.json", 42, 5, 5, 168)
            for domain in ("observed", "simulated"):
                self.assertEqual(before["results"][domain]["fit"], after["results"][domain]["fit"])
                self.assertEqual(before["results"][domain]["validation"], after["results"][domain]["validation"])
                self.assertEqual(before["results"][domain]["selection"], after["results"][domain]["selection"])
            self.assertNotEqual(before["results"]["observed"]["test"], after["results"]["observed"]["test"])


if __name__ == "__main__":
    unittest.main()
