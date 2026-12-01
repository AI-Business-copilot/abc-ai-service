import csv
import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

from feature_experiments import METHOD_ORDER, build_features, choose_on_validation, run
from hm_data import file_hash


class FeatureExperimentTests(unittest.TestCase):
    def test_feature_groups_only_use_prior_28_days(self):
        origin = date(2020, 1, 29)
        history = [{"units_sold": 0, "stockout": None} for _ in range(28)]
        history[-1]["units_sold"] = 4
        history[-8]["units_sold"] = 2
        self.assertEqual(build_features(history, origin, "gap")[-1], 0)
        self.assertEqual(build_features(history, origin, "activity")[-2:], [1 / 7, 1 / 7])
        weekdays = build_features(history, origin, "weekday")[-7:]
        self.assertEqual(weekdays[(origin - timedelta(days=1)).weekday()], 1.5)
        self.assertEqual(sum(weekdays), 1.5)
        empty = [{"units_sold": 0, "stockout": None} for _ in range(28)]
        self.assertEqual(build_features(empty, origin, "gap")[-1], 28)

    def test_selection_uses_validation_only_and_requires_same_windows(self):
        rows = [{"channel": "1", "horizon": 7, "method": method, "count": 10,
                 "origin_dates": 5, "series": 2, "wape": 0.4 if method == "ses" else 0.5}
                for method in METHOD_ORDER]
        self.assertEqual(choose_on_validation(rows)[0]["method"], "ses")
        for row in rows:
            row["wape"] = None
        self.assertIsNone(choose_on_validation(rows)[0]["method"])
        rows[0]["count"] = 9
        with self.assertRaisesRegex(ValueError, "matching windows"):
            choose_on_validation(rows)

    def test_changing_only_test_labels_cannot_change_training_or_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            data.mkdir()
            start = date(2020, 1, 1)
            daily = data / "daily.csv"
            strata = data / "strata.csv"
            with strata.open("w", newline="", encoding="utf-8") as target:
                writer = csv.writer(target)
                writer.writerow(["channel", "series_id", "stratum"])
                for article in range(8):
                    writer.writerow(["online", article, ("low", "medium", "high")[article % 3]])

            def write_daily(test_increment):
                with daily.open("w", newline="", encoding="utf-8") as target:
                    writer = csv.writer(target)
                    writer.writerow(["channel", "product_id", "date", "purchase_events"])
                    for article in range(8):
                        for i in range(180):
                            value = (i + article) % 4 + (test_increment if i >= 140 else 0)
                            writer.writerow(["online", article, (start + timedelta(days=i)).isoformat(), value])
                manifest = {
                    "target": "recorded_purchase_events",
                    "normalized_sha256": file_hash(daily),
                    "strata_sha256": file_hash(strata),
                    "train_end": (start + timedelta(days=99)).isoformat(),
                    "validation_end": (start + timedelta(days=139)).isoformat(),
                    "test_end": (start + timedelta(days=179)).isoformat(),
                    "limitations": [],
                    "missing_and_zero_policy": "test fixture",
                }
                (data / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            write_daily(0)
            before = run(data, root / "first", 42)
            write_daily(100)
            after = run(data, root / "second", 42)
            self.assertEqual(before["train_windows_by_channel"], after["train_windows_by_channel"])
            self.assertEqual(before["validation"], after["validation"])
            self.assertEqual(before["validation_selection"], after["validation_selection"])
            self.assertNotEqual(before["test"], after["test"])
            self.assertEqual({p.name for p in (root / "first").iterdir()}, {"report.json"})


if __name__ == "__main__":
    unittest.main()
