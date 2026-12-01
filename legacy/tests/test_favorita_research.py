import csv
import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

from favorita_research import (FAMILIES, arrays, choose_ml, forecast, make_windows, run,
                               score)
from hm_data import file_hash


class FavoritaResearchTests(unittest.TestCase):
    def test_windows_require_exact_history_and_days_2_to_29(self):
        origin = date(2020, 1, 28)
        key = ("1", "BEAUTY")
        values = {origin + timedelta(days=i): float(i + 28) for i in range(-27, 30)}
        del values[origin + timedelta(days=1)]
        windows, counts = make_windows({key: values}, origin, origin + timedelta(days=29), origin)
        self.assertEqual(counts["accepted"], 1)
        self.assertEqual(windows[0][3][0], 30.0)
        self.assertEqual(windows[0][3][-1], 57.0)
        _, labels = arrays(windows * 20)
        self.assertEqual(labels[0][0], sum(range(30, 37)))
        self.assertEqual(labels[1][0], sum(range(37, 44)))
        self.assertEqual(labels[2][0], sum(range(44, 58)))
        del values[origin + timedelta(days=29)]
        windows, counts = make_windows({key: values}, origin, origin + timedelta(days=29), origin)
        self.assertEqual(windows, [])
        self.assertEqual(counts["incomplete_target"], 1)
        values[origin + timedelta(days=29)] = 57.0
        del values[origin]
        _, counts = make_windows({key: values}, origin, origin + timedelta(days=29), origin)
        self.assertEqual(counts["incomplete_history"], 1)
        self.assertEqual(make_windows({key: values}, origin, origin + timedelta(days=28), origin)[0], [])

    def test_baselines_and_metrics_use_same_observed_future(self):
        history = [{"units_sold": float(i % 7), "stockout": None} for i in range(28)]
        windows = [(("1", "BEAUTY"), date(2020, 1, 1), history, [1.0] * 28)]
        predictions = forecast(windows, {})
        self.assertEqual(list(predictions["mean_28"][0]), [21.0, 42.0, 84.0])
        self.assertEqual(list(predictions["seasonal_naive_7"][0]), [21.0, 42.0, 84.0])
        rows = score(windows, predictions)
        row = next(item for item in rows if item["group"] == "all"
                   and item["method"] == "mean_28" and item["horizon"] == 7)
        self.assertEqual(row["mae"], 14.0)
        self.assertEqual(row["count"], 1)
        self.assertEqual(row["positive_target_windows"], 1)

    def test_selection_rejects_missing_or_mismatched_family_support(self):
        rows = []
        for method in ("linear", "log"):
            for family in FAMILIES:
                for horizon in (7, 14, 28):
                    rows.append({"method": method, "group": f"family:{family}", "horizon": horizon,
                                 "wape": 0.1 if method == "log" else 0.2,
                                 "count": 5, "series": 1, "origin_dates": 5})
        self.assertEqual(choose_ml(rows)["method"], "log")
        with self.assertRaisesRegex(ValueError, "all family"):
            choose_ml(rows[:-1])
        rows[-1]["count"] = 4
        with self.assertRaisesRegex(ValueError, "comparable"):
            choose_ml(rows)

    def test_refuses_input_that_does_not_match_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, audit, out = root / "train.csv", root / "audit.json", root / "report.json"
            source.write_text("changed", encoding="utf-8")
            audit.write_text(json.dumps({
                "source_url": "https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data",
                "sales_sha256": "different",
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "does not match"):
                run(source, audit, out)
            self.assertFalse(out.exists())

    def test_test_period_changes_cannot_change_training_or_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, audit = root / "train.csv", root / "audit.json"
            first = date(2019, 12, 1)
            train_end, validation_end, test_end = date(2020, 3, 31), date(2020, 5, 19), date(2020, 7, 7)

            def write_input(test_multiplier):
                with source.open("w", encoding="utf-8", newline="") as target:
                    writer = csv.DictWriter(target, fieldnames=("date", "store_nbr", "family", "sales"))
                    writer.writeheader()
                    for i in range((test_end - first).days + 1):
                        day = first + timedelta(days=i)
                        for family in FAMILIES:
                            value = (i % 7) + 1
                            if day > validation_end:
                                value *= test_multiplier
                            writer.writerow({"date": day.isoformat(), "store_nbr": "1",
                                             "family": family, "sales": value})
                audit.write_text(json.dumps({
                    "source_url": "https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data",
                    "sales_sha256": file_hash(source),
                }), encoding="utf-8")

            with patch("favorita_research.ANCHOR", date(2019, 12, 30)), \
                 patch("favorita_research.TRAIN_END", train_end), \
                 patch("favorita_research.VALIDATION_END", validation_end), \
                 patch("favorita_research.TEST_END", test_end):
                write_input(1)
                original = run(source, audit, root / "one.json")
                write_input(5)
                changed = run(source, audit, root / "two.json")
            self.assertEqual(original["selection"], changed["selection"])
            self.assertEqual(original["validation"], changed["validation"])
            self.assertNotEqual(original["test"], changed["test"])
            self.assertEqual({row["method"] for row in original["test"]},
                             {"mean_28", "seasonal_naive_7", original["selection"]["method"]})


if __name__ == "__main__":
    unittest.main()
