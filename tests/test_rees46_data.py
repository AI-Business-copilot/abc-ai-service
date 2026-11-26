import csv
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

from observed_research import load_series, run
from rees46_data import prepare


class Rees46DataTests(unittest.TestCase):
    def make_source(self, root):
        source = root / "events"
        source.mkdir()
        start = date(2019, 1, 1)
        with (source / "events.csv").open("w", newline="", encoding="utf-8") as target:
            writer = csv.writer(target)
            writer.writerow(["event_time", "event_type", "product_id", "category_code", "user_id"])
            for i in range(175):
                if i == 20:
                    continue
                day = (start + timedelta(days=i)).isoformat()
                for hour in range(24):
                    if i == 10 and hour == 23:
                        continue
                    writer.writerow([f"{day} {hour:02}:00:00 UTC", "view", "probe", "", "private"])
                for product in range(8):
                    if i == 5 and product == 1:
                        continue
                    writer.writerow([f"{day} 12:01:00 UTC", "purchase", f"p{product}", "", "private"])
                if i == 1:
                    writer.writerow([f"{day} 12:01:00 UTC", "purchase", "p0", "", "private"])
                writer.writerow([f"{day} 12:00:00 UTC", "view", "labeled", "apparel.glove", "private"])
                writer.writerow([f"{day} 12:01:00 UTC", "purchase", "labeled", "", "private"])
                if i > 99:
                    writer.writerows([[f"{day} 12:02:00 UTC", "purchase", "late", "", "private"]] * 10)
        return source, start

    def test_prepares_train_only_selection_and_marks_incomplete_days_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, start = self.make_source(root)
            data = root / "prepared"
            manifest = prepare(source, data, start + timedelta(days=99),
                               start + timedelta(days=134), start + timedelta(days=174), 8)
            series = load_series(data / "daily.csv", "recorded_purchase_events")
            self.assertEqual(set(series), {("online", f"p{i}") for i in range(8)})
            self.assertEqual(series[("online", "p0")][1][1], 2)
            self.assertEqual(series[("online", "p1")][5][1], 0)
            self.assertIsNone(series[("online", "p0")][10][1])
            self.assertIsNone(series[("online", "p0")][20][1])
            self.assertEqual(manifest["daily_coverage"][10]["hours_with_events"], 23)
            self.assertEqual(manifest["daily_coverage"][20]["events"], 0)
            self.assertNotIn("private", (data / "daily.csv").read_text())
            result = run(data, root / "report", 42)
            self.assertEqual(result["target"], "recorded_purchase_events")
            self.assertTrue(all(row["count"] > 0 for row in result["test"]))
            self.assertEqual(result["evaluation_stride_days"], 1)
            self.assertEqual(next(row["origin_dates"] for row in result["test"]
                                  if row["horizon"] == 28), 13)
            self.assertEqual({p.name for p in (root / "report").iterdir()}, {"report.json"})

    def test_rejects_bad_timestamp_instead_of_filling_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "events"
            source.mkdir()
            with (source / "events.csv").open("w", newline="", encoding="utf-8") as target:
                writer = csv.writer(target)
                writer.writerow(["event_time", "event_type", "product_id", "category_code"])
                writer.writerow(["2019-01-01 25:00:00 UTC", "purchase", "p0", ""])
            with self.assertRaisesRegex(ValueError, "invalid UTC event timestamp"):
                prepare(source, root / "prepared", date(2019, 3, 1), date(2019, 4, 1),
                        date(2019, 5, 1), 8)
            self.assertFalse((root / "prepared").exists())

    def test_stratified_selection_excludes_future_only_products(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, start = self.make_source(root)
            data = root / "prepared"
            manifest = prepare(source, data, start + timedelta(days=99),
                               start + timedelta(days=134), start + timedelta(days=174), 6,
                               "stratified")
            with (data / "strata.csv").open(newline="", encoding="utf-8") as source:
                strata = list(csv.DictReader(source))
            self.assertEqual(len(strata), 6)
            self.assertEqual({row["stratum"] for row in strata}, {"low", "medium", "high"})
            self.assertNotIn("late", {row["series_id"] for row in strata})
            self.assertEqual(manifest["sampling"]["online"]["selected_by_stratum"],
                             {"low": 2, "medium": 2, "high": 2})

    def test_rejects_mismatched_target_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "daily.csv"
            path.write_text("channel,article_id,date,transaction_lines\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "schema"):
                load_series(path, "recorded_purchase_events")

    def test_excludes_previous_products_before_sampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, start = self.make_source(root)
            dates = (start + timedelta(days=99), start + timedelta(days=134), start + timedelta(days=174))
            seen = root / "seen"
            prepare(source, seen, *dates, 2)
            holdout = root / "holdout"
            manifest = prepare(source, holdout, *dates, 3, "stratified", (seen,))
            previous = {key[1] for key in load_series(seen / "daily.csv", "recorded_purchase_events")}
            selected = {key[1] for key in load_series(holdout / "daily.csv", "recorded_purchase_events")}
            self.assertFalse(previous & selected)
            self.assertEqual(manifest["excluded_products"], len(previous))


if __name__ == "__main__":
    unittest.main()
