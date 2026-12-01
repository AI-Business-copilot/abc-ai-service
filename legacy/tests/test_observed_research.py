import csv
import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

from hm_data import file_hash, prepare
from observed_research import describe, evaluate, load_series, run, windows


class ObservedResearchTests(unittest.TestCase):
    def make_source(self, root):
        articles = root / "articles.csv"
        transactions = root / "transactions.csv"
        with articles.open("w", newline="", encoding="utf-8") as target:
            writer = csv.writer(target)
            writer.writerow(["article_id", "product_group_name"])
            writer.writerows([["a", "Garment Upper body"], ["b", "Garment Lower body"],
                              ["c", "Garment Upper body"],
                              ["late", "Garment Upper body"], ["cosmetic", "Cosmetic"]])
        start = date(2020, 1, 1)
        with transactions.open("w", newline="", encoding="utf-8") as target:
            writer = csv.writer(target)
            writer.writerow(["t_dat", "customer_id", "article_id", "price", "sales_channel_id"])
            for i in range(120):
                day = (start + timedelta(days=i)).isoformat()
                for channel in ("1", "2"):
                    if channel == "1" and i == 10:
                        continue
                    writer.writerow([day, "private", "a", "1", channel])
                    if i % 2 == 0:
                        writer.writerow([day, "private", "b", "1", channel])
                    if i % 3 == 0:
                        writer.writerow([day, "private", "c", "1", channel])
                    if i > 69:
                        writer.writerows([[day, "private", "late", "1", channel]] * 4)
                    writer.writerow([day, "private", "cosmetic", "1", channel])
        return transactions, articles, start

    def test_preparation_uses_only_training_for_selection_and_marks_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            transactions, articles, start = self.make_source(root)
            out = root / "prepared"
            manifest = prepare(transactions, articles, out, start + timedelta(days=69),
                               start + timedelta(days=94), start + timedelta(days=119), 1)
            series = load_series(out / "daily.csv")
            self.assertEqual(set(series), {("1", "a"), ("2", "a")})
            self.assertIsNone(series[("1", "a")][10][1])
            self.assertEqual(series[("2", "a")][10][1], 1)
            self.assertEqual(manifest["channel_days_without_transactions"]["1"], 1)
            self.assertNotIn("private", (out / "daily.csv").read_text())

    def test_stratified_selection_covers_train_based_groups_per_channel(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            transactions, articles, start = self.make_source(root)
            out = root / "prepared"
            manifest = prepare(transactions, articles, out, start + timedelta(days=69),
                               start + timedelta(days=94), start + timedelta(days=119), 3,
                               "stratified")
            with (out / "strata.csv").open(newline="", encoding="utf-8") as source:
                strata = list(csv.DictReader(source))
            for channel in ("1", "2"):
                groups = {r["series_id"]: r["stratum"] for r in strata if r["channel"] == channel}
                self.assertEqual(groups, {"a": "high", "b": "medium", "c": "low"})
                self.assertEqual(manifest["sampling"][channel]["selected_by_stratum"],
                                 {"low": 1, "medium": 1, "high": 1})

    def test_exclusion_removes_products_from_both_channels_and_checks_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            transactions, articles, start = self.make_source(root)
            dates = (start + timedelta(days=69), start + timedelta(days=94), start + timedelta(days=119))
            seen = root / "seen"
            prepare(transactions, articles, seen, *dates, 1)
            holdout = root / "holdout"
            manifest = prepare(transactions, articles, holdout, *dates, 1, "top", (seen,))
            self.assertEqual(set(load_series(holdout / "daily.csv")), {("1", "b"), ("2", "b")})
            self.assertEqual(manifest["excluded_products"], 1)
            self.assertEqual(manifest["exclusion_sources"][0]["daily_sha256"], file_hash(seen / "daily.csv"))
            with (seen / "daily.csv").open("a", encoding="utf-8") as output:
                output.write("tampered")
            with self.assertRaisesRegex(ValueError, "checksum"):
                prepare(transactions, articles, root / "bad", *dates, 1, "top", (seen,))

    def test_windows_do_not_cross_training_cutoff_or_use_unknown_history(self):
        start = date(2020, 1, 1)
        rows = [(start + timedelta(days=i), 1) for i in range(110)]
        train_end = start + timedelta(days=70)
        before = windows({("1", "a"): rows}, date.min, train_end, training=True)
        self.assertTrue(before)
        self.assertTrue(all(future[-1][0] <= train_end for _, _, _, future in before))
        changed = [(day, value if day <= train_end else 999) for day, value in rows]
        self.assertEqual(before, windows({("1", "a"): changed}, date.min, train_end, training=True))
        rows[28] = (rows[28][0], None)
        after = windows({("1", "a"): rows}, date.min, train_end, training=True)
        self.assertLess(len(after), len(before))

    def test_evaluation_uses_only_complete_horizons_inside_split(self):
        start = date(2020, 1, 1)
        history = [{"units_sold": 1, "stockout": None} for _ in range(28)]
        future = [(start + timedelta(days=i), 1) for i in range(28)]

        class Model:
            def predict(self, x, num_threads):
                return [7] * len(x)

        result = evaluate([(("1", "a"), start, history, future)],
                          [Model(), Model(), Model()], start + timedelta(days=13))
        self.assertEqual({row["horizon"] for row in result}, {7, 14})
        self.assertTrue(all(row["count"] == 1 for row in result))
        self.assertTrue(all(row["wape"] == 0 for row in result if row["method"] != "croston_sba"))
        self.assertTrue(all(abs(row["wape"] - 0.05) < 1e-10
                            for row in result if row["method"] == "croston_sba"))

    def test_sensitivity_filters_on_history_not_future_and_reports_zero_counts(self):
        start = date(2020, 1, 1)
        history = [{"units_sold": 1, "stockout": None} for _ in range(28)]
        zero_history = [dict(row) for row in history]
        zero_history[0]["units_sold"] = 0
        future = [(start + timedelta(days=i), 0) for i in range(28)]

        class Model:
            def predict(self, x, num_threads):
                return [7] * len(x)

        candidates = [(("1", "a"), start, history, future),
                      (("1", "b"), start, zero_history, future)]
        result = evaluate(candidates, [Model(), Model(), Model()],
                          start + timedelta(days=27), ("1",), True)
        self.assertTrue(all(row["count"] == 1 for row in result))
        self.assertTrue(all(row["wape"] is None for row in result))

    def test_describe_distinguishes_unknown_and_zero_days(self):
        start = date(2020, 1, 1)
        rows = [(start, 1), (start + timedelta(days=1), 0),
                (start + timedelta(days=2), None), (start + timedelta(days=3), 2)]
        result = describe({("1", "a"): rows}, start, start + timedelta(days=3))
        self.assertEqual((result["known_days"], result["unknown_days"], result["zero_days"]), (3, 1, 1))
        self.assertEqual(result["median_first_to_last_positive_day_span"], 4)

    def test_rejects_modified_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            transactions, articles, start = self.make_source(root)
            data = root / "prepared"
            prepare(transactions, articles, data, start + timedelta(days=69),
                    start + timedelta(days=94), start + timedelta(days=119), 1)
            with (data / "daily.csv").open("a", encoding="utf-8") as target:
                target.write("tampered")
            with self.assertRaisesRegex(ValueError, "checksum"):
                run(data, root / "report", 42)
            self.assertFalse((root / "report").exists())

    def test_runs_separate_channel_benchmarks_without_production_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            data.mkdir()
            start = date(2020, 1, 1)
            daily = data / "daily.csv"
            with daily.open("w", newline="", encoding="utf-8") as target:
                writer = csv.writer(target)
                writer.writerow(["channel", "article_id", "date", "transaction_lines"])
                for channel in ("1", "2"):
                    for article in range(8):
                        for i in range(180):
                            writer.writerow([channel, article, (start + timedelta(days=i)).isoformat(),
                                             (i + article) % 4])
            manifest = {
                "target": "recorded_transaction_lines",
                "normalized_sha256": file_hash(daily),
                "train_end": (start + timedelta(days=99)).isoformat(),
                "validation_end": (start + timedelta(days=139)).isoformat(),
                "test_end": (start + timedelta(days=179)).isoformat(),
                "limitations": [],
                "missing_and_zero_policy": "test fixture",
            }
            strata = data / "strata.csv"
            with strata.open("w", newline="", encoding="utf-8") as target:
                writer = csv.writer(target)
                writer.writerow(["channel", "series_id", "stratum"])
                for channel in ("1", "2"):
                    for article in range(8):
                        writer.writerow([channel, article, ("low", "medium", "high")[article % 3]])
            manifest["strata_sha256"] = file_hash(strata)
            (data / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            out = root / "report"
            result = run(data, out, 42)
            self.assertEqual(set(result["train_windows_by_channel"]), {"1", "2"})
            self.assertEqual(len(result["test"]), 30)
            self.assertTrue(all(item["count"] > 0 for item in result["test"]))
            self.assertEqual({row["stratum"] for row in result["test_by_stratum"]},
                             {"low", "medium", "high"})
            self.assertEqual({p.name for p in out.iterdir()}, {"report.json"})
            with strata.open("a", encoding="utf-8") as target:
                target.write("tampered")
            with self.assertRaisesRegex(ValueError, "strata.csv does not match"):
                run(data, root / "report2", 42)


if __name__ == "__main__":
    unittest.main()
