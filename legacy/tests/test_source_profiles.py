import csv
import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

from hm_data import file_hash
from proxy_synthetic import generate
from source_profiles import describe_window, extract


class SourceProfilesTests(unittest.TestCase):
    def test_extract_never_reads_future_or_shares_products_across_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            daily = data / "daily.csv"
            start = date(2020, 1, 1)

            def write(future_value):
                with daily.open("w", newline="", encoding="utf-8") as target:
                    writer = csv.writer(target)
                    writer.writerow(["channel", "article_id", "date", "transaction_lines"])
                    for channel in ("1", "2"):
                        for product in range(30):
                            for i in range(84):
                                writer.writerow([channel, product, (start + timedelta(days=i)).isoformat(),
                                                 i % 3 + 1 if i < 56 else future_value])
                manifest = {
                    "dataset": "test", "target": "recorded_transaction_lines",
                    "normalized_sha256": file_hash(daily),
                    "train_end": (start + timedelta(days=55)).isoformat(),
                }
                (data / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            write(1)
            before = extract(data)
            write(999)
            after = extract(data)
            self.assertEqual(before["profiles"], after["profiles"])
            self.assertEqual(before["version"], 3)
            groups = [{row["product_hash"] for row in samples}
                      for samples in before["profiles"].values()]
            self.assertTrue(all(groups))
            self.assertTrue(all(not groups[i] & groups[j] for i in range(3) for j in range(i)))
            for samples in before["profiles"].values():
                self.assertTrue(all(row["window_end"] <= before["source_train_end"] for row in samples))
                self.assertTrue(all(abs(sum(row["weekday_factors"]) - 7) < 1e-8 for row in samples))
                self.assertTrue(all(0 <= row["active_day_rate"] <= 1 for row in samples))
                self.assertTrue(all(row["coefficient_of_variation"] >= 0 for row in samples))

    def test_profile_metrics_keep_zero_runs_and_undefined_growth_explicit(self):
        start = date(2020, 1, 1)
        window = [(start + timedelta(days=index), 0 if index < 14 else 2)
                  for index in range(28)]
        profile = describe_window(window)
        self.assertEqual(profile["active_day_rate"], 0.5)
        self.assertEqual(profile["max_zero_run_days"], 14)
        self.assertIsNone(profile["second_half_to_first_half_ratio"])
        self.assertAlmostEqual(profile["zero_to_active_probability"], 1 / 14)
        self.assertEqual(profile["active_to_zero_probability"], 0)
        self.assertEqual(profile["positive_day_coefficient_of_variation"], 0)
        self.assertAlmostEqual(sum(profile["weekday_factors"]), 7)

    def test_generated_ledger_is_reproducible_and_preserves_source_split(self):
        profiles = {
            "source_target": "recorded_purchase_events",
            "profiles": {split: [{"product_hash": split, "weekday_factors": [1] * 7}]
                         for split in ("train", "validation", "test")},
        }
        data = generate(profiles, "validation", 3, 8, 70, date(2025, 1, 1))
        self.assertEqual(data, generate(profiles, "validation", 3, 8, 70, date(2025, 1, 1)))
        for variant in data["variants"]:
            self.assertEqual(variant["source_product_hash"], "validation")
            self.assertEqual(variant["category"], "cosmetics")
            stock = variant["opening_stock"]
            for row in variant["days"]:
                stock += row["received_qty"] - row["units_sold"]
                self.assertEqual(stock, row["stock_end_of_day"])
                self.assertGreaterEqual(stock, 0)
                self.assertEqual(row["units_sold"] + row["lost_demand"], row["latent_demand"])
                self.assertEqual(row["stockout"], stock == 0)

    def test_rejects_invalid_profiles(self):
        profiles = {"source_target": "recorded_purchase_events",
                    "profiles": {"train": [{"product_hash": "x", "weekday_factors": [2] * 7}]}}
        with self.assertRaisesRegex(ValueError, "mean 1"):
            generate(profiles, "train", 1, 1, 28, date(2025, 1, 1))


if __name__ == "__main__":
    unittest.main()
