import csv
import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

from hm_data import file_hash
from retail_store_audit import INVENTORY_COLUMNS, SALES_COLUMNS, load_inventory
from mendeley_training_data import build_windows, day_observation, load_sales, write_dataset


class MendeleyTrainingDataTests(unittest.TestCase):
    def write_csv(self, path, columns, rows):
        with path.open("w", newline="", encoding="utf-8") as target:
            writer = csv.DictWriter(target, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

    def fixture(self, root, days=180):
        sales, inventory = root / "sales.csv", root / "inventory.csv"
        start = date(2025, 1, 1)
        active = {"Store": "s1", "Sales Channel": "offline"}
        sales_rows = []
        for offset in range(days):
            day = start + timedelta(days=offset)
            sales_rows.append({
                **active, "Product No": "p2", "Transaction Date": day.isoformat(),
                "Qty Sold": "2", "Is Return": "0", "Number of Transactions": "1",
            })
        for offset in (30, 90, 150):
            day = start + timedelta(days=offset)
            sales_rows.append({
                **active, "Product No": "p1", "Transaction Date": day.isoformat(),
                "Qty Sold": "3", "Is Return": "0", "Number of Transactions": "1",
            })
        sales_rows.append({
            **active, "Product No": "p1", "Transaction Date": (start + timedelta(days=90)).isoformat(),
            "Qty Sold": "2", "Is Return": "0", "Number of Transactions": "1",
        })
        sales_rows.append({
            **active, "Product No": "p1", "Transaction Date": (start + timedelta(days=90)).isoformat(),
            "Qty Sold": "-1", "Is Return": "1", "Number of Transactions": "1",
        })
        self.write_csv(sales, SALES_COLUMNS, sales_rows)

        inventory_rows = []
        for product in ("p1", "p2"):
            inventory_rows.append({
                **active, "Product No": product, "Start Date": start.isoformat(),
                "End Date": (start + timedelta(days=days - 1)).isoformat(),
                "Qty on hand": "10", "Store Type": "Retail Storefront",
                "Product Division": "Junior Apparel",
            })
        self.write_csv(inventory, INVENTORY_COLUMNS, inventory_rows)
        return sales, inventory, start

    def test_only_active_store_days_with_unique_positive_stock_can_be_used_as_assumed_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sales, inventory_path, start = self.fixture(root)
            inventory, _ = load_inventory(inventory_path)
            key = ("s1", "p1", "offline")
            gross, row_days, _, active_days, *_ = load_sales(sales)
            value, state = day_observation(key, start + timedelta(days=1), gross, row_days, active_days, inventory, True)
            self.assertEqual((value, state), (0, "ASSUMED_ZERO"))
            value, state = day_observation(key, start - timedelta(days=1), gross, row_days, active_days, inventory, True)
            self.assertIsNone(value)
            self.assertEqual(state, "INACTIVE_STORE_DAY")
            value, state = day_observation(
                key, start + timedelta(days=179), gross, row_days, active_days, inventory, True)
            self.assertEqual((value, state), (0, "ASSUMED_ZERO"))
            value, state = day_observation(
                key, start + timedelta(days=179), gross, row_days, active_days, inventory, False)
            self.assertEqual((value, state), (None, "INVENTORY_MISSING"))

    def test_inventory_endpoint_and_unknown_inventory_states_are_not_assumed_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sales, inventory_path, start = self.fixture(root)
            end = start + timedelta(days=179)
            inventory_rows = [
                {"Store": "s1", "Product No": "p1", "Sales Channel": "offline",
                 "Start Date": start.isoformat(), "End Date": end.isoformat(),
                 "Qty on hand": "10", "Store Type": "Retail Storefront",
                 "Product Division": "Junior Apparel"},
                {"Store": "s1", "Product No": "p1", "Sales Channel": "offline",
                 "Start Date": (start + timedelta(days=10)).isoformat(), "End Date": end.isoformat(),
                 "Qty on hand": "8", "Store Type": "Retail Storefront",
                 "Product Division": "Junior Apparel"},
                {"Store": "s1", "Product No": "p2", "Sales Channel": "offline",
                 "Start Date": start.isoformat(), "End Date": end.isoformat(),
                 "Qty on hand": "0", "Store Type": "Retail Storefront",
                 "Product Division": "Junior Apparel"},
            ]
            self.write_csv(inventory_path, INVENTORY_COLUMNS, inventory_rows)
            inventory, _ = load_inventory(inventory_path)
            gross, row_days, _, active_days, *_ = load_sales(sales)
            p1, p2 = ("s1", "p1", "offline"), ("s1", "p2", "offline")
            _, state = day_observation(
                p1, start + timedelta(days=30), gross, row_days, active_days, inventory, True)
            self.assertEqual(state, "INVENTORY_AMBIGUOUS")
            _, state = day_observation(
                p2, start + timedelta(days=1), gross, row_days, active_days, inventory, True)
            self.assertEqual(state, "INVENTORY_NONPOSITIVE")
            _, state = day_observation(
                ("s1", "missing", "offline"), start + timedelta(days=1),
                gross, row_days, active_days, inventory, True)
            self.assertEqual(state, "INVENTORY_MISSING")
            _, inclusive = day_observation(
                p1, end, gross, row_days, active_days, inventory, True)
            _, exclusive = day_observation(
                p1, end, gross, row_days, active_days, inventory, False)
            self.assertEqual(inclusive, "INVENTORY_AMBIGUOUS")
            self.assertEqual(exclusive, "INVENTORY_MISSING")

    def test_windows_preserve_assumed_zeros_returns_and_chronological_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            sales, inventory, _ = self.fixture(Path(tmp))
            sales_hash, inventory_hash = file_hash(sales), file_hash(inventory)
            with patch("mendeley_training_data.SALES_SHA256", sales_hash), \
                 patch("mendeley_training_data.INVENTORY_SHA256", inventory_hash):
                windows, report = build_windows(sales, inventory, "inclusive")
            p1 = [row for row in windows if row["product_no"] == "p1"]
            self.assertTrue(p1)
            self.assertTrue(all(row["assumed_zero_history_days"] > 0 for row in p1))
            self.assertTrue(all(row["assumed_zero_target_days"] > 0 for row in p1))
            self.assertEqual(report["sales_rows"]["return_rows_excluded_from_target"], 1)
            self.assertGreater(report["accepted_windows_by_split"]["train"], 0)
            self.assertGreater(report["accepted_windows_by_split"]["validation"], 0)
            self.assertGreater(report["accepted_windows_by_split"]["test"], 0)
            self.assertEqual(
                report["window_counts_by_split"]["validation"]["accepted"],
                report["accepted_windows_by_split"]["validation"],
            )
            self.assertEqual(report["readiness"]["training_status"], "not_started")
            self.assertFalse(report["readiness"]["independent_source_evaluation"])
            self.assertGreater(report["nonzero_28_day_targets_by_split"]["train"]["count"], 0)
            duplicate_day_window = next(row for row in p1 if row["origin"] == "2025-03-04")
            self.assertEqual(duplicate_day_window["target_days_15_28"], 5)

    def test_write_dataset_checks_source_hash_and_refuses_to_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sales, inventory, _ = self.fixture(root)
            out = root / "dataset"
            sales_hash, inventory_hash = file_hash(sales), file_hash(inventory)
            with patch("mendeley_training_data.SALES_SHA256", sales_hash), \
                 patch("mendeley_training_data.INVENTORY_SHA256", inventory_hash):
                report = write_dataset(sales, inventory, out, "inclusive")
                self.assertEqual(json.loads((out / "report.json").read_text(encoding="utf-8")), report)
                self.assertTrue((out / "windows.csv").is_file())
                with self.assertRaises(FileExistsError):
                    write_dataset(sales, inventory, out, "inclusive")


if __name__ == "__main__":
    unittest.main()
