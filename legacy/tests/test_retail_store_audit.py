import csv
import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

from hm_data import file_hash
from retail_store_audit import (INVENTORY_COLUMNS, SALES_COLUMNS, load_inventory, load_sales,
                                match_inventory, observed_windows, run)


class RetailStoreAuditTests(unittest.TestCase):
    def write_csv(self, path, columns, rows):
        with path.open("w", newline="", encoding="utf-8") as target:
            writer = csv.DictWriter(target, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

    def fixture(self, root):
        sales, inventory = root / "sales.csv", root / "inventory.csv"
        start = date(2025, 1, 1)
        key = {"Store": "s1", "Product No": "p1", "Sales Channel": "offline"}
        sales_rows = []
        for i in range(57):
            if i == 28:
                continue
            sales_rows.append({**key, "Transaction Date": (start + timedelta(days=i)).isoformat(),
                               "Qty Sold": "1.0000", "Is Return": "0", "Number of Transactions": "1"})
        sales_rows.append({**sales_rows[0], "Qty Sold": "2", "Number of Transactions": "2"})
        sales_rows.append({**sales_rows[0], "Qty Sold": "-1", "Is Return": "1"})
        inventory_rows = []
        for a, b, qty in ((0, 35, 2), (36, 36, 0), (37, 56, 2)):
            inventory_rows.append({**key, "Start Date": (start + timedelta(days=a)).isoformat(),
                                   "End Date": (start + timedelta(days=b)).isoformat(), "Qty on hand": qty,
                                   "Store Type": "Retail Storefront", "Product Division": "Apparel"})
        self.write_csv(sales, SALES_COLUMNS, sales_rows)
        self.write_csv(inventory, INVENTORY_COLUMNS, inventory_rows)
        return sales, inventory, start

    def test_dense_windows_skip_day_one_and_require_observed_positive_days(self):
        with tempfile.TemporaryDirectory() as tmp:
            sales, inventory, start = self.fixture(Path(tmp))
            index, _ = load_inventory(inventory)
            positive, matches, summary, _, last = load_sales(sales, index)
            windows = observed_windows(positive, matches, last)
            self.assertEqual(summary["counts"]["duplicate_store_product_channel_day_rows"], 2)
            self.assertEqual(summary["counts"]["return_rows"], 1)
            self.assertEqual(summary["counts"]["rows_with_multiple_transactions"], 1)
            self.assertEqual(summary["dates_without_any_sales_row"], 1)
            self.assertEqual(summary["positive_days_per_pair_distribution"]["28+"], 1)
            self.assertEqual(summary["maximum_consecutive_positive_days_per_pair"], 28)
            self.assertEqual(windows["7"]["observed_positive_only"], 1)
            self.assertEqual(windows["28"]["observed_positive_only"], 1)
            self.assertEqual(windows["7"]["observed_positive_with_positive_inventory"], 1)
            self.assertEqual(windows["14"]["observed_positive_with_positive_inventory"], 0)
            self.assertEqual(windows["28"]["observed_positive_with_positive_inventory"], 0)
            self.assertEqual(windows["28"]["products"], 1)
            self.assertEqual(last, start + timedelta(days=56))

    def test_inventory_boundaries_and_overlaps_remain_ambiguous(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "inventory.csv"
            base = {"Store": "s", "Product No": "p", "Sales Channel": "c", "Store Type": "store",
                    "Product Division": "apparel", "Qty on hand": "1"}
            self.write_csv(path, INVENTORY_COLUMNS, [
                {**base, "Start Date": "2025-01-01", "End Date": "2025-01-03"},
                {**base, "Start Date": "2025-01-03", "End Date": "2025-01-04", "Qty on hand": "0"},
            ])
            index, summary = load_inventory(path)
            key = ("s", "p", "c")
            self.assertEqual(summary["counts"]["overlapping_intervals_inclusive"], 1)
            self.assertEqual(match_inventory(index, key, date(2025, 1, 3), True), "ambiguous")
            self.assertEqual(match_inventory(index, key, date(2025, 1, 3), False), "nonpositive")
            self.assertEqual(match_inventory(index, key, date(2025, 1, 4), False), "missing")
            self.assertEqual(match_inventory(index, ("unknown", "p", "c"), date(2025, 1, 3), True), "missing")

    def test_audit_checks_source_checksum_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sales, inventory, _ = self.fixture(root)
            out = root / "report.json"
            with self.assertRaisesRegex(ValueError, "checksum"):
                run(sales, inventory, out)
            self.assertFalse(out.exists())
            with patch("retail_store_audit.SALES_SHA256", file_hash(sales)), \
                 patch("retail_store_audit.INVENTORY_SHA256", file_hash(inventory)):
                report = run(sales, inventory, out)
                self.assertEqual(json.loads(out.read_text(encoding="utf-8")), report)
                self.assertEqual(report["readiness"]["independent_forecast_evaluation"], "not_ready")
                with self.assertRaises(FileExistsError):
                    run(sales, inventory, out)

    def test_invalid_or_missing_data_is_not_silently_counted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sales, inventory, _ = self.fixture(root)
            index, _ = load_inventory(inventory)
            row = {column: "x" for column in SALES_COLUMNS}
            row.update({"Store": "s", "Product No": "p", "Sales Channel": "c",
                        "Transaction Date": "2025-01-01", "Qty Sold": "NaN",
                        "Is Return": "0", "Number of Transactions": "1"})
            self.write_csv(sales, SALES_COLUMNS, [row])
            with self.assertRaisesRegex(ValueError, "non-finite"):
                load_sales(sales, index)
            row["Qty Sold"] = ""
            self.write_csv(sales, SALES_COLUMNS, [row])
            with self.assertRaisesRegex(ValueError, "missing or extra"):
                load_sales(sales, index)

    def test_changed_input_does_not_produce_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sales, inventory, _ = self.fixture(root)
            out = root / "report.json"
            sales_hash, inventory_hash = file_hash(sales), file_hash(inventory)
            with patch("retail_store_audit.SALES_SHA256", sales_hash), \
                 patch("retail_store_audit.INVENTORY_SHA256", inventory_hash), \
                 patch("retail_store_audit.file_hash", side_effect=[sales_hash, inventory_hash, "changed"]):
                with self.assertRaisesRegex(ValueError, "changed during"):
                    run(sales, inventory, out)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
