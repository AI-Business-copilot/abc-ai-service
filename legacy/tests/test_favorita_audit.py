import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from favorita_audit import COLUMNS, audit, run
from hm_data import file_hash


class FavoritaAuditTests(unittest.TestCase):
    def write_rows(self, path, rows):
        with path.open("w", encoding="utf-8", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)

    def fixture(self, path):
        base = {"id": "1", "store_nbr": "1", "family": "BEAUTY",
                "sales": "0", "onpromotion": "0"}
        self.write_rows(path, [
            {**base, "date": "2017-01-03"},
            {**base, "date": "2017-01-01", "sales": "1.5", "onpromotion": "2"},
            {**base, "date": "2017-01-01", "sales": "-1"},
            {**base, "date": "2017-01-01", "store_nbr": "2", "family": "OTHER"},
        ])

    def test_audit_distinguishes_explicit_zeros_gaps_and_duplicate_days(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "train.csv"
            self.fixture(source)
            result = audit(source)
            self.assertEqual(result["counts"]["rows"], 4)
            self.assertEqual(result["counts"]["zero_sales_rows"], 2)
            self.assertEqual(result["counts"]["negative_sales_rows"], 1)
            self.assertEqual(result["counts"]["fractional_sales_rows"], 1)
            self.assertEqual(result["counts"]["duplicate_store_family_day_rows"], 1)
            self.assertEqual(result["counts"]["positive_promotion_rows"], 1)
            self.assertEqual(result["dates_without_rows_in_global_span"], 1)
            self.assertEqual(result["missing_store_family_days_within_observed_span"], 1)
            self.assertEqual(result["series_with_gaps_within_observed_span"], 1)
            self.assertEqual(result["families_summary"]["BEAUTY"]["stores"], 1)

    def test_invalid_values_and_missing_fields_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "train.csv"
            row = {"id": "1", "date": "2017-01-01", "store_nbr": "1",
                   "family": "BEAUTY", "sales": "NaN", "onpromotion": "0"}
            self.write_rows(source, [row])
            with self.assertRaisesRegex(ValueError, "non-finite"):
                audit(source)
            row["sales"], row["onpromotion"] = "0", "-1"
            self.write_rows(source, [row])
            with self.assertRaisesRegex(ValueError, "negative"):
                audit(source)
            row["onpromotion"] = ""
            self.write_rows(source, [row])
            with self.assertRaisesRegex(ValueError, "missing or extra"):
                audit(source)

    def test_report_hashes_input_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, out = root / "train.csv", root / "report.json"
            self.fixture(source)
            report = run(source, out)
            self.assertEqual(report["sales_sha256"], file_hash(source))
            self.assertEqual(json.loads(out.read_text(encoding="utf-8")), report)
            with self.assertRaises(FileExistsError):
                run(source, out)

    def test_changed_input_does_not_produce_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, out = root / "train.csv", root / "report.json"
            self.fixture(source)
            with patch("favorita_audit.file_hash", side_effect=["before", "after"]):
                with self.assertRaisesRegex(ValueError, "changed during"):
                    run(source, out)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
