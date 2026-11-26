import csv
import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from arhymst_audit import REQUIRED_COLUMNS
from arhymst_basket_analysis import analyze_archive, run


class ArhymstBasketAnalysisTests(unittest.TestCase):
    def create_archive(self, root, rows):
        csv_path = root / "part.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=REQUIRED_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        archive_path = root / "dataset.zip"
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as target:
            target.write(csv_path, "Data/transactions_part_01.csv")
        return archive_path

    def rows(self):
        return [
            {"PERSON_PUBLIC_KEY": "PRIVATE-1", "DATE": "D001", "CHANNEL": "OFFLINE",
             "PRODUCT_CATEGORY": "BEAUTY"},
            {"PERSON_PUBLIC_KEY": "PRIVATE-1", "DATE": "D001", "CHANNEL": "OFFLINE",
             "PRODUCT_CATEGORY": "BEAUTY"},
            {"PERSON_PUBLIC_KEY": "PRIVATE-1", "DATE": "D001", "CHANNEL": "OFFLINE",
             "PRODUCT_CATEGORY": "APPAREL"},
            {"PERSON_PUBLIC_KEY": "PRIVATE-2", "DATE": "D001", "CHANNEL": "OFFLINE",
             "PRODUCT_CATEGORY": "BEAUTY"},
            {"PERSON_PUBLIC_KEY": "PRIVATE-3", "DATE": "D001", "CHANNEL": "OFFLINE",
             "PRODUCT_CATEGORY": ""},
            {"PERSON_PUBLIC_KEY": "", "DATE": "D001", "CHANNEL": "OFFLINE",
             "PRODUCT_CATEGORY": "FOOD"},
            {"PERSON_PUBLIC_KEY": "PRIVATE-1", "DATE": "D002", "CHANNEL": "OFFLINE",
             "PRODUCT_CATEGORY": "BEAUTY"},
            {"PERSON_PUBLIC_KEY": "PRIVATE-4", "DATE": "D003", "CHANNEL": "ONLINE",
             "PRODUCT_CATEGORY": "BEAUTY"},
        ]

    def test_deduplicates_categories_per_basket_and_reports_observed_cooccurrence(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = self.create_archive(Path(tmp), self.rows())
            expected_md5 = hashlib.md5(archive.read_bytes()).hexdigest()
            with patch("arhymst_basket_analysis.SOURCE_MD5", expected_md5):
                result = analyze_archive(archive)

            self.assertEqual(result["basket_key"], ["PERSON_PUBLIC_KEY", "DATE", "CHANNEL"])
            self.assertEqual(result["quality"]["identifiable_offline_baskets"], 4)
            self.assertEqual(result["quality"]["baskets_with_observed_category"], 3)
            self.assertEqual(result["quality"]["offline_rows_missing_person_key"], 1)
            self.assertEqual(result["quality"]["offline_rows_missing_category"], 1)
            self.assertFalse(
                result["quality"]["published_count_comparison"]
                ["identifiable_keys_match_published"]
            )
            self.assertIn(
                "1 additional complete keys",
                result["quality"]["published_count_comparison"]["interpretation"],
            )
            self.assertEqual(result["categories"][0]["category"], "BEAUTY")
            self.assertEqual(result["categories"][0]["baskets"], 3)
            self.assertEqual(result["basket_cooccurrence_pairs"][0], {
                "category_a": "APPAREL",
                "category_b": "BEAUTY",
                "baskets": 1,
                "penetration_pct_of_baskets_with_observed_category": 33.3333,
            })
            self.assertEqual(
                result["date_code_series"][0]["observed_category_baskets"]["BEAUTY"],
                2,
            )
            self.assertEqual(
                result["date_code_series"][2]["identifiable_offline_baskets"],
                0,
            )
            self.assertNotIn("PRIVATE-1", json.dumps(result))

    def test_rejects_out_of_order_date_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = self.rows()
            rows[6]["DATE"] = "D000"
            archive = self.create_archive(Path(tmp), rows)
            expected_md5 = hashlib.md5(archive.read_bytes()).hexdigest()
            with patch("arhymst_basket_analysis.SOURCE_MD5", expected_md5):
                with self.assertRaisesRegex(ValueError, "not globally ordered"):
                    analyze_archive(archive)

    def test_run_does_not_overwrite_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = self.create_archive(root, self.rows())
            expected_md5 = hashlib.md5(archive.read_bytes()).hexdigest()
            output = root / "report.json"
            with patch("arhymst_basket_analysis.SOURCE_MD5", expected_md5):
                report = run(archive, output)
                self.assertEqual(json.loads(output.read_text(encoding="utf-8")), report)
                with self.assertRaises(FileExistsError):
                    run(archive, output)


if __name__ == "__main__":
    unittest.main()
