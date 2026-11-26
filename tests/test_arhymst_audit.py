import csv
import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from arhymst_audit import REQUIRED_COLUMNS, audit_archive, run


class ArhymstAuditTests(unittest.TestCase):
    def write_csv(self, path, headers, rows):
        with path.open("w", encoding="utf-8", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=headers)
            writer.writeheader()
            writer.writerows(rows)

    def archive(self, root, rows):
        csv_path = root / "part.csv"
        self.write_csv(csv_path, REQUIRED_COLUMNS, rows)
        archive_path = root / "dataset.zip"
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as target:
            target.write(csv_path, "Data/transactions_part_01.csv")
        return archive_path

    def fixture_rows(self):
        return [
            {"PERSON_PUBLIC_KEY": "P1", "DATE": "D001", "CHANNEL": "OFFLINE",
             "PRODUCT_CATEGORY": "BEAUTY AND PERSONAL CARE"},
            {"PERSON_PUBLIC_KEY": "P1", "DATE": "D001", "CHANNEL": "OFFLINE",
             "PRODUCT_CATEGORY": "BEAUTY AND PERSONAL CARE"},
            {"PERSON_PUBLIC_KEY": "P1", "DATE": "D001", "CHANNEL": "OFFLINE",
             "PRODUCT_CATEGORY": "FOOD"},
            {"PERSON_PUBLIC_KEY": "P2", "DATE": "D001", "CHANNEL": "OFFLINE",
             "PRODUCT_CATEGORY": "BEAUTY AND PERSONAL CARE"},
            {"PERSON_PUBLIC_KEY": "P1", "DATE": "D002", "CHANNEL": "ONLINE",
             "PRODUCT_CATEGORY": "BEAUTY AND PERSONAL CARE"},
            {"PERSON_PUBLIC_KEY": "P2", "DATE": "D004", "CHANNEL": "UNKNOWN",
             "PRODUCT_CATEGORY": "FOOD"},
            {"PERSON_PUBLIC_KEY": "", "DATE": "D001", "CHANNEL": "OFFLINE",
             "PRODUCT_CATEGORY": "UNASSIGNED"},
            {"PERSON_PUBLIC_KEY": "P3", "DATE": "D005", "CHANNEL": "",
             "PRODUCT_CATEGORY": ""},
            {"PERSON_PUBLIC_KEY": "", "DATE": "", "CHANNEL": "", "PRODUCT_CATEGORY": ""},
        ]

    def test_audit_counts_raw_category_coverage_and_keeps_date_codes_anonymous(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = self.archive(Path(tmp), self.fixture_rows())
            expected_md5 = hashlib.md5(archive.read_bytes()).hexdigest()
            with patch("arhymst_audit.SOURCE_MD5", expected_md5):
                result = audit_archive(archive)
            self.assertEqual(result["raw_product_category_rows"], 7)
            self.assertEqual(result["incomplete_required_field_rows"], 1)
            self.assertEqual(result["incomplete_required_fields"], {"CHANNEL": 1, "PRODUCT_CATEGORY": 1})
            self.assertEqual(result["basket_keyed_product_category_rows"], 6)
            self.assertEqual(result["blank_csv_rows"], 1)
            self.assertEqual(result["published_basket_counts"]["OFFLINE"], 2631713)
            self.assertEqual(result["channels"]["OFFLINE"]["rows"], 5)
            self.assertEqual(result["rows_missing_person_key"]["OFFLINE"], 1)
            self.assertEqual(
                result["category_coverage_by_channel"]["OFFLINE"]
                ["BEAUTY AND PERSONAL CARE"]["raw_rows"],
                3,
            )
            self.assertEqual(
                result["date_codes"]["missing_numeric_codes_within_range"],
                ["D003"],
            )
            self.assertEqual(result["archive_files"][0]["first_date_code"], "D001")
            self.assertEqual(result["archive_files"][0]["last_date_code"], "D001")
            self.assertEqual(
                result["date_codes"]["out_of_order_transitions_by_file"]
                ["Data/transactions_part_01.csv"],
                1,
            )
            self.assertFalse(result["date_codes"]["chronological_order_verified"])

    def test_invalid_date_codes_and_channels_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = self.fixture_rows()
            rows[0]["DATE"] = "2024-01-01"
            archive = self.archive(root, rows)
            expected_md5 = hashlib.md5(archive.read_bytes()).hexdigest()
            with patch("arhymst_audit.SOURCE_MD5", expected_md5):
                with self.assertRaisesRegex(ValueError, "invalid anonymized DATE"):
                    audit_archive(archive)

            rows = self.fixture_rows()
            rows[0]["CHANNEL"] = "IN_STORE"
            archive = self.archive(root, rows)
            expected_md5 = hashlib.md5(archive.read_bytes()).hexdigest()
            with patch("arhymst_audit.SOURCE_MD5", expected_md5):
                with self.assertRaisesRegex(ValueError, "invalid CHANNEL"):
                    audit_archive(archive)

    def test_run_verifies_source_checksum_and_never_overwrites_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = self.archive(root, self.fixture_rows())
            expected_md5 = hashlib.md5(archive.read_bytes()).hexdigest()
            out = root / "report.json"
            with patch("arhymst_audit.SOURCE_MD5", expected_md5):
                report = run(archive, out)
                self.assertEqual(json.loads(out.read_text(encoding="utf-8")), report)
                with self.assertRaises(FileExistsError):
                    run(archive, out)


if __name__ == "__main__":
    unittest.main()
