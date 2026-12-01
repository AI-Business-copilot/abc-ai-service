import csv
import json
import tempfile
import unittest
from pathlib import Path

from variant_mix_audit import analyze, run


def variant_rows():
    return [
        {
            "business_id": "shop-1",
            "product_id": "shirt-1",
            "variant_id": "shirt-s",
            "category": "Clothing",
            "is_active": "true",
        },
        {
            "business_id": "shop-1",
            "product_id": "shirt-1",
            "variant_id": "shirt-m",
            "category": "Clothing",
            "is_active": "true",
        },
    ]


def attribute_rows():
    return [
        {
            "business_id": "shop-1",
            "variant_id": "shirt-s",
            "attribute_name": "Giới tính",
            "attribute_value": "Nữ",
        },
        {
            "business_id": "shop-1",
            "variant_id": "shirt-s",
            "attribute_name": "Kích cỡ",
            "attribute_value": "S",
        },
        {
            "business_id": "shop-1",
            "variant_id": "shirt-m",
            "attribute_name": "Giới tính",
            "attribute_value": "Nữ",
        },
        {
            "business_id": "shop-1",
            "variant_id": "shirt-m",
            "attribute_name": "Kích cỡ",
            "attribute_value": "M",
        },
    ]


def metric_rows():
    return [
        {
            "business_id": "shop-1",
            "variant_id": "shirt-s",
            "channel": "POS",
            "metric_date": "2026-01-01",
            "units_sold": "2",
            "units_returned": "0",
        },
        {
            "business_id": "shop-1",
            "variant_id": "shirt-m",
            "channel": "POS",
            "metric_date": "2026-01-01",
            "units_sold": "1",
            "units_returned": "1",
        },
        {
            "business_id": "shop-1",
            "variant_id": "shirt-s",
            "channel": "POS",
            "metric_date": "2026-01-02",
            "units_sold": "3",
            "units_returned": "0",
        },
        {
            "business_id": "shop-1",
            "variant_id": "shirt-m",
            "channel": "POS",
            "metric_date": "2026-01-02",
            "units_sold": "0",
            "units_returned": "0",
        },
    ]


def availability_rows():
    return [
        {
            "business_id": "shop-1",
            "variant_id": "shirt-s",
            "metric_date": "2026-01-01",
            "in_stock_all_day": "true",
        },
        {
            "business_id": "shop-1",
            "variant_id": "shirt-m",
            "metric_date": "2026-01-01",
            "in_stock_all_day": "true",
        },
        {
            "business_id": "shop-1",
            "variant_id": "shirt-s",
            "metric_date": "2026-01-02",
            "in_stock_all_day": "true",
        },
        {
            "business_id": "shop-1",
            "variant_id": "shirt-m",
            "metric_date": "2026-01-02",
            "in_stock_all_day": "false",
        },
    ]


class VariantMixAuditTests(unittest.TestCase):
    def test_estimates_mix_only_on_complete_days_all_skus_stay_in_stock(self):
        report = analyze(
            variant_rows(), attribute_rows(), metric_rows(), availability_rows()
        )
        cohort = report["cohorts"][0]
        self.assertEqual(cohort["audience"], "women")
        self.assertEqual(cohort["eligible_product_days"], 1)
        self.assertEqual(cohort["unavailable_product_days"], 1)
        self.assertEqual(cohort["units_sold"], 3)
        self.assertEqual(cohort["units_returned"], 1)
        shares = {row["size"]: row for row in cohort["sizes"]}
        self.assertEqual(shares["S"]["pooled_sales_share"], 0.666667)
        self.assertEqual(shares["M"]["pooled_sales_share"], 0.333333)

    def test_missing_availability_disables_share_estimation(self):
        report = analyze(variant_rows(), attribute_rows(), metric_rows())
        self.assertFalse(report["availability_provided"])
        self.assertEqual(report["cohorts"], [])
        self.assertIn("size mix is not estimated", report["warnings"][1])

    def test_incomplete_metric_grid_excludes_day_instead_of_assuming_zero(self):
        metrics = metric_rows()[:-1]
        report = analyze(
            variant_rows(), attribute_rows(), metrics, availability_rows()
        )
        cohort = report["cohorts"][0]
        self.assertEqual(cohort["eligible_product_days"], 1)
        self.assertEqual(cohort["incomplete_product_days"], 1)
        self.assertEqual(cohort["units_sold"], 3)

    def test_unknown_availability_is_incomplete_not_a_stockout(self):
        availability = availability_rows()
        availability[-1]["in_stock_all_day"] = "unknown"
        report = analyze(
            variant_rows(), attribute_rows(), metric_rows(), availability
        )
        cohort = report["cohorts"][0]
        self.assertEqual(cohort["incomplete_product_days"], 1)
        self.assertEqual(cohort["unavailable_product_days"], 0)
        self.assertEqual(cohort["eligible_product_days"], 1)

    def test_mean_product_share_weights_products_equally(self):
        variants = variant_rows() + [
            {
                "business_id": "shop-1",
                "product_id": "shirt-2",
                "variant_id": "shirt-2-s",
                "category": "Clothing",
                "is_active": "true",
            },
            {
                "business_id": "shop-1",
                "product_id": "shirt-2",
                "variant_id": "shirt-2-m",
                "category": "Clothing",
                "is_active": "true",
            },
        ]
        attributes = attribute_rows() + [
            {"business_id": "shop-1", "variant_id": "shirt-2-s", "attribute_name": "Giới tính", "attribute_value": "Nữ"},
            {"business_id": "shop-1", "variant_id": "shirt-2-s", "attribute_name": "Kích cỡ", "attribute_value": "S"},
            {"business_id": "shop-1", "variant_id": "shirt-2-m", "attribute_name": "Giới tính", "attribute_value": "Nữ"},
            {"business_id": "shop-1", "variant_id": "shirt-2-m", "attribute_name": "Kích cỡ", "attribute_value": "M"},
        ]
        metrics = metric_rows() + [
            {"business_id": "shop-1", "variant_id": "shirt-2-s", "channel": "POS", "metric_date": "2026-01-03", "units_sold": "0", "units_returned": "0"},
            {"business_id": "shop-1", "variant_id": "shirt-2-m", "channel": "POS", "metric_date": "2026-01-03", "units_sold": "3", "units_returned": "0"},
        ]
        availability = availability_rows() + [
            {"business_id": "shop-1", "variant_id": "shirt-2-s", "metric_date": "2026-01-03", "in_stock_all_day": "true"},
            {"business_id": "shop-1", "variant_id": "shirt-2-m", "metric_date": "2026-01-03", "in_stock_all_day": "true"},
        ]
        report = analyze(variants, attributes, metrics, availability)
        sizes = {row["size"]: row for row in report["cohorts"][0]["sizes"]}
        self.assertEqual(sizes["S"]["products_with_share_observation"], 2)
        self.assertEqual(sizes["S"]["mean_product_share"], 0.333333)
        self.assertEqual(sizes["M"]["mean_product_share"], 0.666667)

    def test_product_with_unlabeled_active_sku_is_excluded_as_a_whole(self):
        variants = variant_rows() + [
            {
                "business_id": "shop-1",
                "product_id": "shirt-2",
                "variant_id": "shirt-2-s",
                "category": "Clothing",
                "is_active": "true",
            },
            {
                "business_id": "shop-1",
                "product_id": "shirt-2",
                "variant_id": "shirt-2-unknown",
                "category": "Clothing",
                "is_active": "true",
            },
        ]
        attributes = attribute_rows() + [
            {"business_id": "shop-1", "variant_id": "shirt-2-s", "attribute_name": "Giới tính", "attribute_value": "Nữ"},
            {"business_id": "shop-1", "variant_id": "shirt-2-s", "attribute_name": "Kích cỡ", "attribute_value": "S"},
            {"business_id": "shop-1", "variant_id": "shirt-2-unknown", "attribute_name": "Giới tính", "attribute_value": "Nữ"},
        ]
        metrics = metric_rows() + [
            {"business_id": "shop-1", "variant_id": "shirt-2-s", "channel": "POS", "metric_date": "2026-01-03", "units_sold": "10", "units_returned": "0"},
            {"business_id": "shop-1", "variant_id": "shirt-2-unknown", "channel": "POS", "metric_date": "2026-01-03", "units_sold": "10", "units_returned": "0"},
        ]
        availability = availability_rows() + [
            {"business_id": "shop-1", "variant_id": "shirt-2-s", "metric_date": "2026-01-03", "in_stock_all_day": "true"},
            {"business_id": "shop-1", "variant_id": "shirt-2-unknown", "metric_date": "2026-01-03", "in_stock_all_day": "true"},
        ]
        report = analyze(variants, attributes, metrics, availability)
        cohort = report["cohorts"][0]
        self.assertEqual(cohort["product_audience_groups"], 1)
        self.assertEqual(cohort["units_sold"], 3)
        self.assertEqual(report["coverage"]["active_products_with_incomplete_attributes"], 1)

    def test_mixed_size_system_is_not_combined(self):
        attributes = attribute_rows() + [
            {
                "business_id": "shop-1",
                "variant_id": "shirt-s",
                "attribute_name": "Hệ size",
                "attribute_value": "VN",
            },
        ]
        report = analyze(
            variant_rows(), attributes, metric_rows(), availability_rows()
        )
        self.assertEqual(
            report["coverage"]["product_audience_groups_with_inconsistent_size_systems"],
            1,
        )
        self.assertEqual(report["cohorts"], [])

    def test_custom_attribute_names_and_size_system_are_supported(self):
        attributes = [
            {"business_id": "shop-1", "variant_id": "shirt-s", "attribute_name": "Phân khúc", "attribute_value": "Nữ"},
            {"business_id": "shop-1", "variant_id": "shirt-s", "attribute_name": "Cỡ hàng", "attribute_value": "S"},
            {"business_id": "shop-1", "variant_id": "shirt-s", "attribute_name": "Bảng size", "attribute_value": "VN"},
            {"business_id": "shop-1", "variant_id": "shirt-m", "attribute_name": "Phân khúc", "attribute_value": "Nữ"},
            {"business_id": "shop-1", "variant_id": "shirt-m", "attribute_name": "Cỡ hàng", "attribute_value": "M"},
            {"business_id": "shop-1", "variant_id": "shirt-m", "attribute_name": "Bảng size", "attribute_value": "VN"},
        ]
        report = analyze(
            variant_rows(),
            attributes,
            metric_rows(),
            availability_rows(),
            gender_attribute_name="Phân khúc",
            size_attribute_name="Cỡ hàng",
            size_system_attribute_name="Bảng size",
        )
        self.assertEqual(report["cohorts"][0]["size_system"], "VN")

    def test_run_writes_json_and_refuses_to_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            variants = root / "variants.csv"
            attributes = root / "attributes.csv"
            metrics = root / "metrics.csv"
            availability = root / "availability.csv"
            out = root / "report.json"
            files = [
                (variants, variant_rows()),
                (attributes, attribute_rows()),
                (metrics, metric_rows()),
                (availability, availability_rows()),
            ]
            for path, rows in files:
                with path.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
            report = run(variants, attributes, metrics, out, availability)
            self.assertEqual(json.loads(out.read_text(encoding="utf-8")), report)
            with self.assertRaises(FileExistsError):
                run(variants, attributes, metrics, out, availability)
            coverage_out = root / "coverage.json"
            coverage = run(variants, attributes, metrics, coverage_out)
            self.assertFalse(coverage["availability_provided"])
            self.assertEqual(coverage["cohorts"], [])


if __name__ == "__main__":
    unittest.main()
