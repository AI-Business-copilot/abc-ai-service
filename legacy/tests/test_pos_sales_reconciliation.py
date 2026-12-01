import unittest

from pos_sales_reconciliation import analyze


def metric_row(units_sold):
    return {
        "business_id": "shop-1",
        "variant_id": "shirt-s",
        "metric_date": "2026-01-02",
        "units_sold": str(units_sold),
    }


def completed_row(units_sold):
    return {
        "business_id": "shop-1",
        "variant_id": "shirt-s",
        "metric_date": "2026-01-02",
        "units_sold": str(units_sold),
        "order_count": "1",
    }


def ledger_row(quantity_changed, created_at="2026-01-02T03:00:00.000Z"):
    return {
        "record_role": "movement",
        "business_id": "shop-1",
        "variant_id": "shirt-s",
        "transaction_type": "POS_SALE",
        "quantity_changed": str(quantity_changed),
        "created_at": created_at,
    }


def source_row(source_group, units_sold):
    return {
        "business_id": "shop-1",
        "variant_id": "shirt-s",
        "metric_date": "2026-01-02",
        "source_group": source_group,
        "units_sold": str(units_sold),
        "order_count": "1",
    }


class PosSalesReconciliationTests(unittest.TestCase):
    def test_separates_metric_freshness_from_ledger_coverage(self):
        report = analyze(
            [metric_row(5)],
            [completed_row(5)],
            [ledger_row(-3)],
        )
        summary = report["summary"]
        self.assertEqual(summary["stored_vs_completed_mismatch_variant_days"], 0)
        self.assertEqual(summary["completed_vs_ledger_mismatch_variant_days"], 1)
        self.assertEqual(summary["completed_vs_ledger_absolute_unit_difference"], 2)
        self.assertEqual(summary["completed_sales_units_without_ledger_sale"], 0)
        self.assertFalse(report["availability_reconstructed"])

    def test_detects_stale_metrics_separately_from_ledger_mismatch(self):
        report = analyze(
            [metric_row(4)],
            [completed_row(6)],
            [ledger_row(-6)],
        )
        summary = report["summary"]
        self.assertEqual(summary["stored_vs_completed_mismatch_variant_days"], 1)
        self.assertEqual(summary["stored_vs_completed_absolute_unit_difference"], 2)
        self.assertEqual(summary["completed_vs_ledger_mismatch_variant_days"], 0)

    def test_maps_ledger_timestamp_to_vietnam_business_day(self):
        report = analyze(
            [metric_row(2)],
            [completed_row(2)],
            [ledger_row(-2, "2026-01-01T18:00:00.000Z")],
        )
        summary = report["summary"]
        self.assertEqual(summary["completed_vs_ledger_mismatch_variant_days"], 0)
        self.assertEqual(summary["ledger_pos_sale_units"], 2)

    def test_rejects_duplicate_daily_metric_rows(self):
        with self.assertRaisesRegex(ValueError, "duplicate business/variant/date"):
            analyze(
                [metric_row(2), metric_row(3)],
                [completed_row(5)],
                [ledger_row(-5)],
            )

    def test_rejects_positive_pos_sale_ledger_delta(self):
        with self.assertRaisesRegex(ValueError, "must not be positive"):
            analyze(
                [metric_row(2)],
                [completed_row(2)],
                [ledger_row(2)],
            )

    def test_reports_demo_and_unclassified_sales_separately(self):
        report = analyze(
            [metric_row(10)],
            [completed_row(10)],
            [ledger_row(-10)],
            [
                source_row("DEMO_AI", 6),
                source_row("DEMO_F05", 1),
                source_row("DEMO_OTHER", 1),
                source_row("UNCLASSIFIED", 2),
            ],
        )
        classification = report["source_classification"]
        self.assertEqual(classification["known_demo_units_sold"], 8)
        self.assertEqual(classification["unclassified_units_sold"], 2)
        self.assertEqual(report["analysis_policy"]["evaluation_mode"], "synthetic_only_demo")
        self.assertFalse(report["analysis_policy"]["real_pos_validation"])
        self.assertEqual(report["analysis_policy"]["verified_real_units_sold"], 0)
        self.assertEqual(report["analysis_policy"]["excluded_unclassified_units_sold"], 2)
        self.assertEqual(report["analysis_policy"]["size_evaluation"], "out_of_scope")
        self.assertTrue(any("excluded from real-demand analysis" in warning for warning in report["warnings"]))

    def test_rejects_source_groups_that_do_not_reconcile_to_all_sales(self):
        with self.assertRaisesRegex(ValueError, "do not reconcile"):
            analyze(
                [metric_row(10)],
                [completed_row(10)],
                [ledger_row(-10)],
                [source_row("UNCLASSIFIED", 9)],
            )


if __name__ == "__main__":
    unittest.main()
