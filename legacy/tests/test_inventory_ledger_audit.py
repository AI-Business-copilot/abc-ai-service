import csv
import json
import tempfile
import unittest
from pathlib import Path

from inventory_ledger_audit import analyze, run


def variants():
    return [
        {"business_id": "shop-1", "variant_id": "shirt-s", "is_active": "true"},
        {"business_id": "shop-1", "variant_id": "shirt-m", "is_active": "true"},
    ]


def ledger():
    return [
        {
            "record_role": "prior_state",
            "business_id": "shop-1",
            "variant_id": "shirt-s",
            "lot_item_id": "lot-1",
            "transaction_type": "PURCHASE_RECEIPT",
            "quantity_changed": "5",
            "balance_after": "5",
            "created_at": "2025-12-31T12:00:00.000Z",
        },
        {
            "record_role": "movement",
            "business_id": "shop-1",
            "variant_id": "shirt-s",
            "lot_item_id": "lot-1",
            "transaction_type": "POS_SALE",
            "quantity_changed": "-2",
            "balance_after": "3",
            "created_at": "2026-01-01T02:00:00.000Z",
        },
        {
            "record_role": "movement",
            "business_id": "shop-1",
            "variant_id": "shirt-s",
            "lot_item_id": "lot-1",
            "transaction_type": "POS_SALE",
            "quantity_changed": "-3",
            "balance_after": "0",
            "created_at": "2026-01-02T02:00:00.000Z",
        },
        {
            "record_role": "movement",
            "business_id": "shop-1",
            "variant_id": "shirt-m",
            "lot_item_id": None,
            "transaction_type": "PURCHASE_RECEIPT",
            "quantity_changed": "4",
            "balance_after": "4",
            "created_at": "2026-01-01T03:00:00.000Z",
        },
    ]


class InventoryLedgerAuditTests(unittest.TestCase):
    def test_reports_anchors_chain_and_zero_balance_moments(self):
        report = analyze(variants(), ledger(), "2026-01-01", "2026-01-03")
        summary = report["summary"]
        self.assertEqual(summary["active_variant_count"], 2)
        self.assertEqual(summary["variants_with_any_pre_range_state"], 1)
        self.assertEqual(summary["movement_lots_without_pre_range_state"], 1)
        self.assertEqual(summary["zero_balance_after_event_count"], 1)
        self.assertEqual(summary["balance_chain_error_count"], 0)
        self.assertFalse(report["availability_reconstructed"])
        self.assertTrue(any("another lot" in warning for warning in report["warnings"]))

    def test_detects_mismatch_against_prior_lot_state(self):
        rows = ledger()
        rows[1]["balance_after"] = "4"
        report = analyze(variants(), rows, "2026-01-01", "2026-01-03")
        self.assertEqual(report["summary"]["balance_chain_error_count"], 2)
        self.assertTrue(any("continuity errors" in warning for warning in report["warnings"]))

    def test_rejects_movement_outside_requested_range(self):
        rows = ledger()
        with self.assertRaisesRegex(ValueError, "outside the requested date range"):
            analyze(variants(), rows, "2026-01-01", "2026-01-01")

    def test_run_writes_report_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            variants_path = root / "variants.csv"
            ledger_path = root / "ledger.csv"
            out_path = root / "audit.json"
            for path, rows in ((variants_path, variants()), (ledger_path, ledger())):
                with path.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
            report = run(
                variants_path, ledger_path, "2026-01-01", "2026-01-03", out_path
            )
            self.assertEqual(json.loads(out_path.read_text(encoding="utf-8")), report)
            with self.assertRaises(FileExistsError):
                run(
                    variants_path, ledger_path, "2026-01-01", "2026-01-03", out_path
                )


if __name__ == "__main__":
    unittest.main()
