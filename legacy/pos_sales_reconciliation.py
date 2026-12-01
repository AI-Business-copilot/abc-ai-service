"""Reconcile stored POS metrics and inventory-ledger sales with completed orders."""

import argparse
import csv
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path


VIETNAM_TIMEZONE = timezone(timedelta(hours=7))


def _read_csv(path: Path, required_columns: set) -> list:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: CSV header is required")
        missing = required_columns - set(reader.fieldnames)
        if missing:
            raise ValueError(f"{path}: missing columns: {', '.join(sorted(missing))}")
        return list(reader)


def _date(value: str, context: str) -> str:
    try:
        parsed = date.fromisoformat(value)
    except ValueError as error:
        raise ValueError(f"{context}: metric_date must use YYYY-MM-DD") from error
    if parsed.isoformat() != value:
        raise ValueError(f"{context}: metric_date must use YYYY-MM-DD")
    return value


def _integer(value: str, field: str, context: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{context}: {field} must be an integer") from error
    if parsed < 0:
        raise ValueError(f"{context}: {field} must be nonnegative")
    return parsed


def _key(row: dict, context: str) -> tuple:
    business_id = (row.get("business_id") or "").strip()
    variant_id = (row.get("variant_id") or "").strip()
    if not business_id or not variant_id:
        raise ValueError(f"{context}: business_id and variant_id are required")
    metric_date = _date((row.get("metric_date") or "").strip(), context)
    return business_id, variant_id, metric_date


def _aggregate_sales(rows: list, source_name: str) -> dict:
    totals = {}
    for index, row in enumerate(rows, 1):
        context = f"{source_name} row {index}"
        key = _key(row, context)
        if key in totals:
            raise ValueError(f"{context}: duplicate business/variant/date row")
        totals[key] = _integer(row.get("units_sold"), "units_sold", context)
    return totals


def _aggregate_ledger(rows: list) -> dict:
    totals = {}
    for index, row in enumerate(rows, 1):
        context = f"inventory_ledger row {index}"
        role = (row.get("record_role") or "").strip()
        if role not in {"prior_state", "movement"}:
            raise ValueError(f"{context}: record_role must be prior_state or movement")
        if role == "prior_state":
            continue
        key_parts = (row.get("business_id") or "").strip(), (row.get("variant_id") or "").strip()
        if not all(key_parts):
            raise ValueError(f"{context}: business_id and variant_id are required")
        transaction_type = (row.get("transaction_type") or "").strip()
        if transaction_type != "POS_SALE":
            continue
        timestamp = (row.get("created_at") or "").strip()
        try:
            parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        except ValueError as error:
            raise ValueError(f"{context}: created_at must be an ISO timestamp") from error
        if parsed.tzinfo is None:
            raise ValueError(f"{context}: created_at must include a timezone")
        local_date = parsed.astimezone(VIETNAM_TIMEZONE).date().isoformat()
        quantity_changed = row.get("quantity_changed")
        try:
            delta = int(quantity_changed)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{context}: quantity_changed must be an integer") from error
        if delta > 0:
            raise ValueError(f"{context}: POS_SALE quantity_changed must not be positive")
        key = (*key_parts, local_date)
        totals[key] = totals.get(key, 0) - delta
    return totals


def _summarize_by_source(rows: list | None) -> tuple:
    if rows is None:
        return None, None
    groups = {}
    seen = set()
    totals = {}
    for index, row in enumerate(rows, 1):
        context = f"completed_pos_sales_by_source row {index}"
        key = _key(row, context)
        source_group = (row.get("source_group") or "").strip()
        if not source_group:
            raise ValueError(f"{context}: source_group is required")
        grouped_key = (source_group, *key)
        if grouped_key in seen:
            raise ValueError(f"{context}: duplicate source/business/variant/date row")
        seen.add(grouped_key)
        units_sold = _integer(row.get("units_sold"), "units_sold", context)
        totals[key] = totals.get(key, 0) + units_sold
        group = groups.setdefault(source_group, {
            "aggregate_rows": 0,
            "variant_day_count": 0,
            "units_sold": 0,
        })
        group["aggregate_rows"] += 1
        group["variant_day_count"] += 1
        group["units_sold"] += units_sold

    demo_groups = {"DEMO_AI", "DEMO_F05", "DEMO_OTHER"}
    summary = {
        "excluded_known_demo_groups": sorted(demo_groups),
        "known_demo_units_sold": sum(
            group["units_sold"]
            for name, group in groups.items()
            if name in demo_groups
        ),
        "unclassified_units_sold": groups.get("UNCLASSIFIED", {}).get("units_sold", 0),
        "groups": [
            {"source_group": name, **groups[name]}
            for name in sorted(groups)
        ],
    }
    return summary, totals


def _date_range(keys: set) -> dict | None:
    dates = [key[2] for key in keys]
    if not dates:
        return None
    return {"from": min(dates), "to": max(dates)}


def analyze(
    metric_rows: list,
    completed_sale_rows: list,
    ledger_rows: list,
    completed_sales_by_source_rows: list | None = None,
) -> dict:
    stored = _aggregate_sales(metric_rows, "daily_metrics")
    completed = _aggregate_sales(completed_sale_rows, "completed_pos_sales")
    ledger = _aggregate_ledger(ledger_rows)
    source_summary, source_totals = _summarize_by_source(
        completed_sales_by_source_rows
    )
    if source_totals is not None and source_totals != completed:
        raise ValueError(
            "completed_pos_sales_by_source totals do not reconcile to completed_pos_sales"
        )
    keys = set(stored) | set(completed) | set(ledger)

    metric_differences = []
    ledger_differences = []
    mismatches = []
    for key in sorted(keys):
        stored_units = stored.get(key, 0)
        completed_units = completed.get(key, 0)
        ledger_units = ledger.get(key, 0)
        if stored_units != completed_units:
            metric_differences.append(abs(stored_units - completed_units))
        if completed_units != ledger_units:
            ledger_differences.append(abs(completed_units - ledger_units))
        if stored_units != completed_units or completed_units != ledger_units:
            business_id, variant_id, metric_date = key
            mismatches.append({
                "business_id": business_id,
                "variant_id": variant_id,
                "metric_date": metric_date,
                "stored_metric_units_sold": stored_units,
                "completed_order_units_sold": completed_units,
                "ledger_pos_sale_units": ledger_units,
            })

    warnings = []
    if metric_differences:
        warnings.append(
            "Stored POS metrics do not match completed order-item sales; verify metric freshness and rebuild scope before modeling."
        )
    if ledger_differences:
        warnings.append(
            "Inventory-ledger POS_SALE quantities do not match completed order-item sales; do not infer availability from this ledger."
        )
    if source_summary and source_summary["unclassified_units_sold"]:
        warnings.append(
            "UNCLASSIFIED orders are excluded from real-demand analysis until their provenance is verified."
        )

    return {
        "report_version": 1,
        "availability_reconstructed": False,
        "analysis_policy": {
            "evaluation_mode": "synthetic_only_demo",
            "real_pos_validation": False,
            "included_real_source_groups": [],
            "excluded_source_groups": [
                "DEMO_AI",
                "DEMO_F05",
                "DEMO_OTHER",
                "UNCLASSIFIED",
            ],
            "excluded_known_demo_units_sold": (
                source_summary["known_demo_units_sold"] if source_summary else 0
            ),
            "excluded_unclassified_units_sold": (
                source_summary["unclassified_units_sold"] if source_summary else 0
            ),
            "verified_real_units_sold": 0,
            "size_evaluation": "out_of_scope",
        },
        "source_classification": source_summary,
        "date_ranges": {
            "stored_metrics": _date_range(set(stored)),
            "completed_order_sales": _date_range(set(completed)),
            "ledger_pos_sales": _date_range(set(ledger)),
        },
        "summary": {
            "stored_metric_rows": len(metric_rows),
            "completed_order_sales_rows": len(completed_sale_rows),
            "ledger_pos_sale_variant_days": len(ledger),
            "stored_metric_units_sold": sum(stored.values()),
            "completed_order_units_sold": sum(completed.values()),
            "ledger_pos_sale_units": sum(ledger.values()),
            "stored_vs_completed_mismatch_variant_days": len(metric_differences),
            "stored_vs_completed_absolute_unit_difference": sum(metric_differences),
            "completed_vs_ledger_mismatch_variant_days": len(ledger_differences),
            "completed_vs_ledger_absolute_unit_difference": sum(ledger_differences),
            "completed_sales_variant_days_without_ledger_sale": sum(
                completed.get(key, 0) > 0 and ledger.get(key, 0) == 0
                for key in keys
            ),
            "completed_sales_units_without_ledger_sale": sum(
                completed.get(key, 0)
                for key in keys
                if completed.get(key, 0) > 0 and ledger.get(key, 0) == 0
            ),
        },
        "mismatches": mismatches,
        "warnings": warnings,
    }


def run(
    metrics_path: Path,
    completed_sales_path: Path,
    ledger_path: Path,
    out_path: Path,
    completed_sales_by_source_path: Path | None = None,
) -> dict:
    metrics = _read_csv(
        metrics_path,
        {"business_id", "variant_id", "metric_date", "units_sold"},
    )
    completed_sales = _read_csv(
        completed_sales_path,
        {"business_id", "variant_id", "metric_date", "units_sold", "order_count"},
    )
    ledger = _read_csv(
        ledger_path,
        {
            "record_role", "business_id", "variant_id", "transaction_type",
            "quantity_changed", "created_at",
        },
    )
    completed_sales_by_source = None
    if completed_sales_by_source_path is not None:
        completed_sales_by_source = _read_csv(
            completed_sales_by_source_path,
            {
                "business_id", "variant_id", "metric_date", "source_group",
                "units_sold", "order_count",
            },
        )
    report = analyze(metrics, completed_sales, ledger, completed_sales_by_source)
    if out_path.exists():
        raise FileExistsError(f"refusing to overwrite existing report: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare stored POS metrics, completed order sales, and POS ledger quantities."
    )
    parser.add_argument("--daily-metrics", type=Path, required=True)
    parser.add_argument("--completed-pos-sales", type=Path, required=True)
    parser.add_argument("--completed-pos-sales-by-source", type=Path, required=True)
    parser.add_argument("--inventory-ledger", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(
        args.daily_metrics,
        args.completed_pos_sales,
        args.inventory_ledger,
        args.out,
        args.completed_pos_sales_by_source,
    )


if __name__ == "__main__":
    main()
