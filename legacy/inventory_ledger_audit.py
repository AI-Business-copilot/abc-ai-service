"""Audit inventory-ledger anchors and per-lot balance continuity."""

import argparse
import csv
from collections import defaultdict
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


def _date(value: str, field: str) -> date:
    try:
        parsed = date.fromisoformat(value)
    except ValueError as error:
        raise ValueError(f"{field} must use YYYY-MM-DD") from error
    if parsed.isoformat() != value:
        raise ValueError(f"{field} must use YYYY-MM-DD")
    return parsed


def _integer(value: str, field: str, context: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{context}: {field} must be an integer") from error


def _boolean(value: str, field: str) -> bool:
    normalized = value.strip().casefold()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    raise ValueError(f"{field} must be true or false")


def _timestamp(value: str, context: str) -> tuple:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(f"{context}: created_at must be an ISO timestamp") from error
    if parsed.tzinfo is None:
        raise ValueError(f"{context}: created_at must include a timezone")
    local = parsed.astimezone(VIETNAM_TIMEZONE)
    return parsed, local.date().isoformat()


def analyze(
    variant_rows: list,
    ledger_rows: list,
    from_date: str,
    to_date: str,
) -> dict:
    start = _date(from_date, "--from")
    end = _date(to_date, "--to")
    if start > end:
        raise ValueError("--from must be on or before --to")

    variants = {}
    for index, row in enumerate(variant_rows, 1):
        context = f"variants row {index}"
        business_id = (row.get("business_id") or "").strip()
        variant_id = (row.get("variant_id") or "").strip()
        if not business_id or not variant_id:
            raise ValueError(f"{context}: business_id and variant_id are required")
        key = (business_id, variant_id)
        if key in variants:
            raise ValueError(f"{context}: duplicate business_id/variant_id")
        variants[key] = _boolean(row.get("is_active", "true"), f"{context}: is_active")

    lots = {}
    orphan_ledger_rows = 0
    for index, row in enumerate(ledger_rows, 1):
        context = f"inventory_ledger row {index}"
        business_id = (row.get("business_id") or "").strip()
        variant_id = (row.get("variant_id") or "").strip()
        key = (business_id, variant_id)
        if key not in variants or not variants[key]:
            orphan_ledger_rows += 1
            continue
        role = (row.get("record_role") or "").strip()
        if role not in {"prior_state", "movement"}:
            raise ValueError(f"{context}: record_role must be prior_state or movement")
        lot_item_id = (row.get("lot_item_id") or "").strip() or None
        lot_key = (business_id, variant_id, lot_item_id)
        lot = lots.setdefault(lot_key, {
            "business_id": business_id,
            "variant_id": variant_id,
            "lot_item_id": lot_item_id,
            "prior_state": None,
            "movements": [],
        })
        created_at, local_day = _timestamp(
            (row.get("created_at") or "").strip(), context
        )
        try:
            ledger_day = date.fromisoformat(local_day)
        except ValueError as error:
            raise ValueError(f"{context}: invalid local ledger date") from error
        if role == "prior_state" and ledger_day >= start:
            raise ValueError(f"{context}: prior_state must precede --from")
        if role == "movement" and not start <= ledger_day <= end:
            raise ValueError(f"{context}: movement is outside the requested date range")

        quantity_changed = _integer(row.get("quantity_changed"), "quantity_changed", context)
        balance_after = _integer(row.get("balance_after"), "balance_after", context)
        event = {
            "created_at": created_at,
            "local_day": local_day,
            "transaction_type": (row.get("transaction_type") or "").strip(),
            "quantity_changed": quantity_changed,
            "balance_after": balance_after,
            "row_index": index,
        }
        if not event["transaction_type"]:
            raise ValueError(f"{context}: transaction_type is required")
        if role == "prior_state":
            if lot["prior_state"] is not None:
                raise ValueError(f"{context}: duplicate prior_state for variant/lot")
            lot["prior_state"] = event
        else:
            lot["movements"].append(event)

    active_variant_keys = [key for key, active in variants.items() if active]
    per_variant = {
        key: {
            "business_id": key[0],
            "variant_id": key[1],
            "ledger_lot_count": 0,
            "lots_with_pre_range_state": 0,
            "movement_lot_count_without_pre_range_state": 0,
            "movement_count": 0,
            "movement_days": 0,
            "zero_balance_after_event_count": 0,
            "balance_chain_error_count": 0,
            "lots": [],
        }
        for key in active_variant_keys
    }

    for lot_key, lot in sorted(
        lots.items(),
        key=lambda item: (
            item[0][0], item[0][1], item[0][2] or "",
        ),
    ):
        variant_key = (lot["business_id"], lot["variant_id"])
        summary = per_variant[variant_key]
        prior = lot["prior_state"]
        movements = sorted(
            lot["movements"],
            key=lambda event: (event["created_at"], event["row_index"]),
        )
        expected_balance = prior["balance_after"] if prior else None
        errors = []
        if prior and prior["balance_after"] < 0:
            errors.append({
                "date": prior["local_day"],
                "reason": "negative_prior_balance",
            })
        zero_balance_events = 0
        movement_days = set()
        for event in movements:
            implied_before = event["balance_after"] - event["quantity_changed"]
            if event["balance_after"] < 0 or implied_before < 0:
                errors.append({
                    "date": event["local_day"],
                    "reason": "negative_balance",
                    "transaction_type": event["transaction_type"],
                })
            if expected_balance is not None and implied_before != expected_balance:
                errors.append({
                    "date": event["local_day"],
                    "reason": "balance_chain_mismatch",
                    "expected_before": expected_balance,
                    "observed_before": implied_before,
                })
            expected_balance = event["balance_after"]
            movement_days.add(event["local_day"])
            if event["balance_after"] == 0:
                zero_balance_events += 1

        summary["ledger_lot_count"] += 1
        summary["movement_count"] += len(movements)
        summary["movement_days"] += len(movement_days)
        summary["zero_balance_after_event_count"] += zero_balance_events
        summary["balance_chain_error_count"] += len(errors)
        if prior:
            summary["lots_with_pre_range_state"] += 1
        elif movements:
            summary["movement_lot_count_without_pre_range_state"] += 1

        summary["lots"].append({
            "lot_item_id": lot["lot_item_id"],
            "has_pre_range_state": prior is not None,
            "prior_balance": prior["balance_after"] if prior else None,
            "movement_count": len(movements),
            "movement_days": len(movement_days),
            "zero_balance_after_event_count": zero_balance_events,
            "balance_chain_errors": errors,
            "last_known_balance": (
                movements[-1]["balance_after"] if movements
                else prior["balance_after"] if prior else None
            ),
        })

    for summary in per_variant.values():
        summary["lots"].sort(key=lambda lot: lot["lot_item_id"] or "")

    variants_with_ledger = sum(
        summary["ledger_lot_count"] > 0 for summary in per_variant.values()
    )
    variants_with_any_start_state = sum(
        summary["lots_with_pre_range_state"] > 0 for summary in per_variant.values()
    )
    variants_without_ledger = len(active_variant_keys) - variants_with_ledger
    lots_with_start_state = sum(
        summary["lots_with_pre_range_state"] for summary in per_variant.values()
    )
    lots_without_start_state = sum(
        summary["movement_lot_count_without_pre_range_state"]
        for summary in per_variant.values()
    )
    chain_errors = sum(
        summary["balance_chain_error_count"] for summary in per_variant.values()
    )
    zero_balance_events = sum(
        summary["zero_balance_after_event_count"] for summary in per_variant.values()
    )
    warnings = [
        "A zero lot balance after a transaction does not prove the SKU was out of stock; another lot may still have stock, and the event is only a point in time."
    ]
    if variants_without_ledger:
        warnings.append(
            "Some active SKUs have no exported ledger rows; historical availability cannot be established for them."
        )
    if lots_without_start_state:
        warnings.append(
            "Some in-range lot histories have no pre-range ledger anchor; their starting stock is unknown."
        )
    if chain_errors:
        warnings.append(
            "Balance continuity errors were found; do not reconstruct availability for affected variant/lot histories."
        )

    return {
        "report_version": 1,
        "period": {"from": start.isoformat(), "to": end.isoformat()},
        "availability_reconstructed": False,
        "summary": {
            "active_variant_count": len(active_variant_keys),
            "variants_with_ledger": variants_with_ledger,
            "variants_with_any_pre_range_state": variants_with_any_start_state,
            "variants_without_ledger": variants_without_ledger,
            "ledger_lot_count": sum(
                summary["ledger_lot_count"] for summary in per_variant.values()
            ),
            "lots_with_pre_range_state": lots_with_start_state,
            "movement_lots_without_pre_range_state": lots_without_start_state,
            "movement_count": sum(
                summary["movement_count"] for summary in per_variant.values()
            ),
            "zero_balance_after_event_count": zero_balance_events,
            "balance_chain_error_count": chain_errors,
            "orphan_ledger_rows": orphan_ledger_rows,
        },
        "variants": sorted(per_variant.values(), key=lambda row: (
            row["business_id"], row["variant_id"],
        )),
        "warnings": warnings,
    }


def run(
    variants_path: Path,
    ledger_path: Path,
    from_date: str,
    to_date: str,
    out_path: Path,
) -> dict:
    variants = _read_csv(variants_path, {"business_id", "variant_id"})
    ledger = _read_csv(
        ledger_path,
        {
            "record_role", "business_id", "variant_id", "lot_item_id",
            "transaction_type", "quantity_changed", "balance_after", "created_at",
        },
    )
    report = analyze(variants, ledger, from_date, to_date)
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
        description="Check exported inventory-ledger coverage and per-lot balance continuity."
    )
    parser.add_argument("--variants", type=Path, required=True)
    parser.add_argument("--inventory-ledger", type=Path, required=True)
    parser.add_argument("--from", dest="from_date", required=True)
    parser.add_argument("--to", dest="to_date", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.variants, args.inventory_ledger, args.from_date, args.to_date, args.out)


if __name__ == "__main__":
    main()
