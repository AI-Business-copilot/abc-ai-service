"""Build auditable real-data training windows from the Mendeley storefront sample."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import timedelta
from pathlib import Path

from features import FEATURE_NAMES, feature_vector
from hm_data import file_hash, iso_day
from retail_store_audit import (
    INVENTORY_SHA256,
    SALES_COLUMNS,
    SALES_SHA256,
    key_for,
    load_inventory,
    match_inventory,
    number,
    read_csv,
)

SOURCE = "Smith, Jimmy (2026), Retail Transactions and Stocks Data, Mendeley Data, V1"
SOURCE_ID = "mendeley-27x8mjm8k4-v1"
DOI = "10.17632/27x8mjm8k4.1"
SOURCE_URL = "https://data.mendeley.com/datasets/27x8mjm8k4/1"
STRIDE_DAYS = 7
HISTORY_DAYS = 28
SEGMENTS = ((0, 7), (7, 14), (14, 28))
WINDOW_FIELDS = (
    "split", "store", "product_no", "sales_channel", "origin",
    "recorded_history_days", "assumed_zero_history_days",
    "recorded_target_days", "assumed_zero_target_days",
    *FEATURE_NAMES, "target_days_1_7", "target_days_8_14", "target_days_15_28",
    "target_d7", "target_d14", "target_d28",
)


def load_sales(path: Path) -> tuple:
    gross_units = defaultdict(int)
    row_days = set()
    series = set()
    active_store_days = set()
    dates = set()
    counts = Counter({
        "rows": 0, "return_rows_excluded_from_target": 0,
        "positive_nonreturn_rows": 0, "zero_nonreturn_rows": 0,
        "duplicate_series_day_rows": 0, "rows_with_multiple_transactions": 0,
    })
    for line, row in read_csv(path, SALES_COLUMNS):
        key = key_for(row)
        day = iso_day(row["Transaction Date"])
        qty = number(row["Qty Sold"], path, line, "Qty Sold")
        transactions = number(row["Number of Transactions"], path, line, "Number of Transactions")
        if qty != int(qty):
            raise ValueError(f"{path.name}:{line}: fractional Qty Sold cannot be used as unit labels")
        if row["Is Return"] not in ("0", "1") or transactions < 0 or transactions != int(transactions):
            raise ValueError(f"{path.name}:{line}: invalid return flag or transaction count")
        daily_key = (key, day)
        counts["duplicate_series_day_rows"] += daily_key in row_days
        row_days.add(daily_key)
        series.add(key)
        active_store_days.add((key[0], key[2], day))
        dates.add(day)
        counts["rows"] += 1
        counts["rows_with_multiple_transactions"] += transactions > 1
        if row["Is Return"] == "1":
            counts["return_rows_excluded_from_target"] += 1
        elif qty > 0:
            gross_units[daily_key] += int(qty)
            counts["positive_nonreturn_rows"] += 1
        else:
            counts["zero_nonreturn_rows"] += 1
    if not dates:
        raise ValueError("sales has no rows")
    return gross_units, row_days, series, active_store_days, min(dates), max(dates), dict(counts)


def day_observation(key: tuple, day, gross_units: dict, row_days: set, active_store_days: set,
                    inventory: dict, inclusive: bool) -> tuple[int | None, str]:
    if (key[0], key[2], day) not in active_store_days:
        return None, "INACTIVE_STORE_DAY"
    stock = match_inventory(inventory, key, day, inclusive)
    if stock != "positive":
        return None, f"INVENTORY_{stock.upper()}"
    daily_key = (key, day)
    if daily_key in row_days:
        return gross_units.get(daily_key, 0), "RECORDED"
    return 0, "ASSUMED_ZERO"


def build_windows(sales_path: Path, inventory_path: Path, boundary: str) -> tuple[list[dict], dict]:
    if boundary not in ("inclusive", "exclusive"):
        raise ValueError("inventory boundary must be inclusive or exclusive")
    sales_hash = file_hash(sales_path)
    inventory_hash = file_hash(inventory_path)
    if sales_hash != SALES_SHA256 or inventory_hash != INVENTORY_SHA256:
        raise ValueError("raw file checksum does not match the published sample previously audited")

    inventory, inventory_report = load_inventory(inventory_path)
    gross_units, row_days, series, active_store_days, first, last, sales_counts = load_sales(sales_path)
    span = (last - first).days + 1
    train_end = first + timedelta(days=int(span * 0.6))
    validation_end = first + timedelta(days=int(span * 0.8))
    windows = []
    split_counts = Counter()
    candidate_counts = Counter()
    rejected_counts = Counter()
    split_series = defaultdict(set)
    split_stores = defaultdict(set)
    split_products = defaultdict(set)
    positive_target_counts = Counter()
    zero_counts = Counter()
    rejection_reasons = Counter()
    rejection_reasons_by_split = defaultdict(Counter)
    candidates = 0

    for key in sorted(series):
        origin_index = HISTORY_DAYS - 1
        observations = {}
        while origin_index + 28 < span:
            origin = first + timedelta(days=origin_index)
            target_end = origin + timedelta(days=28)
            if target_end < train_end:
                split = "train"
            elif origin >= train_end and target_end < validation_end:
                split = "validation"
            elif origin >= validation_end and target_end <= last:
                split = "test"
            else:
                origin_index += STRIDE_DAYS
                continue
            candidates += 1
            candidate_counts[split] += 1
            history_values, target_values, history_states, target_states = [], [], [], []
            invalid = set()
            for offset in range(-27, 29):
                day = origin + timedelta(days=offset)
                if day not in observations:
                    observations[day] = day_observation(
                        key, day, gross_units, row_days, active_store_days,
                        inventory, boundary == "inclusive")
                value, state = observations[day]
                if value is None:
                    invalid.add(state)
                if offset <= 0:
                    history_values.append(value)
                    history_states.append(state)
                else:
                    target_values.append(value)
                    target_states.append(state)
            if invalid:
                rejection_reasons.update(invalid)
                rejected_counts[split] += 1
                rejection_reasons_by_split[split].update(invalid)
                origin_index += STRIDE_DAYS
                continue

            history = [{"units_sold": value, "stockout": False} for value in history_values]
            targets = [int(value) for value in target_values]
            segments = [sum(targets[start:stop]) for start, stop in SEGMENTS]
            window = {
                "split": split, "store": key[0], "product_no": key[1],
                "sales_channel": key[2], "origin": origin.isoformat(),
                "recorded_history_days": history_states.count("RECORDED"),
                "assumed_zero_history_days": history_states.count("ASSUMED_ZERO"),
                "recorded_target_days": target_states.count("RECORDED"),
                "assumed_zero_target_days": target_states.count("ASSUMED_ZERO"),
                **dict(zip(FEATURE_NAMES, feature_vector(history, impute=False))),
                "target_days_1_7": segments[0],
                "target_days_8_14": segments[1],
                "target_days_15_28": segments[2],
                "target_d7": segments[0],
                "target_d14": segments[0] + segments[1],
                "target_d28": sum(segments),
            }
            windows.append(window)
            split_counts[split] += 1
            positive_target_counts[split] += window["target_d28"] > 0
            split_series[split].add(key)
            split_stores[split].add(key[0])
            split_products[split].add(key[1])
            zero_counts[f"{split}_history_assumed_zero_days"] += window["assumed_zero_history_days"]
            zero_counts[f"{split}_target_assumed_zero_days"] += window["assumed_zero_target_days"]
            origin_index += STRIDE_DAYS

    if file_hash(sales_path) != sales_hash or file_hash(inventory_path) != inventory_hash:
        raise ValueError("raw files changed during dataset preparation")
    summary = {
        "source": SOURCE, "source_id": SOURCE_ID, "doi": DOI, "license": "CC BY 4.0",
        "source_url": SOURCE_URL,
        "sales_sha256": sales_hash, "inventory_sha256": inventory_hash,
        "sales_rows": sales_counts,
        "inventory_rows": inventory_report["counts"]["rows"],
        "calendar": {"first_date": first.isoformat(), "last_date": last.isoformat(), "days": span},
        "series": len(series), "active_store_channel_days": len(active_store_days),
        "inventory_boundary_assumption": boundary,
        "label_semantics": {
            "target": "gross positive non-return units recorded by the source",
            "returns": "excluded from the sales target, not netted against gross sales",
            "recorded_day": "a source row exists for this series and date; duplicate rows are summed",
            "assumed_zero_day": "no series row, but the store/channel has a sales row that day and the inventory interval has unique positive stock",
            "unknown_day": "inactive store/channel day or missing, ambiguous or nonpositive inventory; excluded from fitting windows",
            "assumptions": [
                "Sales records are complete for a store/channel on days where at least one row exists; this is unverified.",
                "A unique positive inventory interval means available that day; interval endpoint and time-of-day semantics are unverified.",
                "Recorded sales are an observed-sales proxy, not latent demand or proof of Vietnamese POS behavior.",
            ],
        },
        "window_policy": {
            "history_days": HISTORY_DAYS, "target_days": 28, "stride_days": STRIDE_DAYS,
            "segments": {"days_1_7": [1, 7], "days_8_14": [8, 14], "days_15_28": [15, 28]},
            "feature_names": list(FEATURE_NAMES),
            "split_boundaries": {"train_end_exclusive": train_end.isoformat(),
                                 "validation_end_exclusive": validation_end.isoformat()},
        },
        "candidate_windows": candidates,
        "window_counts_by_split": {
            split: {
                "candidate": candidate_counts[split],
                "accepted": split_counts[split],
                "rejected": rejected_counts[split],
            }
            for split in ("train", "validation", "test")
        },
        "accepted_windows_by_split": dict(sorted(split_counts.items())),
        "nonzero_28_day_targets_by_split": {
            split: {
                "count": positive_target_counts[split],
                "rate": round(positive_target_counts[split] / split_counts[split], 6)
                if split_counts[split] else None,
            }
            for split in ("train", "validation", "test")
        },
        "series_by_split": {split: len(values) for split, values in sorted(split_series.items())},
        "stores_by_split": {split: len(values) for split, values in sorted(split_stores.items())},
        "products_by_split": {split: len(values) for split, values in sorted(split_products.items())},
        "assumed_zero_days_by_split": dict(sorted(zero_counts.items())),
        "rejected_window_reason_occurrences": dict(sorted(rejection_reasons.items())),
        "rejected_window_reason_occurrences_by_split": {
            split: dict(sorted(rejection_reasons_by_split[split].items()))
            for split in ("train", "validation", "test")
        },
        "assumed_zero_rates_by_split": {
            split: {
                "history": round(
                    zero_counts[f"{split}_history_assumed_zero_days"] / (split_counts[split] * HISTORY_DAYS), 6
                ) if split_counts[split] else None,
                "target": round(
                    zero_counts[f"{split}_target_assumed_zero_days"] / (split_counts[split] * 28), 6
                ) if split_counts[split] else None,
            }
            for split in ("train", "validation", "test")
        },
        "readiness": {
            "minimum_train_window_count_met": split_counts["train"] >= 20,
            "has_temporal_validation": split_counts["validation"] > 0,
            "has_temporal_test": split_counts["test"] > 0,
            "independent_source_evaluation": False,
            "training_status": (
                "blocked_no_temporal_validation"
                if not split_counts["validation"] else "not_started"
            ),
            "service_promotion": "not_allowed_by_this_dataset_preparation_step",
        },
    }
    return windows, summary


def write_dataset(sales_path: Path, inventory_path: Path, out: Path, boundary: str) -> dict:
    if out.exists():
        raise FileExistsError(f"output already exists: {out}")
    windows, report = build_windows(sales_path, inventory_path, boundary)
    out.mkdir(parents=True, exist_ok=False)
    with (out / "windows.csv").open("x", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=WINDOW_FIELDS)
        writer.writeheader()
        writer.writerows(windows)
    report["window_rows_sha256"] = file_hash(out / "windows.csv")
    report["builder_sha256"] = file_hash(Path(__file__))
    with (out / "report.json").open("x", encoding="utf-8") as target:
        json.dump(report, target, indent=2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sales", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--inventory-boundary", choices=("inclusive", "exclusive"), required=True)
    args = parser.parse_args()
    report = write_dataset(args.sales, args.inventory, args.out, args.inventory_boundary)
    print(json.dumps({
        "out": str(args.out),
        "accepted_windows_by_split": report["accepted_windows_by_split"],
        "series_by_split": report["series_by_split"],
        "readiness": report["readiness"],
    }, indent=2))


if __name__ == "__main__":
    main()
