"""Audit the published Mendeley storefront sample without imputing sales or stock."""

import argparse
import bisect
import csv
import json
from collections import Counter, defaultdict
from datetime import timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path

from hm_data import file_hash, iso_day

SALES_SHA256 = "da4763939baed1f46bfca7e893f9512a0294544494b1e794e5b8f2c59efbd2a1"
INVENTORY_SHA256 = "c765678a26c2d024e8300b8f5b4a67cb2e2bde6e24213f202914557d000ce37d"
KEY_COLUMNS = ("Store", "Product No", "Sales Channel")
SALES_COLUMNS = (*KEY_COLUMNS, "Transaction Date", "Qty Sold", "Is Return", "Number of Transactions")
INVENTORY_COLUMNS = (*KEY_COLUMNS, "Start Date", "End Date", "Qty on hand", "Store Type", "Product Division")
HORIZONS = (7, 14, 28)


def read_csv(path: Path, columns: tuple):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or any(column not in reader.fieldnames for column in columns):
            raise ValueError(f"{path.name}: missing required columns")
        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f"{path.name}: duplicate columns")
        for line, row in enumerate(reader, 2):
            if None in row or any(row[column] is None or not row[column].strip() for column in columns):
                raise ValueError(f"{path.name}:{line}: missing or extra fields")
            yield line, row


def number(text: str, path: Path, line: int, column: str) -> Decimal:
    try:
        value = Decimal(text)
    except InvalidOperation as error:
        raise ValueError(f"{path.name}:{line}: invalid {column}") from error
    if not value.is_finite():
        raise ValueError(f"{path.name}:{line}: non-finite {column}")
    return value


def key_for(row: dict) -> tuple:
    return tuple(row[column] for column in KEY_COLUMNS)


def load_inventory(path: Path) -> tuple:
    intervals = defaultdict(list)
    counts = Counter({name: 0 for name in (
        "rows", "zero_quantity_rows", "negative_quantity_rows", "open_end_rows",
        "overlapping_intervals_inclusive", "gaps_between_intervals_inclusive")})
    divisions, store_types = Counter(), Counter()
    for line, row in read_csv(path, INVENTORY_COLUMNS):
        start, end = iso_day(row["Start Date"]), iso_day(row["End Date"])
        if end < start:
            raise ValueError(f"{path.name}:{line}: inventory end precedes start")
        qty = number(row["Qty on hand"], path, line, "Qty on hand")
        intervals[key_for(row)].append((start, end, qty))
        counts["rows"] += 1
        counts["zero_quantity_rows"] += qty == 0
        counts["negative_quantity_rows"] += qty < 0
        counts["open_end_rows"] += row["End Date"] == "9999-12-31"
        divisions[row["Product Division"]] += 1
        store_types[row["Store Type"]] += 1
    if not intervals:
        raise ValueError("inventory has no rows")
    index = {}
    for key, records in intervals.items():
        records.sort()
        starts, max_ends = [], []
        furthest = None
        for start, end, _ in records:
            if furthest is not None:
                counts["overlapping_intervals_inclusive"] += start <= furthest
                counts["gaps_between_intervals_inclusive"] += (start - furthest).days > 1
            furthest = max(furthest, end) if furthest is not None else end
            starts.append(start)
            max_ends.append(furthest)
        index[key] = (records, starts, max_ends)
    return index, {"counts": dict(counts), "store_product_channel_pairs": len(index),
                   "divisions": dict(sorted(divisions.items())),
                   "store_types": dict(sorted(store_types.items()))}


def match_inventory(index: dict, key: tuple, day, inclusive: bool) -> str:
    if key not in index:
        return "missing"
    records, starts, max_ends = index[key]
    i = bisect.bisect_right(starts, day) - 1
    matches = []
    while i >= 0 and max_ends[i] >= day:
        start, end, qty = records[i]
        if start <= day and (day <= end if inclusive else day < end):
            matches.append(qty)
        i -= 1
    if not matches:
        return "missing"
    if len(matches) > 1:
        return "ambiguous"
    return "positive" if matches[0] > 0 else "nonpositive"


def load_sales(path: Path, inventory: dict) -> tuple:
    positive = defaultdict(dict)
    positive_rows = Counter()
    counts = Counter({name: 0 for name in (
        "rows", "return_rows", "negative_quantity_rows", "zero_quantity_rows",
        "non_integer_quantity_rows", "rows_with_multiple_transactions",
        "return_positive_quantity_rows", "nonreturn_negative_quantity_rows",
        "duplicate_store_product_channel_day_rows", "positive_nonreturn_rows")})
    dates_by_store, dates = defaultdict(set), set()
    pairs, sale_keys = set(), set()
    for line, row in read_csv(path, SALES_COLUMNS):
        key, day = key_for(row), iso_day(row["Transaction Date"])
        qty = number(row["Qty Sold"], path, line, "Qty Sold")
        transactions = number(row["Number of Transactions"], path, line, "Number of Transactions")
        if row["Is Return"] not in ("0", "1") or transactions < 0 or transactions != int(transactions):
            raise ValueError(f"{path.name}:{line}: invalid return flag or transaction count")
        counts["rows"] += 1
        counts["return_rows"] += row["Is Return"] == "1"
        counts["negative_quantity_rows"] += qty < 0
        counts["zero_quantity_rows"] += qty == 0
        counts["return_positive_quantity_rows"] += row["Is Return"] == "1" and qty > 0
        counts["nonreturn_negative_quantity_rows"] += row["Is Return"] == "0" and qty < 0
        counts["non_integer_quantity_rows"] += qty != int(qty)
        counts["rows_with_multiple_transactions"] += transactions > 1
        pairs.add(key)
        dates.add(day)
        dates_by_store[key[0]].add(day)
        daily_key = (key, day)
        counts["duplicate_store_product_channel_day_rows"] += daily_key in sale_keys
        sale_keys.add(daily_key)
        if row["Is Return"] == "0" and qty > 0:
            counts["positive_nonreturn_rows"] += 1
            positive[key][day] = True
            positive_rows[daily_key] += 1
    if not dates:
        raise ValueError("sales has no rows")
    first, last = min(dates), max(dates)
    span = (last - first).days + 1
    alignment = {boundary: Counter({f"{category}_{kind}": 0
                                    for category in ("missing", "ambiguous", "positive", "nonpositive")
                                    for kind in ("rows", "days")})
                 for boundary in ("inclusive", "exclusive")}
    matches = defaultdict(dict)
    for key, days in positive.items():
        for day in days:
            for boundary, inclusive in (("inclusive", True), ("exclusive", False)):
                category = match_inventory(inventory, key, day, inclusive)
                alignment[boundary][f"{category}_days"] += 1
                alignment[boundary][f"{category}_rows"] += positive_rows[(key, day)]
                if inclusive:
                    matches[key][day] = category
    positive_day_distribution = Counter({name: 0 for name in ("1", "2", "3-7", "8-27", "28+")})
    max_consecutive = 0
    for days in positive.values():
        length = len(days)
        bucket = str(length) if length < 3 else "3-7" if length < 8 else "8-27" if length < 28 else "28+"
        positive_day_distribution[bucket] += 1
        previous, consecutive = None, 0
        for day in sorted(days):
            consecutive = consecutive + 1 if previous is not None and (day - previous).days == 1 else 1
            max_consecutive = max(max_consecutive, consecutive)
            previous = day
    coverage = [len(days) for days in dates_by_store.values()]
    return positive, matches, {
        "counts": dict(counts), "first_date": first.isoformat(), "last_date": last.isoformat(),
        "calendar_days": span, "dates_with_any_sales_row": len(dates),
        "dates_without_any_sales_row": span - len(dates), "stores": len(dates_by_store),
        "store_dates_with_any_sales_row": sum(coverage),
        "store_dates_without_any_sales_row_in_global_span": span * len(coverage) - sum(coverage),
        "store_product_channel_pairs": len(pairs),
        "pairs_without_any_inventory_interval": len(pairs - set(inventory)),
        "positive_nonreturn_store_product_channel_days": sum(len(days) for days in positive.values()),
        "positive_days_per_pair_distribution": dict(positive_day_distribution),
        "maximum_consecutive_positive_days_per_pair": max_consecutive,
        "positive_nonreturn_alignment": {name: dict(value) for name, value in alignment.items()},
    }, first, last


def observed_windows(positive: dict, inventory_matches: dict, last) -> dict:
    results = {
        horizon: {"observed_positive_only": 0, "observed_positive_with_positive_inventory": 0,
                  "series": set(), "products": set(), "stores": set(), "origins": set(),
                  "inventory_series": set(), "inventory_products": set(), "inventory_stores": set(),
                  "inventory_origins": set()}
        for horizon in HORIZONS
    }
    for key, days in positive.items():
        consecutive, previous = 0, None
        for as_of in sorted(days):
            consecutive = consecutive + 1 if previous is not None and (as_of - previous).days == 1 else 1
            previous = as_of
            if consecutive < 28:
                continue
            history = [as_of - timedelta(days=i) for i in range(28)]
            for horizon in HORIZONS:
                if as_of + timedelta(days=horizon + 1) > last:
                    continue
                target = [as_of + timedelta(days=i) for i in range(2, horizon + 2)]
                if not all(day in days for day in target):
                    continue
                item = results[horizon]
                item["observed_positive_only"] += 1
                item["series"].add(key)
                item["products"].add(key[1])
                item["stores"].add(key[0])
                item["origins"].add(as_of)
                if all(inventory_matches[key][day] == "positive" for day in history + target):
                    item["observed_positive_with_positive_inventory"] += 1
                    item["inventory_series"].add(key)
                    item["inventory_products"].add(key[1])
                    item["inventory_stores"].add(key[0])
                    item["inventory_origins"].add(as_of)
    return {
        str(horizon): {name: len(value) if isinstance(value, set) else value for name, value in item.items()}
        for horizon, item in results.items()
    }


def run(sales: Path, inventory_path: Path, out: Path) -> dict:
    if out.exists():
        raise FileExistsError(f"output already exists: {out}")
    sales_hash, inventory_hash = file_hash(sales), file_hash(inventory_path)
    if sales_hash != SALES_SHA256 or inventory_hash != INVENTORY_SHA256:
        raise ValueError("raw file checksum does not match the published sample previously downloaded")
    inventory, inventory_report = load_inventory(inventory_path)
    positive, matches, sales_report, _, last = load_sales(sales, inventory)
    if file_hash(sales) != sales_hash or file_hash(inventory_path) != inventory_hash:
        raise ValueError("raw files changed during the audit")
    report = {
        "source": "Smith, Jimmy (2026), Retail Transactions and Stocks Data, Mendeley Data, V1",
        "doi": "10.17632/27x8mjm8k4.1", "license": "CC BY 4.0",
        "source_url": "https://data.mendeley.com/datasets/27x8mjm8k4/1",
        "sales_sha256": sales_hash, "inventory_sha256": inventory_hash,
        "audit_code_sha256": file_hash(Path(__file__)),
        "helper_code_sha256": file_hash(Path(__file__).with_name("hm_data.py")),
        "readiness": {
            "transaction_completeness": "unverified",
            "inventory_boundary_and_time_of_day": "unverified",
            "source_country_and_real_or_simulated_origin": "unverified",
            "independent_forecast_evaluation": "not_ready",
        },
        "sales": sales_report, "inventory": inventory_report,
        "next_day_dense_window_feasibility": observed_windows(positive, matches, last),
        "limitations": [
            "The public description does not establish country, collection method, transaction completeness, or stock timing.",
            "No-sale rows and absent inventory are not interpreted as zero or stockout.",
            "Interval endpoint interpretations are sensitivity checks, not verified semantics.",
            "Positive non-return rows are recorded observations, not proof of complete daily POS sales or latent demand.",
            "Dense windows require a recorded positive non-return row on each of the 28 history days and on each target day 2 through horizon+1; day 1 is not required.",
            "Inventory-positive windows additionally require a unique positive-quantity inclusive interval for each required day, not proof of availability all day.",
            "Dense positive-only windows are a selected subset, not an estimate of all valid windows or forecast accuracy.",
            "No model is trained, tested, selected or promoted by this audit.",
        ],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as target:
        json.dump(report, target, indent=2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sales", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.sales, args.inventory, args.out)
    print(f"Source audit: {args.out}")


if __name__ == "__main__":
    main()
