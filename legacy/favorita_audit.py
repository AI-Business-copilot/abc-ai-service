"""Audit Favorita daily store-family sales without inferring stock or missing values."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from hm_data import file_hash, iso_day

COLUMNS = ("id", "date", "store_nbr", "family", "sales", "onpromotion")


def audit(path: Path) -> dict:
    dates = {}
    series = {}
    families = defaultdict(Counter)
    family_stores = defaultdict(set)
    stores = set()
    counts = Counter({name: 0 for name in (
        "rows", "zero_sales_rows", "negative_sales_rows", "fractional_sales_rows",
        "duplicate_store_family_day_rows", "positive_promotion_rows")})
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or any(column not in reader.fieldnames for column in COLUMNS):
            raise ValueError(f"{path.name}: missing required columns")
        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f"{path.name}: duplicate columns")
        for line, row in enumerate(reader, 2):
            if None in row or any(row[column] is None or not row[column].strip() for column in COLUMNS):
                raise ValueError(f"{path.name}:{line}: missing or extra fields")
            day_text = row["date"]
            if day_text not in dates:
                dates[day_text] = (iso_day(day_text), len(dates))
            day, day_index = dates[day_text]
            try:
                sales = float(row["sales"])
                promotion = int(row["onpromotion"])
            except ValueError as error:
                raise ValueError(f"{path.name}:{line}: invalid sales or onpromotion") from error
            if not math.isfinite(sales) or promotion < 0:
                raise ValueError(f"{path.name}:{line}: non-finite sales or negative onpromotion")
            store, family = row["store_nbr"], row["family"]
            key = (store, family)
            mask = 1 << day_index
            if key not in series:
                series[key] = [0, day, day]
            item = series[key]
            counts["duplicate_store_family_day_rows"] += bool(item[0] & mask)
            item[0] |= mask
            item[1] = min(item[1], day)
            item[2] = max(item[2], day)
            counts["rows"] += 1
            counts["zero_sales_rows"] += sales == 0
            counts["negative_sales_rows"] += sales < 0
            counts["fractional_sales_rows"] += not sales.is_integer()
            counts["positive_promotion_rows"] += promotion > 0
            families[family]["rows"] += 1
            families[family]["zero_sales_rows"] += sales == 0
            family_stores[family].add(store)
            stores.add(store)
    if not dates:
        raise ValueError("training file has no rows")
    first = min(day for day, _ in dates.values())
    last = max(day for day, _ in dates.values())
    calendar_days = (last - first).days + 1
    missing_within_span = sum((end - start).days + 1 - mask.bit_count()
                              for mask, start, end in series.values())
    return {
        "counts": dict(counts),
        "first_date": first.isoformat(),
        "last_date": last.isoformat(),
        "calendar_days": calendar_days,
        "dates_with_rows": len(dates),
        "dates_without_rows_in_global_span": calendar_days - len(dates),
        "stores": len(stores),
        "families": len(families),
        "store_family_series": len(series),
        "missing_store_family_days_within_observed_span": missing_within_span,
        "series_with_gaps_within_observed_span": sum(
            (end - start).days + 1 != mask.bit_count() for mask, start, end in series.values()),
        "families_summary": {
            family: {**dict(stats), "stores": len(family_stores[family])}
            for family, stats in sorted(families.items())
        },
    }


def run(sales: Path, out: Path) -> dict:
    if out.exists():
        raise FileExistsError(f"output already exists: {out}")
    source_hash = file_hash(sales)
    summary = audit(sales)
    if file_hash(sales) != source_hash:
        raise ValueError("raw file changed during the audit")
    report = {
        "source": "Store Sales - Time Series Forecasting, Corporacion Favorita, Ecuador",
        "source_url": "https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data",
        "sales_sha256": source_hash,
        "audit_code_sha256": file_hash(Path(__file__)),
        "helper_code_sha256": file_hash(Path(__file__).with_name("hm_data.py")),
        "sales": summary,
        "limitations": [
            "The input is user-provided; the checksum identifies this copy, not verified official provenance.",
            "Sales are store-family daily totals, potentially fractional, not SKU-level POS units.",
            "Explicit zero sales are recorded zeros, not proof that the store was open or stock was available.",
            "Missing dates are not imputed or interpreted as zero sales, closed stores or stockouts.",
            "Stock, sales channel and the cause of missing or zero sales are not established by this file.",
            "The audit examines the entire file; no period in this file is claimed to be an untouched holdout.",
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
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.sales, args.out)
    print(f"Source audit: {args.out}")


if __name__ == "__main__":
    main()
