"""Prepare a purchase-event benchmark from REES46 cosmetics-shop logs."""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from datetime import timedelta
from pathlib import Path

from hm_data import excluded_products, file_hash, iso_day
from sampling import stratified_sample


TIMESTAMP = re.compile(
    r"(\d{4}-\d{2}-\d{2}) ([01]\d|2[0-3]):[0-5]\d:[0-5]\d UTC"
)
EVENT_TYPES = {"view", "cart", "remove_from_cart", "purchase"}
REQUIRED = {"event_time", "event_type", "product_id", "category_code"}
FULL_DAY = (1 << 24) - 1


def rows(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        header = next(reader, None)
        if header is None or len(header) != len(set(header)) or not REQUIRED <= set(header):
            raise ValueError(f"invalid REES46 header in {path}")
        indices = [header.index(name) for name in ("event_time", "event_type", "product_id", "category_code")]
        for line, row in enumerate(reader, 2):
            if len(row) != len(header):
                raise ValueError(f"invalid column count in {path} line {line}")
            yield (row[indices[0]], row[indices[1]], row[indices[2]], row[indices[3]])


def prepare(source_dir: Path, out: Path, train_end, validation_end, test_end, limit: int,
            selection: str = "top", exclude_data: tuple = ()) -> dict:
    if not train_end < validation_end < test_end:
        raise ValueError("split endpoints must be strictly increasing")
    if limit < 1:
        raise ValueError("limit must be positive")
    if out.exists():
        raise FileExistsError(f"output already exists: {out}")
    files = sorted(source_dir.glob("*.csv"))
    if not files:
        raise ValueError(f"no event CSV files in {source_dir}")

    counts = Counter()
    first = {}
    classified = set()
    days = {}
    day_files = defaultdict(set)
    type_counts = Counter()
    categories = Counter()
    date_cache = {}
    for path in files:
        for timestamp, event_type, product, category in rows(path):
            match = TIMESTAMP.fullmatch(timestamp)
            if match is None:
                raise ValueError(f"invalid UTC event timestamp in {path}: {timestamp!r}")
            text, hour = match.groups()
            if text not in date_cache:
                date_cache[text] = iso_day(text)
            day = date_cache[text]
            if event_type not in EVENT_TYPES:
                raise ValueError(f"unexpected event type in {path}: {event_type!r}")
            if not product:
                raise ValueError(f"missing product_id in {path} at {timestamp}")
            stats = days.setdefault(day, {"events": 0, "purchase_events": 0, "hours_mask": 0})
            stats["events"] += 1
            stats["hours_mask"] |= 1 << int(hour)
            day_files[day].add(path.name)
            type_counts[event_type] += 1
            if day <= train_end and category:
                classified.add(product)
            if event_type == "purchase":
                stats["purchase_events"] += 1
                categories[category or "<missing>"] += 1
                if day <= train_end:
                    counts[product] += 1
                    first[product] = min(first.get(product, day), day)

    if not days or train_end < min(days) or test_end > max(days):
        raise ValueError("split endpoints fall outside the event date range")
    excluded, exclusion_sources = excluded_products(exclude_data, "recorded_purchase_events")
    eligible = [
        product for product in counts
        if product not in classified and product not in excluded and (train_end - first[product]).days + 1 >= 56
    ]
    if selection not in ("top", "stratified"):
        raise ValueError("unknown selection")
    strata, sampling_summary = {}, {}
    if selection == "stratified":
        keys = {("online", product): counts[product] for product in eligible}
        first_by_key = {("online", product): first[product] for product in eligible}
        strata, sampling_summary = stratified_sample(keys, first_by_key, train_end, limit)
        chosen = [key[1] for key in sorted(strata)]
    else:
        chosen = sorted(eligible, key=lambda product: (-counts[product], product))[:limit]
    if not chosen:
        raise ValueError("no eligible products with unclassified training events")
    chosen_set = set(chosen)
    daily = Counter()
    selected_categories = Counter()
    for path in files:
        for timestamp, event_type, product, category in rows(path):
            if product in chosen_set and event_type == "purchase":
                day = date_cache[timestamp[:10]]
                if first[product] <= day <= test_end:
                    daily[(product, day)] += 1
                    selected_categories[category or "<missing>"] += 1

    out.mkdir(parents=True, exist_ok=False)
    normalized = out / "daily.csv"
    with normalized.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(("channel", "product_id", "date", "purchase_events"))
        for product in chosen:
            day = first[product]
            while day <= test_end:
                stats = days.get(day)
                value = daily[(product, day)] if stats and stats["hours_mask"] == FULL_DAY else ""
                writer.writerow(("online", product, day.isoformat(), value))
                day += timedelta(days=1)
    if strata:
        with (out / "strata.csv").open("w", encoding="utf-8", newline="") as target:
            writer = csv.writer(target)
            writer.writerow(("channel", "series_id", "stratum"))
            writer.writerows((key[0], key[1], strata[key]) for key in sorted(strata))

    coverage = []
    day = min(days)
    while day <= test_end:
        stats = days.get(day, {"events": 0, "purchase_events": 0, "hours_mask": 0})
        coverage.append({
            "date_utc": day.isoformat(),
            "events": stats["events"],
            "purchase_events": stats["purchase_events"],
            "hours_with_events": stats["hours_mask"].bit_count(),
            "source_files": sorted(day_files.get(day, set())),
        })
        day += timedelta(days=1)
    manifest = {
        "dataset": "REES46 eCommerce Events History in Cosmetics Shop",
        "target": "recorded_purchase_events",
        "timezone": "UTC",
        "source_files_sha256": {path.name: file_hash(path) for path in files},
        "normalized_sha256": file_hash(normalized),
        "source_rows": sum(type_counts.values()),
        "event_counts": dict(sorted(type_counts.items())),
        "purchase_category_counts": dict(sorted(categories.items())),
        "selected_purchase_category_counts": dict(sorted(selected_categories.items())),
        "source_date_min": min(days).isoformat(),
        "source_date_max": max(days).isoformat(),
        "train_end": train_end.isoformat(),
        "validation_end": validation_end.isoformat(),
        "test_end": test_end.isoformat(),
        "series_limit": limit,
        "selected_series": len(chosen),
        "selection": ((
            "Top products by purchase events through train_end, ties by product_id; "
            "only products with no category code in any training event are eligible."
        ) if selection == "top" else (
            "Train-only terciles by purchase events per calendar day since first purchase; "
            "ties by product_id; evenly spaced deterministic sample; "
            "only products with no category code in any training event are eligible."
        )),
        "daily_coverage": coverage,
        "missing_and_zero_policy": (
            "After the first training purchase, a day with events in all 24 UTC hours "
            "and no purchase for a selected product is zero recorded purchase events; "
            "other days are unknown. Hourly events do not prove source completeness or availability."
        ),
        "limitations": [
            "Unclassified products from a cosmetics shop are not verified cosmetics.",
            "Each purchase row is one recorded event, not necessarily an order or unit sold.",
            "No event ID to distinguish duplicates from legitimate identical records; rows are not deduplicated.",
            "No inventory, store identifier or confirmed source completeness; no uncensored demand.",
            ("Selection favors high-volume products in training and does not represent all products."
             if selection == "top" else
             "Stratified deterministic sample is not a representative random sample."),
            "Country, purchase-event semantics and reuse rights require source verification.",
        ],
    }
    if strata:
        manifest["strata_sha256"] = file_hash(out / "strata.csv")
        manifest["sampling"] = sampling_summary
    if exclude_data:
        manifest["excluded_products"] = len(excluded)
        manifest["exclusion_sources"] = exclusion_sources
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, required=True, help="directory containing event CSV files")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-end", type=iso_day, required=True)
    parser.add_argument("--validation-end", type=iso_day, required=True)
    parser.add_argument("--test-end", type=iso_day, required=True)
    parser.add_argument("--series-limit", type=int, default=100)
    parser.add_argument("--selection", choices=("top", "stratified"), default="top")
    parser.add_argument("--exclude-data", type=Path, nargs="+", default=[])
    args = parser.parse_args()
    manifest = prepare(args.events, args.out, args.train_end, args.validation_end,
                       args.test_end, args.series_limit, args.selection, tuple(args.exclude_data))
    print(f"Prepared {manifest['selected_series']} product series in {args.out}")


if __name__ == "__main__":
    main()
