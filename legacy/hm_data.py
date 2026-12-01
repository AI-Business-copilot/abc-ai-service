"""Prepare a bounded, reproducible H&M transaction-line benchmark."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

from sampling import stratified_sample


GARMENT_GROUPS = {
    "Garment Upper body", "Garment Lower body", "Garment Full body",
    "Underwear", "Underwear/nightwear", "Nightwear", "Swimwear", "Socks & Tights",
}
CHANNELS = ("1", "2")


def iso_day(value: str) -> date:
    parsed = date.fromisoformat(value)
    if parsed.isoformat() != value:
        raise ValueError(f"date must use YYYY-MM-DD: {value!r}")
    return parsed


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def excluded_products(datasets: tuple, target: str) -> tuple:
    id_column = {"recorded_transaction_lines": "article_id", "recorded_purchase_events": "product_id"}[target]
    products, provenance = set(), []
    for dataset in datasets:
        manifest_path = dataset / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["target"] != target or file_hash(dataset / "daily.csv") != manifest["normalized_sha256"]:
            raise ValueError(f"excluded dataset target or checksum mismatch: {dataset}")
        local = set()
        with (dataset / "daily.csv").open(encoding="utf-8", newline="") as source:
            reader = csv.DictReader(source)
            if id_column not in (reader.fieldnames or []):
                raise ValueError(f"excluded dataset lacks product identifier: {dataset}")
            for row in reader:
                if not row[id_column]:
                    raise ValueError(f"excluded dataset contains empty product identifier: {dataset}")
                local.add(row[id_column])
        products.update(local)
        provenance.append({"manifest_sha256": file_hash(manifest_path),
                           "daily_sha256": manifest["normalized_sha256"], "products": len(local)})
    return products, provenance


def prepare(transactions: Path, articles: Path, out: Path, train_end: date,
            validation_end: date, test_end: date, limit: int, selection: str = "top",
            exclude_data: tuple = ()) -> dict:
    if not train_end < validation_end < test_end:
        raise ValueError("split endpoints must be strictly increasing")
    if limit < 1:
        raise ValueError("limit must be positive")
    if out.exists():
        raise FileExistsError(f"output already exists: {out}")

    with articles.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not {"article_id", "product_group_name"} <= set(reader.fieldnames or []):
            raise ValueError("articles file is missing required columns")
        allowed = {row["article_id"] for row in reader if row["product_group_name"] in GARMENT_GROUPS}
    if not allowed:
        raise ValueError("no eligible garments in articles file")

    counts = Counter()
    first = {}
    coverage = {channel: set() for channel in CHANNELS}
    dates = {}
    total = 0
    with transactions.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not {"t_dat", "article_id", "sales_channel_id"} <= set(reader.fieldnames or []):
            raise ValueError("transactions file is missing required columns")
        for row in reader:
            total += 1
            text = row["t_dat"]
            if text not in dates:
                dates[text] = iso_day(text)
            day = dates[text]
            channel = row["sales_channel_id"]
            if channel not in coverage:
                raise ValueError(f"unexpected sales channel: {channel!r}")
            coverage[channel].add(day)
            article = row["article_id"]
            if article in allowed and day <= train_end:
                key = (channel, article)
                counts[key] += 1
                first[key] = min(first.get(key, day), day)
    if not dates or test_end > max(dates.values()) or train_end < min(dates.values()):
        raise ValueError("split endpoints fall outside the transaction date range")
    excluded, exclusion_sources = excluded_products(exclude_data, "recorded_transaction_lines")
    # Each selected series needs 28 days of history and 28 days of train labels.
    eligible = [key for key in counts if key[1] not in excluded and (train_end - first[key]).days + 1 >= 56]
    if selection not in ("top", "stratified"):
        raise ValueError("unknown selection")
    for channel in CHANNELS:
        if not any(key[0] == channel for key in eligible):
            raise ValueError(f"no eligible training series for channel {channel}")
    strata, sampling_summary = {}, {}
    if selection == "stratified":
        strata, sampling_summary = stratified_sample({key: counts[key] for key in eligible},
                                                     first, train_end, limit)
        chosen = set(strata)
    else:
        chosen = set()
        for channel in CHANNELS:
            ranked = sorted((key for key in eligible if key[0] == channel),
                            key=lambda key: (-counts[key], key[1]))
            chosen.update(ranked[:limit])

    daily = Counter()
    with transactions.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            key = (row["sales_channel_id"], row["article_id"])
            if key in chosen:
                day = dates[row["t_dat"]]
                if first[key] <= day <= test_end:
                    daily[(key, day)] += 1

    out.mkdir(parents=True, exist_ok=False)
    normalized = out / "daily.csv"
    with normalized.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(("channel", "article_id", "date", "transaction_lines"))
        for key in sorted(chosen):
            day = first[key]
            while day <= test_end:
                value = daily[(key, day)] if day in coverage[key[0]] else ""
                writer.writerow((key[0], key[1], day.isoformat(), value))
                day += timedelta(days=1)
    if strata:
        with (out / "strata.csv").open("w", encoding="utf-8", newline="") as target:
            writer = csv.writer(target)
            writer.writerow(("channel", "series_id", "stratum"))
            writer.writerows((key[0], key[1], strata[key]) for key in sorted(strata))

    manifest = {
        "dataset": "H&M Personalized Fashion Recommendations",
        "target": "recorded_transaction_lines",
        "source_transaction_sha256": file_hash(transactions),
        "source_articles_sha256": file_hash(articles),
        "normalized_sha256": file_hash(normalized),
        "source_rows": total,
        "source_date_min": min(dates.values()).isoformat(),
        "source_date_max": max(dates.values()).isoformat(),
        "train_end": train_end.isoformat(),
        "validation_end": validation_end.isoformat(),
        "test_end": test_end.isoformat(),
        "series_per_channel_limit": limit,
        "selected_series_per_channel": {c: sum(key[0] == c for key in chosen) for c in CHANNELS},
        "channel_days_without_transactions": {
            c: sum(min(dates.values()) + timedelta(days=i) not in coverage[c]
                   for i in range((test_end - min(dates.values())).days + 1))
            for c in CHANNELS
        },
        "garment_groups": sorted(GARMENT_GROUPS),
        "selection": ("highest transaction-line counts through train_end, per channel; ties by article_id"
                      if selection == "top" else
                      "train-only terciles by recorded lines per calendar day since first line; "
                      "ties by article_id; evenly spaced deterministic sample within each stratum"),
        "missing_and_zero_policy": (
            "After first observed training transaction, no SKU line on a day with any channel "
            "transaction is zero recorded lines, not proof of availability. Days with no "
            "transactions in the entire channel are unknown. Source completeness is unverified."
        ),
        "limitations": [
            "No store identifier or inventory; recorded lines are not uncensored demand.",
            "Quantity, returns, completeness, channel labels, geography and reuse rights require source verification.",
            ("Selection favors high-volume training SKUs; results do not represent all SKUs."
             if selection == "top" else
             "Stratified deterministic sample is not a representative random sample."),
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
    parser.add_argument("--transactions", type=Path, required=True)
    parser.add_argument("--articles", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-end", type=iso_day, required=True)
    parser.add_argument("--validation-end", type=iso_day, required=True)
    parser.add_argument("--test-end", type=iso_day, required=True)
    parser.add_argument("--series-per-channel", type=int, default=100)
    parser.add_argument("--selection", choices=("top", "stratified"), default="top")
    parser.add_argument("--exclude-data", type=Path, nargs="+", default=[])
    args = parser.parse_args()
    manifest = prepare(args.transactions, args.articles, args.out, args.train_end,
                       args.validation_end, args.test_end, args.series_per_channel, args.selection,
                       tuple(args.exclude_data))
    print(f"Prepared {manifest['selected_series_per_channel']} series in {args.out}")


if __name__ == "__main__":
    main()
