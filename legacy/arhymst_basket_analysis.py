"""Analyze observed offline category baskets in the ARHyMST archive."""

import argparse
import csv
import itertools
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from arhymst_audit import (
    ARTICLE_URL,
    CHANNELS,
    CSV_NAME,
    DATE_CODE,
    REQUIRED_COLUMNS,
    SOURCE_MD5,
    archive_hashes,
)
from hm_data import file_hash


def analyze_archive(path: Path) -> dict:
    sha256, md5 = archive_hashes(path)
    if md5 != SOURCE_MD5:
        raise ValueError("archive MD5 does not match the published Zenodo version")

    date_series = []
    category_basket_counts = Counter()
    category_date_coverage = defaultdict(set)
    pair_basket_counts = Counter()
    quality = Counter()
    current_date_code = None
    previous_date_number = None
    baskets = {}

    def finish_date():
        if current_date_code is None:
            return

        day_category_counts = Counter()
        day_pair_counts = Counter()
        known_baskets = 0
        for categories in baskets.values():
            if not categories:
                continue
            known_baskets += 1
            day_category_counts.update(categories)
            for pair in itertools.combinations(sorted(categories), 2):
                day_pair_counts[pair] += 1

        for category, count in day_category_counts.items():
            category_basket_counts[category] += count
            category_date_coverage[category].add(current_date_code)
        pair_basket_counts.update(day_pair_counts)
        date_series.append({
            "date_code": current_date_code,
            "identifiable_offline_baskets": len(baskets),
            "baskets_with_observed_category": known_baskets,
            "baskets_without_observed_category": len(baskets) - known_baskets,
            "rows_missing_person_key": quality[("missing_person", current_date_code)],
            "rows_missing_category": quality[("missing_category", current_date_code)],
            "observed_category_baskets": dict(sorted(day_category_counts.items())),
        })

    with zipfile.ZipFile(path) as archive:
        csv_infos = sorted(
            (info for info in archive.infolist() if CSV_NAME.fullmatch(info.filename)),
            key=lambda info: info.filename,
        )
        if not csv_infos:
            raise ValueError("archive contains no Data/transactions_part_*.csv files")
        unexpected = [
            info.filename for info in archive.infolist()
            if info.file_size and not CSV_NAME.fullmatch(info.filename)
        ]
        if unexpected:
            raise ValueError(f"archive contains unexpected data files: {unexpected}")

        for info in csv_infos:
            with archive.open(info) as raw:
                with io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as source:
                    reader = csv.DictReader(source)
                    if reader.fieldnames is None:
                        raise ValueError(f"{info.filename}: missing CSV header")
                    if len(reader.fieldnames) != len(set(reader.fieldnames)):
                        raise ValueError(f"{info.filename}: duplicate CSV columns")
                    allowed_columns = set(REQUIRED_COLUMNS) | {"GENDER", "AGE_GROUP"}
                    missing = set(REQUIRED_COLUMNS) - set(reader.fieldnames)
                    extra = set(reader.fieldnames) - allowed_columns
                    if missing or extra:
                        raise ValueError(
                            f"{info.filename}: invalid columns; missing={sorted(missing)}, "
                            f"extra={sorted(extra)}"
                        )

                    for line, row in enumerate(reader, 2):
                        if None in row:
                            raise ValueError(f"{info.filename}:{line}: extra CSV fields")
                        if all(value is None or not value.strip() for value in row.values()):
                            quality["blank_rows"] += 1
                            continue
                        date_code = (row["DATE"] or "").strip()
                        channel = (row["CHANNEL"] or "").strip()
                        category = (row["PRODUCT_CATEGORY"] or "").strip()
                        person = (row["PERSON_PUBLIC_KEY"] or "").strip()

                        if not date_code or not channel:
                            quality["rows_without_date_or_channel"] += 1
                            continue
                        match = DATE_CODE.fullmatch(date_code)
                        if not match:
                            raise ValueError(f"{info.filename}:{line}: invalid anonymized DATE code")
                        if channel not in CHANNELS:
                            raise ValueError(f"{info.filename}:{line}: invalid CHANNEL")

                        date_number = int(match.group(1))
                        if previous_date_number is not None and date_number < previous_date_number:
                            raise ValueError(
                                f"{info.filename}:{line}: date codes are not globally ordered"
                            )
                        if date_code != current_date_code:
                            finish_date()
                            current_date_code = date_code
                            baskets = {}
                        previous_date_number = date_number

                        if channel != "OFFLINE":
                            continue
                        quality["offline_rows"] += 1
                        if not category:
                            quality["missing_category"] += 1
                            quality[("missing_category", date_code)] += 1
                        if not person:
                            quality["missing_person"] += 1
                            quality[("missing_person", date_code)] += 1
                            continue
                        baskets.setdefault(person, set())
                        if category:
                            baskets[person].add(category)

    finish_date()
    if file_hash(path) != sha256:
        raise ValueError("archive changed during the analysis")

    total_baskets = sum(day["identifiable_offline_baskets"] for day in date_series)
    known_baskets = sum(day["baskets_with_observed_category"] for day in date_series)
    unclassified_baskets = total_baskets - known_baskets
    categories = [
        {
            "category": category,
            "baskets": count,
            "penetration_pct_of_baskets_with_observed_category": round(
                count / known_baskets * 100, 4
            ) if known_baskets else None,
            "date_code_coverage": len(category_date_coverage[category]),
        }
        for category, count in sorted(
            category_basket_counts.items(), key=lambda item: (-item[1], item[0])
        )
    ]
    category_pairs = [
        {
            "category_a": pair[0],
            "category_b": pair[1],
            "baskets": count,
            "penetration_pct_of_baskets_with_observed_category": round(
                count / known_baskets * 100, 4
            ) if known_baskets else None,
        }
        for pair, count in sorted(
            pair_basket_counts.items(), key=lambda item: (-item[1], item[0])
        )
    ]

    return {
        "source_url": "https://zenodo.org/records/20788609",
        "basket_key_source_url": "https://zenodo.org/records/20788609/files/README.md?download=1",
        "article_url": ARTICLE_URL,
        "archive_md5": md5,
        "archive_sha256": sha256,
        "basket_key": ["PERSON_PUBLIC_KEY", "DATE", "CHANNEL"],
        "channel_analyzed": "OFFLINE",
        "row_grain": "one observed product-category occurrence; repeated categories are deduplicated per basket",
        "date_code_semantics": "anonymized identifiers; calendar dates and intervals are not provided",
        "quality": {
            "offline_rows": quality["offline_rows"],
            "offline_rows_with_observed_category": (
                quality["offline_rows"] - quality["missing_category"]
            ),
            "offline_rows_missing_person_key": quality["missing_person"],
            "offline_rows_missing_category": quality["missing_category"],
            "rows_missing_date_or_channel_skipped": quality["rows_without_date_or_channel"],
            "blank_rows_skipped": quality["blank_rows"],
            "identifiable_offline_baskets": total_baskets,
            "baskets_with_observed_category": known_baskets,
            "baskets_without_observed_category": unclassified_baskets,
            "published_offline_baskets": 2631713,
            "published_count_comparison": {
                "identifiable_keys_match_published": total_baskets == 2631713,
                "keys_with_observed_category_match_published": known_baskets == 2631713,
                "interpretation": (
                    f"the published count matches keys with an observed category, "
                    f"but {unclassified_baskets} additional complete keys have no observed category"
                ) if unclassified_baskets else (
                    "compare derived keys with the published aggregate; a match "
                    "does not independently validate the source definition"
                ),
            },
        },
        "categories": categories,
        "basket_cooccurrence_pairs": category_pairs,
        "date_code_series": date_series,
        "interpretation_limits": [
            "Basket counts and category penetration describe this Montenegro dataset, not Vietnamese stores.",
            "Date-code order does not establish calendar spacing, seasonality, or a zero-sales day.",
            "Category absence in a basket or date code is not proof of zero demand; no complete assortment panel is supplied.",
            "There are no SKU quantities, revenue, or store identifiers; this is not a store-level demand forecast.",
            "Category penetration percentages may sum above 100% because a basket can contain multiple categories.",
        ],
    }


def run(archive: Path, out: Path) -> dict:
    if out.exists():
        raise FileExistsError(f"output already exists: {out}")
    report = analyze_archive(archive)
    report["analysis_code_sha256"] = file_hash(Path(__file__))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as target:
        json.dump(report, target, indent=2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.archive, args.out)
    print(json.dumps({
        "out": str(args.out),
        "quality": report["quality"],
        "categories": len(report["categories"]),
        "date_codes": len(report["date_code_series"]),
        "category_pairs": len(report["basket_cooccurrence_pairs"]),
    }, indent=2))


if __name__ == "__main__":
    main()
