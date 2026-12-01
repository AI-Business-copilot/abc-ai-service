"""Audit offline coverage and anonymized date identifiers in the ARHyMST dataset."""

import argparse
import csv
import hashlib
import io
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from hm_data import file_hash

SOURCE_URL = "https://zenodo.org/records/20788609"
ARTICLE_URL = "https://doi.org/10.1371/journal.pone.0356990"
SOURCE_MD5 = "4c2c14600f4a69722b7e15c8501f433a"
REQUIRED_COLUMNS = ("PERSON_PUBLIC_KEY", "DATE", "CHANNEL", "PRODUCT_CATEGORY")
OPTIONAL_COLUMNS = ("GENDER", "AGE_GROUP")
CHANNELS = ("OFFLINE", "ONLINE", "UNKNOWN")
CSV_NAME = re.compile(r"Data/transactions_part_\d+\.csv\Z")
DATE_CODE = re.compile(r"D(\d{3})\Z")


def archive_hashes(path: Path) -> tuple[str, str]:
    sha256, md5 = hashlib.sha256(), hashlib.md5()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            sha256.update(block)
            md5.update(block)
    return sha256.hexdigest(), md5.hexdigest()


def audit_archive(path: Path) -> dict:
    sha256, md5 = archive_hashes(path)
    if md5 != SOURCE_MD5:
        raise ValueError("archive MD5 does not match the published Zenodo version")

    files = []
    blank_rows = 0
    incomplete_rows = 0
    incomplete_fields = Counter()
    missing_person_rows = Counter()
    basket_keyed_rows = 0
    row_counts = Counter()
    raw_category_counts = Counter()
    date_codes = set()
    dates_by_channel = defaultdict(set)
    category_dates_by_channel = defaultdict(set)
    date_order_decreases = {}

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
            files.append({"name": info.filename, "uncompressed_bytes": info.file_size})
            previous_date_number = None
            first_file_date_code = None
            last_file_date_code = None
            date_order_decreases[info.filename] = 0
            with archive.open(info) as raw:
                with io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as source:
                    reader = csv.DictReader(source)
                    if reader.fieldnames is None:
                        raise ValueError(f"{info.filename}: missing CSV header")
                    if len(reader.fieldnames) != len(set(reader.fieldnames)):
                        raise ValueError(f"{info.filename}: duplicate CSV columns")
                    missing = set(REQUIRED_COLUMNS) - set(reader.fieldnames)
                    extra = set(reader.fieldnames) - set(REQUIRED_COLUMNS + OPTIONAL_COLUMNS)
                    if missing or extra:
                        raise ValueError(
                            f"{info.filename}: invalid columns; missing={sorted(missing)}, "
                            f"extra={sorted(extra)}"
                        )

                    rows, file_blank_rows, file_incomplete_rows = 0, 0, 0
                    for line, row in enumerate(reader, 2):
                        if None in row:
                            raise ValueError(f"{info.filename}:{line}: extra CSV fields")
                        if all(value is None or not value.strip() for value in row.values()):
                            blank_rows += 1
                            file_blank_rows += 1
                            continue
                        missing = [
                            column for column in ("DATE", "CHANNEL", "PRODUCT_CATEGORY")
                            if row[column] is None or not row[column].strip()
                        ]
                        if missing:
                            incomplete_rows += 1
                            file_incomplete_rows += 1
                            incomplete_fields.update(missing)
                            continue
                        person = (row["PERSON_PUBLIC_KEY"] or "").strip()
                        date_code = row["DATE"].strip()
                        channel = row["CHANNEL"].strip()
                        category = row["PRODUCT_CATEGORY"].strip()
                        match = DATE_CODE.fullmatch(date_code)
                        if not match:
                            raise ValueError(f"{info.filename}:{line}: invalid anonymized DATE code")
                        if channel not in CHANNELS:
                            raise ValueError(f"{info.filename}:{line}: invalid CHANNEL")

                        date_number = int(match.group(1))
                        if previous_date_number is not None and date_number < previous_date_number:
                            date_order_decreases[info.filename] += 1
                        previous_date_number = date_number
                        if first_file_date_code is None:
                            first_file_date_code = date_code
                        last_file_date_code = date_code
                        date_codes.add(date_code)
                        dates_by_channel[channel].add(date_code)
                        category_dates_by_channel[(channel, category)].add(date_code)
                        raw_category_counts[(channel, category)] += 1
                        row_counts[channel] += 1
                        rows += 1
                        if person:
                            basket_keyed_rows += 1
                        else:
                            missing_person_rows[channel] += 1

                    files[-1]["rows"] = rows
                    files[-1]["blank_rows"] = file_blank_rows
                    files[-1]["incomplete_rows"] = file_incomplete_rows
                    files[-1]["first_date_code"] = first_file_date_code
                    files[-1]["last_date_code"] = last_file_date_code
                    files[-1]["columns"] = reader.fieldnames

    if file_hash(path) != sha256:
        raise ValueError("archive changed during the audit")
    if not date_codes:
        raise ValueError("archive contains no transaction rows")

    date_numbers = sorted(int(DATE_CODE.fullmatch(code).group(1)) for code in date_codes)
    first_code, last_code = date_numbers[0], date_numbers[-1]
    date_gaps = [
        f"D{number:03d}" for number in range(first_code, last_code + 1)
        if f"D{number:03d}" not in date_codes
    ]
    categories = sorted({category for _, category in raw_category_counts})
    row_counts_total = sum(row_counts.values())

    return {
        "source_url": SOURCE_URL,
        "article_url": ARTICLE_URL,
        "zenodo_license": "CC BY 4.0",
        "archive_md5": md5,
        "archive_sha256": sha256,
        "archive_files": files,
        "blank_csv_rows": blank_rows,
        "incomplete_required_field_rows": incomplete_rows,
        "incomplete_required_fields": dict(sorted(incomplete_fields.items())),
        "raw_product_category_rows": row_counts_total,
        "basket_keyed_product_category_rows": basket_keyed_rows,
        "rows_missing_person_key": dict(sorted(missing_person_rows.items())),
        "published_basket_counts": {
            "total": 2636756,
            "OFFLINE": 2631713,
            "ONLINE": 5043,
            "basis": "reported in the accompanying paper; not recomputed by this row-level audit",
        },
        "channels": {
            channel: {
                "rows": row_counts[channel],
                "row_share": round(row_counts[channel] / row_counts_total, 6),
                "distinct_date_codes": len(dates_by_channel[channel]),
            }
            for channel in CHANNELS
        },
        "date_codes": {
            "distinct": len(date_codes),
            "first_numeric_code": f"D{first_code:03d}",
            "last_numeric_code": f"D{last_code:03d}",
            "missing_numeric_codes_within_range": date_gaps,
            "out_of_order_transitions_by_file": date_order_decreases,
            "calendar_mapping": "not provided; public README describes DATE as anonymized identifier",
            "chronological_order_verified": False,
        },
        "categories": categories,
        "category_coverage_by_channel": {
            channel: {
                category: {
                    "raw_rows": raw_category_counts[(channel, category)],
                    "distinct_date_codes": len(category_dates_by_channel[(channel, category)]),
                }
                for category in categories
                if raw_category_counts[(channel, category)]
            }
            for channel in CHANNELS
        },
        "interpretation": {
            "row_grain": "one observed product-category occurrence in a transaction record",
            "basket_key": ["PERSON_PUBLIC_KEY", "DATE", "CHANNEL"],
            "offline_share_basis": "raw product-category rows; not revenue, unit sales or market share",
            "missing_category_on_date": "not evidence of zero demand; no complete assortment-day panel is supplied",
            "basket_deduplication": "not performed; published basket counts are source-reported aggregates",
        },
    }


def run(archive: Path, out: Path) -> dict:
    if out.exists():
        raise FileExistsError(f"output already exists: {out}")
    report = audit_archive(archive)
    report["audit_code_sha256"] = file_hash(Path(__file__))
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
        "raw_product_category_rows": report["raw_product_category_rows"],
        "channels": report["channels"],
        "date_codes": report["date_codes"],
        "categories": len(report["categories"]),
    }, indent=2))


if __name__ == "__main__":
    main()
