"""Audit POS size mix from observed SKU attributes and in-stock days."""

import argparse
import csv
from collections import defaultdict
from datetime import date
import json
import statistics
from pathlib import Path
import unicodedata


GENDER_ATTRIBUTE_ALIASES = {
    "gender", "audience", "customersegment", "gioitinh", "doituong", "phai",
}
SIZE_ATTRIBUTE_ALIASES = {"size", "sizes", "kichco", "co", "sizehang"}
SIZE_SYSTEM_ATTRIBUTE_ALIASES = {
    "sizesystem", "hesize", "bangsize", "sizechart",
}
GENDER_VALUE_ALIASES = {
    "men": {"nam", "namgioi", "male", "men", "mens"},
    "women": {"nu", "nugioi", "female", "women", "womens", "ladies"},
    "unisex": {"unisex", "phigioitinh"},
}


def _label(value: str) -> str:
    return " ".join(unicodedata.normalize("NFC", value).strip().split())


def _key(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value).replace("đ", "d").replace("Đ", "D")
    return "".join(char for char in decomposed.casefold() if char.isalnum())


def _gender_label(value: str) -> str:
    label = _label(value)
    key = _key(label)
    for canonical, aliases in GENDER_VALUE_ALIASES.items():
        if key in aliases:
            return canonical
    return label.casefold()


def _parse_bool(value: str, field: str) -> bool:
    normalized = value.strip().casefold()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    raise ValueError(f"{field} must be true or false")


def _parse_availability(value: str, field: str):
    normalized = value.strip().casefold()
    if normalized in {"", "unknown", "null", "na"}:
        return None
    return _parse_bool(value, field)


def _required(row: dict, field: str, context: str) -> str:
    value = (row.get(field) or "").strip()
    if not value:
        raise ValueError(f"{context}: {field} is required")
    return value


def _nonnegative_int(value: str, field: str, context: str) -> int:
    try:
        result = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{context}: {field} must be a non-negative integer") from error
    if result < 0:
        raise ValueError(f"{context}: {field} must be a non-negative integer")
    return result


def _dimension(
    attribute_rows: list,
    aliases: set,
    custom_name: str,
    transform,
) -> tuple:
    names = aliases | ({_key(custom_name)} if custom_name else set())
    values = {
        transform(row["attribute_value"])
        for row in attribute_rows
        if _key(row["attribute_name"]) in names and _label(row["attribute_value"])
    }
    if len(values) > 1:
        return None, True
    if not values:
        return None, False
    return next(iter(values)), False


def _read_csv(path: Path, required_columns: set) -> list:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: CSV header is required")
        missing = required_columns - set(reader.fieldnames)
        if missing:
            raise ValueError(f"{path}: missing columns: {', '.join(sorted(missing))}")
        return list(reader)


def analyze(
    variant_rows: list,
    attribute_rows: list,
    metric_rows: list,
    availability_rows: list = None,
    channel: str = "POS",
    gender_attribute_name: str = "",
    size_attribute_name: str = "",
    size_system_attribute_name: str = "",
) -> dict:
    variants = {}
    for index, row in enumerate(variant_rows, 1):
        context = f"variants row {index}"
        business_id = _required(row, "business_id", context)
        variant_id = _required(row, "variant_id", context)
        key = (business_id, variant_id)
        if key in variants:
            raise ValueError(f"{context}: duplicate business_id/variant_id")
        variants[key] = {
            "business_id": business_id,
            "variant_id": variant_id,
            "product_id": _required(row, "product_id", context),
            "category": _label(row.get("category") or "") or "unknown",
            "is_active": _parse_bool(row.get("is_active", "true"), f"{context}: is_active"),
        }

    attributes_by_variant = defaultdict(list)
    orphan_attribute_rows = 0
    for index, row in enumerate(attribute_rows, 1):
        context = f"variant_attributes row {index}"
        business_id = _required(row, "business_id", context)
        variant_id = _required(row, "variant_id", context)
        attribute_name = _required(row, "attribute_name", context)
        attribute_value = _required(row, "attribute_value", context)
        key = (business_id, variant_id)
        if key not in variants:
            orphan_attribute_rows += 1
            continue
        attributes_by_variant[key].append({
            "attribute_name": attribute_name,
            "attribute_value": attribute_value,
        })

    coverage = {
        "variant_count": len(variants),
        "active_variant_count": 0,
        "active_products_with_incomplete_attributes": 0,
        "active_variants_with_gender": 0,
        "active_variants_with_size": 0,
        "active_variants_with_gender_and_size": 0,
        "active_variants_with_conflicting_attributes": 0,
        "active_variants_missing_gender": 0,
        "active_variants_missing_size": 0,
        "product_audience_groups_with_inconsistent_size_systems": 0,
        "orphan_attribute_rows": orphan_attribute_rows,
        "orphan_metric_rows": 0,
        "orphan_availability_rows": 0,
    }
    dimensions_by_variant = {}
    incomplete_products = set()
    for key, variant in variants.items():
        if not variant["is_active"]:
            continue
        coverage["active_variant_count"] += 1
        rows = attributes_by_variant[key]
        gender, gender_conflict = _dimension(
            rows, GENDER_ATTRIBUTE_ALIASES, gender_attribute_name, _gender_label
        )
        size, size_conflict = _dimension(
            rows, SIZE_ATTRIBUTE_ALIASES, size_attribute_name,
            lambda value: _label(value).upper(),
        )
        size_system, size_system_conflict = _dimension(
            rows, SIZE_SYSTEM_ATTRIBUTE_ALIASES, size_system_attribute_name,
            lambda value: _label(value).upper(),
        )
        if gender is not None:
            coverage["active_variants_with_gender"] += 1
        else:
            coverage["active_variants_missing_gender"] += 1
        if size is not None:
            coverage["active_variants_with_size"] += 1
        else:
            coverage["active_variants_missing_size"] += 1
        if gender is not None and size is not None:
            coverage["active_variants_with_gender_and_size"] += 1
        if gender_conflict or size_conflict or size_system_conflict:
            coverage["active_variants_with_conflicting_attributes"] += 1
            incomplete_products.add((variant["business_id"], variant["product_id"]))
            continue
        if gender is None or size is None:
            incomplete_products.add((variant["business_id"], variant["product_id"]))
            continue
        system = size_system or "unspecified"
        dimensions_by_variant[key] = (gender, size, system)

    coverage["active_products_with_incomplete_attributes"] = len(incomplete_products)
    systems_by_product_audience = defaultdict(set)
    for key, variant in variants.items():
        if variant["is_active"] and key in dimensions_by_variant:
            gender, _, system = dimensions_by_variant[key]
            systems_by_product_audience[
                (variant["business_id"], variant["product_id"], gender)
            ].add(system)
    inconsistent_product_audiences = {
        key for key, systems in systems_by_product_audience.items()
        if len(systems) > 1
    }
    coverage["product_audience_groups_with_inconsistent_size_systems"] = len(
        inconsistent_product_audiences
    )
    product_groups = defaultdict(list)
    for key, variant in variants.items():
        product_key = (variant["business_id"], variant["product_id"])
        gender, size, system = dimensions_by_variant.get(key, (None, None, None))
        audience_key = (variant["business_id"], variant["product_id"], gender)
        if (
            not variant["is_active"]
            or product_key in incomplete_products
            or key not in dimensions_by_variant
            or audience_key in inconsistent_product_audiences
        ):
            continue
        group_key = (
            variant["business_id"],
            variant["product_id"],
            variant["category"],
            gender,
            system,
        )
        product_groups[group_key].append((key, size))

    selected_channel = channel.strip().casefold()
    metrics = {}
    metric_dates = set()
    for index, row in enumerate(metric_rows, 1):
        context = f"daily_metrics row {index}"
        row_channel = _required(row, "channel", context)
        if row_channel.casefold() != selected_channel:
            continue
        business_id = _required(row, "business_id", context)
        variant_id = _required(row, "variant_id", context)
        variant_key = (business_id, variant_id)
        if variant_key not in variants:
            coverage["orphan_metric_rows"] += 1
            continue
        date_text = _required(row, "metric_date", context)
        try:
            date.fromisoformat(date_text)
        except ValueError as error:
            raise ValueError(f"{context}: metric_date must use YYYY-MM-DD") from error
        units_sold = _nonnegative_int(row.get("units_sold"), "units_sold", context)
        units_returned = _nonnegative_int(
            row.get("units_returned", "0"), "units_returned", context
        )
        metric_key = (business_id, variant_id, date_text)
        if metric_key in metrics:
            raise ValueError(f"{context}: duplicate selected-channel variant/date")
        metrics[metric_key] = {
            "units_sold": units_sold,
            "units_returned": units_returned,
        }
        metric_dates.add(date_text)

    availability = None
    if availability_rows is not None:
        availability = {}
        for index, row in enumerate(availability_rows, 1):
            context = f"availability row {index}"
            business_id = _required(row, "business_id", context)
            variant_id = _required(row, "variant_id", context)
            variant_key = (business_id, variant_id)
            if variant_key not in variants:
                coverage["orphan_availability_rows"] += 1
                continue
            date_text = _required(row, "metric_date", context)
            try:
                date.fromisoformat(date_text)
            except ValueError as error:
                raise ValueError(f"{context}: metric_date must use YYYY-MM-DD") from error
            available = _parse_availability(
                row.get("in_stock_all_day", ""),
                f"{context}: in_stock_all_day",
            )
            availability_key = (business_id, variant_id, date_text)
            if availability_key in availability:
                raise ValueError(f"{context}: duplicate variant/date")
            availability[availability_key] = available

    cohorts = {}
    groups_to_analyze = product_groups.items() if availability is not None else ()
    for group_key, group_variants in sorted(groups_to_analyze):
        business_id, product_id, category, audience, size_system = group_key
        cohort_key = (business_id, category, audience, size_system)
        cohort = cohorts.setdefault(cohort_key, {
            "business_id": business_id,
            "category": category,
            "audience": audience,
            "size_system": size_system,
            "product_audience_groups": 0,
            "groups_with_eligible_days": 0,
            "groups_with_sales": 0,
            "eligible_product_days": 0,
            "unavailable_product_days": 0,
            "incomplete_product_days": 0,
            "units_sold": 0,
            "units_returned": 0,
            "sizes": defaultdict(lambda: {
                "units_sold": 0,
                "units_returned": 0,
                "product_shares": [],
            }),
        })
        cohort["product_audience_groups"] += 1
        group_dates = set()
        if availability is not None:
            group_variant_keys = [key for key, _ in group_variants]
            group_dates = {
                day for source in (metrics, availability)
                for business, variant, day in source
                if business == business_id and variant in {
                    variant_key[1] for variant_key in group_variant_keys
                }
            }

        group_units = defaultdict(int)
        group_returns = defaultdict(int)
        group_eligible_days = 0
        for day in sorted(group_dates):
            complete = all(
                (business_id, variant_key[1], day) in metrics
                and (business_id, variant_key[1], day) in availability
                and availability[(business_id, variant_key[1], day)] is not None
                for variant_key, _ in group_variants
            )
            if not complete:
                cohort["incomplete_product_days"] += 1
                continue
            if not all(
                availability[(business_id, variant_key[1], day)]
                for variant_key, _ in group_variants
            ):
                cohort["unavailable_product_days"] += 1
                continue
            group_eligible_days += 1
            for variant_key, size in group_variants:
                metric = metrics[(business_id, variant_key[1], day)]
                group_units[size] += metric["units_sold"]
                group_returns[size] += metric["units_returned"]

        cohort["eligible_product_days"] += group_eligible_days
        if group_eligible_days:
            cohort["groups_with_eligible_days"] += 1
        group_sizes = {size for _, size in group_variants}
        for size in group_sizes:
            cohort["sizes"].setdefault(size, {
                "units_sold": 0,
                "units_returned": 0,
                "product_shares": [],
            })
        group_total = sum(group_units.values())
        group_return_total = sum(group_returns.values())
        cohort["units_sold"] += group_total
        cohort["units_returned"] += group_return_total
        if group_total:
            cohort["groups_with_sales"] += 1
            for size in group_sizes:
                cohort["sizes"][size]["product_shares"].append(
                    group_units.get(size, 0) / group_total
                )
        for size in set(group_units) | set(group_returns):
            cohort["sizes"][size]["units_sold"] += group_units[size]
            cohort["sizes"][size]["units_returned"] += group_returns[size]

    cohort_reports = []
    for key in sorted(cohorts):
        cohort = cohorts[key]
        sizes = []
        for size in sorted(cohort["sizes"]):
            data = cohort["sizes"][size]
            shares = data["product_shares"]
            size_report = {
                "size": size,
                "units_sold": data["units_sold"],
                "units_returned": data["units_returned"],
                "products_with_share_observation": len(shares),
                "mean_product_share": (
                    round(statistics.mean(shares), 6) if shares else None
                ),
                "median_product_share": (
                    round(statistics.median(shares), 6) if shares else None
                ),
                "pooled_sales_share": (
                    round(data["units_sold"] / cohort["units_sold"], 6)
                    if cohort["units_sold"] else None
                ),
            }
            sizes.append(size_report)
        cohort_reports.append({
            **{name: value for name, value in cohort.items() if name != "sizes"},
            "sizes": sizes,
        })

    warnings = [
        "Descriptive POS evidence only; do not treat these shares as a market-wide prior or forecast."
    ]
    if availability is None:
        warnings.append(
            "No all-day availability file supplied; size mix is not estimated."
        )
    elif not any(cohort["eligible_product_days"] for cohort in cohorts.values()):
        warnings.append(
            "No complete product-days with POS rows and every active sibling SKU in stock all day; size mix is not estimated."
        )
    if coverage["active_variants_missing_gender"] or coverage["active_variants_missing_size"]:
        warnings.append(
            "Products with active SKUs lacking a recognized gender or size attribute are excluded from size-mix cohorts."
        )
    if coverage["active_variants_with_conflicting_attributes"]:
        warnings.append(
            "Products with active SKUs having conflicting recognized attributes are excluded from size-mix cohorts."
        )
    if coverage["product_audience_groups_with_inconsistent_size_systems"]:
        warnings.append(
            "Product/audience groups with mixed or missing size systems are excluded from size-mix cohorts."
        )

    return {
        "report_version": 1,
        "channel": channel.strip(),
        "method": "within_product_shared_all_day_in_stock_days",
        "availability_provided": availability is not None,
        "coverage": coverage,
        "selected_channel_metric_rows": len(metrics),
        "selected_channel_metric_date_range": (
            {"start": min(metric_dates), "end": max(metric_dates)}
            if metric_dates else None
        ),
        "cohorts": cohort_reports,
        "warnings": warnings,
    }


def run(
    variants_path: Path,
    attributes_path: Path,
    metrics_path: Path,
    out_path: Path,
    availability_path: Path = None,
    channel: str = "POS",
    gender_attribute_name: str = "",
    size_attribute_name: str = "",
    size_system_attribute_name: str = "",
) -> dict:
    variant_rows = _read_csv(
        variants_path,
        {"business_id", "product_id", "variant_id", "category"},
    )
    attribute_rows = _read_csv(
        attributes_path,
        {"business_id", "variant_id", "attribute_name", "attribute_value"},
    )
    metric_rows = _read_csv(
        metrics_path,
        {
            "business_id", "variant_id", "channel", "metric_date",
            "units_sold", "units_returned",
        },
    )
    availability_rows = None
    if availability_path is not None:
        availability_rows = _read_csv(
            availability_path,
            {"business_id", "variant_id", "metric_date", "in_stock_all_day"},
        )
    report = analyze(
        variant_rows,
        attribute_rows,
        metric_rows,
        availability_rows,
        channel,
        gender_attribute_name,
        size_attribute_name,
        size_system_attribute_name,
    )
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
        description="Audit observed POS size mix by product, audience and size."
    )
    parser.add_argument("--variants", type=Path, required=True)
    parser.add_argument("--attributes", type=Path, required=True)
    parser.add_argument("--daily-metrics", type=Path, required=True)
    parser.add_argument("--availability", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--channel", default="POS")
    parser.add_argument("--gender-attribute-name", default="")
    parser.add_argument("--size-attribute-name", default="")
    parser.add_argument("--size-system-attribute-name", default="")
    args = parser.parse_args()
    run(
        args.variants,
        args.attributes,
        args.daily_metrics,
        args.out,
        args.availability,
        args.channel,
        args.gender_attribute_name,
        args.size_attribute_name,
        args.size_system_attribute_name,
    )


if __name__ == "__main__":
    main()
