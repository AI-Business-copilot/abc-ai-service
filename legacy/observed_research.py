"""Evaluate source-specific observed event counts without inventing inventory data."""

import argparse
import csv
import json
import math
import statistics
from datetime import date, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np

from features import MIN_HISTORY, feature_vector
from hm_data import file_hash, iso_day
from research import HORIZONS, SEGMENTS, baseline, metrics, train_models
from sampling import STRATA


SCHEMAS = {
    "recorded_transaction_lines": ("article_id", "transaction_lines"),
    "recorded_purchase_events": ("product_id", "purchase_events"),
}


def load_series(path: Path, target: str = "recorded_transaction_lines") -> dict:
    if target not in SCHEMAS:
        raise ValueError(f"unexpected benchmark target: {target!r}")
    id_column, value_column = SCHEMAS[target]
    series = {}
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != ["channel", id_column, "date", value_column]:
            raise ValueError("unexpected daily.csv schema")
        for row in reader:
            key = (row["channel"], row[id_column])
            day = iso_day(row["date"])
            text = row[value_column]
            value = None if text == "" else int(text)
            if value is not None and value < 0:
                raise ValueError("negative observed count")
            rows = series.setdefault(key, [])
            if rows and day != rows[-1][0] + timedelta(days=1):
                raise ValueError(f"non-consecutive dates in series {key}")
            rows.append((day, value))
    if not series:
        raise ValueError("no series found")
    return series


def windows(series: dict, start: date, end: date, training: bool, stride: int = 7) -> list:
    if stride < 1:
        raise ValueError("stride must be positive")
    result = []
    for key, rows in series.items():
        for cut in range(MIN_HISTORY, len(rows), stride):
            origin = rows[cut][0]
            if origin < start or origin > end:
                continue
            history = rows[cut - MIN_HISTORY:cut]
            if any(value is None for _, value in history):
                continue
            future = rows[cut:cut + 28]
            if training and (len(future) < 28 or future[-1][0] > end
                             or any(value is None for _, value in future)):
                continue
            observed = [{"units_sold": value, "stockout": None} for _, value in history]
            result.append((key, origin, observed, future))
    return result


def evaluate(candidates: list, models: list, split_end: date, channels: tuple = (),
             positive_history_only: bool = False, feature_builder=None) -> list:
    if positive_history_only:
        candidates = [candidate for candidate in candidates
                      if all(row["units_sold"] > 0 for row in candidate[2])]
    totals = np.empty((0, len(HORIZONS)))
    if candidates:
        x = np.asarray([
            feature_vector(history, impute=False) if feature_builder is None
            else feature_builder(history, origin)
            for _, origin, history, _ in candidates
        ])
        segments = np.column_stack([model.predict(x, num_threads=1) for model in models])
        if not np.isfinite(segments).all():
            raise ValueError("model returned non-finite predictions")
        totals = np.cumsum(np.maximum(segments, 0), axis=1)
    groups = {
        (channel, horizon, method): []
        for channel in channels for horizon in HORIZONS
        for method in ("mean_28", "seasonal_naive_7", "ses", "croston_sba", "lightgbm")
    }
    origins = {group: set() for group in groups}
    products = {group: set() for group in groups}
    for i, (key, origin, history, future) in enumerate(candidates):
        mean = sum(row["units_sold"] for row in history) / MIN_HISTORY
        recent_week = sum(row["units_sold"] for row in history[-7:])
        ses = baseline(history, "ses", impute=False)
        croston = baseline(history, "croston_sba", impute=False)
        for index, horizon in enumerate(HORIZONS):
            target = future[:horizon]
            if (len(target) != horizon or target[-1][0] > split_end
                    or any(value is None for _, value in target)):
                continue
            actual = sum(value for _, value in target)
            for method, prediction in (
                ("mean_28", mean * horizon),
                ("seasonal_naive_7", recent_week * horizon / 7),
                ("ses", ses * horizon),
                ("croston_sba", croston * horizon),
                ("lightgbm", float(totals[i, index])),
            ):
                group = (key[0], horizon, method)
                groups.setdefault(group, []).append((actual, prediction))
                origins.setdefault(group, set()).add(origin)
                products.setdefault(group, set()).add(key[1])
    return [
        {"channel": channel, "horizon": horizon, "method": method,
         "origin_dates": len(origins.get((channel, horizon, method), set())),
         "series": len(products.get((channel, horizon, method), set())), **metrics(pairs)}
        for (channel, horizon, method), pairs in sorted(groups.items())
    ]


def load_strata(dataset: Path, manifest: dict, series: dict) -> dict:
    if "strata_sha256" not in manifest:
        return {}
    path = dataset / "strata.csv"
    if file_hash(path) != manifest["strata_sha256"]:
        raise ValueError("strata.csv does not match manifest checksum")
    strata = {}
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != ["channel", "series_id", "stratum"]:
            raise ValueError("unexpected strata.csv schema")
        for row in reader:
            key = (row["channel"], row["series_id"])
            if key in strata or row["stratum"] not in STRATA:
                raise ValueError("duplicate or invalid stratum")
            strata[key] = row["stratum"]
    if set(strata) != set(series):
        raise ValueError("strata do not match normalized series")
    return strata


def describe(series: dict, start: date, end: date) -> dict:
    known = zeros = unknown = inactive = 0
    spans = []
    volumes = []
    for rows in series.values():
        period = [(day, value) for day, value in rows if start <= day <= end]
        known += sum(value is not None for _, value in period)
        zeros += sum(value == 0 for _, value in period)
        unknown += sum(value is None for _, value in period)
        positive_days = [day for day, value in period if value is not None and value > 0]
        if positive_days:
            spans.append((positive_days[-1] - positive_days[0]).days + 1)
        else:
            inactive += 1
        volumes.append(sum(value for _, value in period if value is not None))
    total = sum(volumes)
    top_n = max(1, math.ceil(len(volumes) / 10))
    return {
        "series": len(series),
        "known_days": known,
        "unknown_days": unknown,
        "zero_days": zeros,
        "zero_fraction_of_known_days": zeros / known if known else None,
        "series_without_positive_events": inactive,
        "median_first_to_last_positive_day_span": statistics.median(spans) if spans else None,
        "top_10_percent_sample_series_share": sum(sorted(volumes, reverse=True)[:top_n]) / total if total else None,
    }


def run(dataset: Path, out: Path, seed: int) -> dict:
    if out.exists():
        raise FileExistsError(f"output already exists: {out}")
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    if manifest["target"] not in SCHEMAS:
        raise ValueError("unexpected benchmark target")
    if file_hash(dataset / "daily.csv") != manifest["normalized_sha256"]:
        raise ValueError("daily.csv does not match manifest checksum")
    train_end = iso_day(manifest["train_end"])
    validation_end = iso_day(manifest["validation_end"])
    test_end = iso_day(manifest["test_end"])
    if not train_end < validation_end < test_end:
        raise ValueError("invalid split endpoints")
    series = load_series(dataset / "daily.csv", manifest["target"])
    strata = load_strata(dataset, manifest, series)
    channels = sorted({key[0] for key in series})
    evaluation_stride = 1 if manifest["target"] == "recorded_purchase_events" else 7
    train_counts = {}
    validation_metrics, test_metrics = [], []
    by_stratum = {"validation": [], "test": []}
    positive_history = {"validation": [], "test": []}
    diagnostics = []
    for channel in channels:
        channel_series = {key: rows for key, rows in series.items() if key[0] == channel}
        train = windows(channel_series, date.min, train_end, training=True)
        if len(train) < 20:
            raise ValueError(f"not enough complete training windows for channel {channel}")
        train_counts[channel] = len(train)
        x = np.asarray([feature_vector(history, impute=False) for _, _, history, _ in train])
        y = [np.asarray([sum(value for _, value in future[start:stop])
                         for _, _, _, future in train]) for start, stop in SEGMENTS]
        models = train_models(x, y, seed)
        validation = windows(channel_series, train_end + timedelta(days=1), validation_end,
                             training=False, stride=evaluation_stride)
        test = windows(channel_series, validation_end + timedelta(days=1), test_end,
                       training=False, stride=evaluation_stride)
        validation_metrics.extend(evaluate(validation, models, validation_end, (channel,)))
        test_metrics.extend(evaluate(test, models, test_end, (channel,)))
        positive_history["validation"].extend(evaluate(validation, models, validation_end, (channel,), True))
        positive_history["test"].extend(evaluate(test, models, test_end, (channel,), True))
        if strata:
            for group in STRATA:
                subset = {key: value for key, value in channel_series.items() if strata[key] == group}
                if not subset:
                    continue
                for split, start, end in (
                    ("train", date.min, train_end),
                    ("validation", train_end + timedelta(days=1), validation_end),
                    ("test", validation_end + timedelta(days=1), test_end),
                ):
                    diagnostics.append({"channel": channel, "stratum": group, "split": split,
                                        **describe(subset, start, end)})
                for split, candidates, end in (("validation", validation, validation_end),
                                               ("test", test, test_end)):
                    filtered = [candidate for candidate in candidates if strata[candidate[0]] == group]
                    by_stratum[split].extend(
                        {"stratum": group, **result}
                        for result in evaluate(filtered, models, end, (channel,))
                    )
    if not any(row["count"] for row in validation_metrics) or not any(row["count"] for row in test_metrics):
        raise ValueError("no evaluable validation or test windows")
    report = {
        "target": manifest["target"],
        "dataset_sha256": manifest["normalized_sha256"],
        "strata_sha256": manifest.get("strata_sha256"),
        "train_end": manifest["train_end"],
        "validation_end": manifest["validation_end"],
        "test_end": manifest["test_end"],
        "train_windows_by_channel": train_counts,
        "seed": seed,
        "lightgbm_version": lgb.__version__,
        "numpy_version": np.__version__,
        "training_stride_days": 7,
        "evaluation_stride_days": evaluation_stride,
        "model_selection": "separate fixed model per channel; no tuning or selection on validation or test",
        "validation": validation_metrics,
        "test": test_metrics,
        "validation_by_stratum": by_stratum["validation"],
        "test_by_stratum": by_stratum["test"],
        "diagnostics_by_stratum": diagnostics,
        "positive_history_sensitivity": positive_history,
        "limitations": manifest["limitations"] + [
            manifest["missing_and_zero_policy"],
            "All selected series were observed during training; no cold-start evaluation.",
            f"Origins are spaced {evaluation_stride} day(s) within each series; "
            "overlapping forecast windows are not independent.",
            "SES and Croston use the last 28 observed days; service history and stock policies differ.",
            "Positive-history sensitivity selects windows without zeros in the prior 28 days; "
            "it is a descriptive subset, not a causal estimate or proof of availability.",
            "Within-split first-to-last positive spans are truncated by split boundaries, "
            "not product lifetimes; concentration in diagnostics is within the selected sample.",
            "Not a production artifact and not an evaluation of offline Vietnam.",
        ],
    }
    out.mkdir(parents=True, exist_ok=False)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = run(args.dataset, args.out, args.seed)
    print(f"Evaluated training windows {report['train_windows_by_channel']}; report: {args.out}")


if __name__ == "__main__":
    main()
