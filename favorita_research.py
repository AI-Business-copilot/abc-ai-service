"""Explore store-family forecasts on Favorita; never create service models."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from hm_data import file_hash, iso_day
from ml_priority_research import FEATURES, build_features
from research import HORIZONS, NEXT_DAY_SEGMENTS, baseline, metrics, train_models

FAMILIES = ("BEAUTY", "LADIESWEAR", "PERSONAL CARE")
ML_METHODS = ("linear", "log")
ANCHOR = date(2013, 1, 28)
TRAIN_END = date(2016, 8, 15)
VALIDATION_END = date(2017, 2, 15)
TEST_END = date(2017, 8, 15)


def load_series(path: Path) -> dict:
    series = defaultdict(dict)
    dates = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = ("date", "store_nbr", "family", "sales")
        if reader.fieldnames is None or any(column not in reader.fieldnames for column in required):
            raise ValueError("training file is missing required columns")
        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError("training file has duplicate columns")
        for line, row in enumerate(reader, 2):
            if None in row or any(row[column] is None or not row[column].strip() for column in required):
                raise ValueError(f"{path.name}:{line}: missing or extra fields")
            if row["family"] not in FAMILIES:
                continue
            text = row["date"]
            if text not in dates:
                dates[text] = iso_day(text)
            day = dates[text]
            try:
                value = float(row["sales"])
            except ValueError as error:
                raise ValueError(f"{path.name}:{line}: invalid sales") from error
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{path.name}:{line}: sales must be finite and nonnegative")
            key = (row["store_nbr"], row["family"])
            if day in series[key]:
                raise ValueError(f"{path.name}:{line}: duplicate store-family-date")
            series[key][day] = value
    if {key[1] for key in series} != set(FAMILIES):
        raise ValueError("training file does not contain all requested families")
    return dict(series)


def make_windows(series: dict, start: date, end: date, anchor: date = ANCHOR) -> tuple:
    if start > end:
        raise ValueError("split start is after end")
    windows = []
    counts = Counter({name: 0 for name in (
        "candidate_origins", "incomplete_history", "incomplete_target", "accepted")})
    for key, values in sorted(series.items()):
        offset = max(0, (start - anchor).days)
        origin = anchor + timedelta(days=((offset + 6) // 7) * 7)
        while origin + timedelta(days=29) <= end:
            counts["candidate_origins"] += 1
            history_days = [origin - timedelta(days=i) for i in range(27, -1, -1)]
            target_days = [origin + timedelta(days=i) for i in range(2, 30)]
            if any(day not in values for day in history_days):
                counts["incomplete_history"] += 1
            elif any(day not in values for day in target_days):
                counts["incomplete_target"] += 1
            else:
                history = [{"units_sold": values[day], "stockout": None} for day in history_days]
                targets = [values[day] for day in target_days]
                windows.append((key, origin, history, targets))
                counts["accepted"] += 1
            origin += timedelta(days=7)
    return windows, dict(counts)


def arrays(windows: list) -> tuple:
    if len(windows) < 20:
        raise ValueError("at least 20 training windows are required")
    x = np.asarray([build_features(history) for _, _, history, _ in windows], dtype=float)
    targets = [np.asarray([sum(future[start - 1:end - 1]) for _, _, _, future in windows], dtype=float)
               for start, end in NEXT_DAY_SEGMENTS]
    return x, targets


def fit(windows: list, seed: int) -> dict:
    x, targets = arrays(windows)
    return {
        "linear": train_models(x, targets, seed, FEATURES),
        "log": train_models(x, [np.log1p(y) for y in targets], seed, FEATURES),
    }


def forecast(windows: list, models: dict) -> dict:
    if not windows:
        raise ValueError("evaluation has no complete windows")
    result = {
        "mean_28": np.asarray([[baseline(history, "mean_28", False) * h for h in HORIZONS]
                               for _, _, history, _ in windows]),
        "seasonal_naive_7": np.asarray([
            [sum(history[-7:][(offset + 6) % 7]["units_sold"] for offset in range(2, h + 2))
             for h in HORIZONS]
            for _, _, history, _ in windows
        ]),
    }
    x = np.asarray([build_features(history) for _, _, history, _ in windows], dtype=float)
    for name, segments in models.items():
        if name not in ML_METHODS or len(segments) != len(NEXT_DAY_SEGMENTS):
            raise ValueError("invalid ML model set")
        predictions = np.column_stack([model.predict(x, num_threads=1) for model in segments])
        if name == "log":
            with np.errstate(over="raise", invalid="raise"):
                predictions = np.expm1(predictions)
        if not np.isfinite(predictions).all():
            raise ValueError(f"{name} returned a non-finite forecast")
        result[name] = np.cumsum(np.maximum(predictions, 0), axis=1)
    return result


def score(windows: list, predictions: dict) -> list:
    pairs, keys, origins = defaultdict(list), defaultdict(set), defaultdict(set)
    for index, (key, origin, history, future) in enumerate(windows):
        groups = ("all", f"family:{key[1]}",
                  "history:zero" if not any(row["units_sold"] for row in history) else "history:positive")
        for h_index, horizon in enumerate(HORIZONS):
            actual = sum(future[:horizon])
            for method, values in predictions.items():
                for group in groups:
                    metric_key = (method, horizon, group)
                    pairs[metric_key].append((actual, float(values[index, h_index])))
                    keys[metric_key].add(key)
                    origins[metric_key].add(origin)
    return [
        {"method": method, "horizon": horizon, "group": group,
         "series": len(keys[(method, horizon, group)]),
         "origin_dates": len(origins[(method, horizon, group)]),
         "positive_target_windows": sum(actual > 0 for actual, _ in values),
         **metrics(values)}
        for (method, horizon, group), values in sorted(pairs.items())
    ]


def choose_ml(rows: list) -> dict:
    scores = {}
    for method in ML_METHODS:
        selected = [row for row in rows if row["method"] == method
                    and row["group"] in {f"family:{name}" for name in FAMILIES}
                    and row["horizon"] in HORIZONS]
        expected = {(f"family:{name}", horizon) for name in FAMILIES for horizon in HORIZONS}
        if (len(selected) != len(expected)
                or {(row["group"], row["horizon"]) for row in selected} != expected
                or any(row["wape"] is None or row["count"] == 0 for row in selected)):
            raise ValueError("validation must contain all family and horizon WAPE scores")
        scores[method] = sum(row["wape"] for row in selected) / len(selected)
    for family in FAMILIES:
        for horizon in HORIZONS:
            comparable = [row for row in rows if row["method"] in ML_METHODS
                          and row["group"] == f"family:{family}" and row["horizon"] == horizon]
            if len({(row["count"], row["series"], row["origin_dates"]) for row in comparable}) != 1:
                raise ValueError("ML candidates must use comparable validation windows")
    best = min(ML_METHODS, key=lambda method: (scores[method], ML_METHODS.index(method)))
    return {"method": best, "macro_validation_wape": scores}


def run(sales: Path, audit_path: Path, out: Path, seed: int = 42) -> dict:
    if out.exists():
        raise FileExistsError(f"output already exists: {out}")
    source_hash = file_hash(sales)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if (audit.get("source_url") != "https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data"
            or audit.get("sales_sha256") != source_hash):
        raise ValueError("input does not match the Favorita audit")
    series = load_series(sales)
    if file_hash(sales) != source_hash:
        raise ValueError("raw file changed during the experiment")
    train, train_counts = make_windows(series, ANCHOR, TRAIN_END, ANCHOR)
    validation, validation_counts = make_windows(series, TRAIN_END + timedelta(days=1), VALIDATION_END, ANCHOR)
    test, test_counts = make_windows(series, VALIDATION_END + timedelta(days=1), TEST_END, ANCHOR)
    models = fit(train, seed)
    validation_scores = score(validation, forecast(validation, models))
    selection = choose_ml(validation_scores)
    selected = selection["method"]
    test_scores = score(test, forecast(test, {selected: models[selected]}))
    report = {
        "source_url": audit["source_url"], "sales_sha256": source_hash,
        "source_audit_sha256": file_hash(audit_path),
        "code_sha256": {name: file_hash(Path(__file__).with_name(name))
                        for name in ("favorita_research.py", "ml_priority_research.py",
                                     "research.py", "forecast_core.py", "features.py", "hm_data.py")},
        "families": list(FAMILIES), "seed": seed,
        "split": {"train_end": TRAIN_END.isoformat(), "validation_end": VALIDATION_END.isoformat(),
                  "test_end": TEST_END.isoformat(), "anchor": ANCHOR.isoformat(),
                  "origin_stride_days": 7, "history_days": 28, "target_day_offsets": [2, 29]},
        "window_counts": {"train": train_counts, "validation": validation_counts, "test": test_counts},
        "selection": selection, "validation": validation_scores, "test": test_scores,
        "limitations": [
            "Exploratory academic research on store-family sales in Ecuador, not Vietnam SKU POS.",
            "The complete source was previously audited; test is chronological but not an untouched source.",
            "Recorded zeros do not establish opening or stock availability; missing dates are not imputed.",
            "Overlapping windows and series from the same dates are not independent observations.",
            "Models use recorded sales only; stock, channel, future promotions and calendar features are not used.",
            "Validation selects only among ML candidates; baselines are comparison only.",
            "Selection is based on mean family-by-horizon WAPE; no confidence intervals are calculated.",
            "This experiment does not export models or modify the service.",
        ],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as target:
        json.dump(report, target, indent=2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sales", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args.sales, args.audit, args.out, args.seed)
    print(f"Research report: {args.out}")


if __name__ == "__main__":
    main()
