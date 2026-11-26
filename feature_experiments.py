"""Compare observed-count feature ablations without creating service artifacts."""

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np

from features import FEATURE_NAMES, MIN_HISTORY, feature_vector
from hm_data import file_hash, iso_day
from observed_research import SCHEMAS, evaluate, load_series, load_strata, windows
from research import HORIZONS, SEGMENTS, train_models
from sampling import STRATA


EXTRA_FEATURES = {
    "base": (),
    "gap": ("days_since_positive",),
    "activity": ("active_recent_7", "active_previous_7"),
    "weekday": tuple(f"weekday_mean_{day}" for day in range(7)),
}
METHOD_ORDER = ("mean_28", "seasonal_naive_7", "ses", "croston_sba",
                "lightgbm_base", "lightgbm_gap", "lightgbm_activity", "lightgbm_weekday")


def build_features(history: list, origin: date, variant: str) -> list:
    if variant not in EXTRA_FEATURES:
        raise ValueError(f"unknown feature variant: {variant}")
    values = [row["units_sold"] for row in history[-MIN_HISTORY:]]
    base = feature_vector(history, impute=False)
    if variant == "gap":
        extra = [next((index for index, value in enumerate(reversed(values)) if value > 0),
                      MIN_HISTORY)]
    elif variant == "activity":
        extra = [sum(value > 0 for value in values[-7:]) / 7,
                 sum(value > 0 for value in values[-14:-7]) / 7]
    elif variant == "weekday":
        totals = [0] * 7
        for index, value in enumerate(values):
            weekday = (origin - timedelta(days=MIN_HISTORY - index)).weekday()
            totals[weekday] += value
        extra = [total / 4 for total in totals]
    else:
        extra = []
    return base + extra


def choose_on_validation(rows: list) -> list:
    selection = []
    pairs = sorted({(row["channel"], row["horizon"]) for row in rows})
    for channel, horizon in pairs:
        candidates = [row for row in rows if row["channel"] == channel and row["horizon"] == horizon]
        if {row["method"] for row in candidates} != set(METHOD_ORDER):
            raise ValueError(f"incomplete candidates for channel {channel}, horizon {horizon}")
        if len({(row["count"], row["origin_dates"], row["series"]) for row in candidates}) != 1:
            raise ValueError("candidates were not evaluated on matching windows")
        eligible = [row for row in candidates if row["count"] > 0 and row["wape"] is not None]
        best = min(eligible, key=lambda row: (row["wape"], METHOD_ORDER.index(row["method"]))) \
            if eligible else None
        selection.append({
            "channel": channel,
            "horizon": horizon,
            "method": best["method"] if best else None,
            "validation_wape": best["wape"] if best else None,
            "reason": "lowest validation WAPE" if best else "no valid validation WAPE",
        })
    return selection


def score_candidates(candidates: list, models: dict, split_end: date, channel: str) -> list:
    result = []
    for variant, model in models.items():
        scores = evaluate(candidates, model, split_end, (channel,),
                          feature_builder=lambda history, origin: build_features(history, origin, variant))
        for score in scores:
            if score["method"] == "lightgbm":
                result.append({**score, "method": f"lightgbm_{variant}"})
            elif variant == "base":
                result.append(score)
    return result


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
    if not strata:
        raise ValueError("feature experiments require a stratified dataset")
    stride = 1 if manifest["target"] == "recorded_purchase_events" else 7
    results = {"validation": [], "test": [], "validation_by_stratum": [], "test_by_stratum": []}
    selections = []
    train_counts = {}
    for channel in sorted({key[0] for key in series}):
        subset = {key: rows for key, rows in series.items() if key[0] == channel}
        train = windows(subset, date.min, train_end, training=True)
        if len(train) < 20:
            raise ValueError(f"not enough complete training windows for channel {channel}")
        train_counts[channel] = len(train)
        targets = [np.asarray([sum(value for _, value in future[start:stop])
                               for _, _, _, future in train]) for start, stop in SEGMENTS]
        models = {}
        for variant, names in EXTRA_FEATURES.items():
            x = np.asarray([build_features(history, origin, variant)
                            for _, origin, history, _ in train], dtype=float)
            models[variant] = train_models(x, targets, seed, FEATURE_NAMES + names)

        validation = windows(subset, train_end + timedelta(days=1), validation_end,
                             training=False, stride=stride)
        validation_scores = score_candidates(validation, models, validation_end, channel)
        selections.extend(choose_on_validation(validation_scores))
        results["validation"].extend(validation_scores)
        test = windows(subset, validation_end + timedelta(days=1), test_end,
                       training=False, stride=stride)
        results["test"].extend(score_candidates(test, models, test_end, channel))
        for split, candidates, end in (("validation", validation, validation_end),
                                       ("test", test, test_end)):
            for group in STRATA:
                group_candidates = [candidate for candidate in candidates if strata[candidate[0]] == group]
                results[f"{split}_by_stratum"].extend(
                    {"stratum": group, **score}
                    for score in score_candidates(group_candidates, models, end, channel)
                )
    report = {
        "target": manifest["target"],
        "dataset_sha256": manifest["normalized_sha256"],
        "strata_sha256": manifest["strata_sha256"],
        "train_end": manifest["train_end"],
        "validation_end": manifest["validation_end"],
        "test_end": manifest["test_end"],
        "train_windows_by_channel": train_counts,
        "seed": seed,
        "lightgbm_version": lgb.__version__,
        "numpy_version": np.__version__,
        "training_stride_days": 7,
        "evaluation_stride_days": stride,
        "extra_features": {name: list(features) for name, features in EXTRA_FEATURES.items()},
        "selection_policy": (
            "Lowest aggregate validation WAPE separately by channel and horizon among fixed "
            "candidates; ties follow METHOD_ORDER. No selection based on test or by stratum."
        ),
        "candidate_order": list(METHOD_ORDER),
        "validation_selection": selections,
        **results,
        "limitations": manifest["limitations"] + [
            manifest["missing_and_zero_policy"],
            "All selected series were observed during training; no cold-start evaluation.",
            "Validation selection is exploratory and may overfit this validation set.",
            "Test periods have already been inspected; test is not a fresh independent holdout.",
            "Overlapping windows and temporal folds are not independent; report counts and origin dates.",
            "Models use observed counts, not inventory-adjusted demand; no service artifacts are produced.",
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
    print(f"Compared feature variants on training windows {report['train_windows_by_channel']}; "
          f"report: {args.out}")


if __name__ == "__main__":
    main()
