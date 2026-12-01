"""Compare direct normalized transfer from observed counts to simulated POS."""

import argparse
import json
import random
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np

from features import MIN_HISTORY, feature_vector
from hm_data import file_hash, iso_day
from observed_research import SCHEMAS, load_series, load_strata
from proxy_synthetic import generate as generate_proxy
from proxy_synthetic import generate_sparse_stress
from research import HORIZONS, SEGMENTS, baseline, metrics, train_models
from service import load_model
from source_profiles import source_split, verify_disjoint


FEATURES = ("mean_7_ratio", "mean_14_ratio", "std_28_ratio", "active_28",
            "trend_7_ratio", "gap_28", "active_7", "active_previous_7")
METHODS = ("mean_28", "seasonal_naive_7", "ses", "croston_sba", "current_lgb",
           "synthetic_normalized", "real_normalized", "mixed_normalized")
NORMALIZED_METHODS = ("synthetic_normalized", "real_normalized", "mixed_normalized",
                      "synthetic_log", "real_log", "mixed_log")
SPARSE_METHODS = METHODS + ("mean_extended", "croston_extended",
                            "synthetic_log", "real_log", "mixed_log") + tuple(
                                f"{name}_zero" for name in NORMALIZED_METHODS)
HISTORY_PATTERNS = ("recent_zero_prior_positive", "recent_zero_no_prior_positive",
                    "recent_zero_no_prior_history", "recent_sparse", "recent_active")


def shape_features(history: list) -> tuple:
    if len(history) != MIN_HISTORY:
        raise ValueError("normalized transfer requires exactly 28 history days")
    values = [row["units_sold"] for row in history]
    scale = sum(values) / MIN_HISTORY
    if scale <= 0:
        raise ValueError("normalized transfer requires a positive history mean")
    base = feature_vector(history, impute=False)
    gap = next((index for index, value in enumerate(reversed(values)) if value > 0), MIN_HISTORY)
    return scale, [base[0] / scale, base[1] / scale, base[3] / scale, base[4],
                   base[7] / scale, gap / MIN_HISTORY,
                   sum(value > 0 for value in values[-7:]) / 7,
                   sum(value > 0 for value in values[-14:-7]) / 7]


def make_windows(series: dict, start: date, end: date, stride: int,
                 training: bool, simulated: bool, include_zero_history: bool = False,
                 *, allow_zero_training: bool = False) -> tuple:
    if stride < 1:
        raise ValueError("stride must be positive")
    if training and include_zero_history and not allow_zero_training:
        raise ValueError("normalized training cannot include zero-scale histories")
    result = []
    counts = Counter({name: 0 for name in ("candidate_origins", "unknown_history", "censored_history",
                                           "zero_history", "incomplete_or_censored_label", "accepted")})
    for key, rows in series.items():
        for cut in range(MIN_HISTORY, len(rows), stride):
            origin = rows[cut][0]
            if not start <= origin <= end:
                continue
            counts["candidate_origins"] += 1
            past = rows[cut - MIN_HISTORY:cut]
            if any(value is None for _, value, _ in past):
                counts["unknown_history"] += 1
                continue
            if simulated and any(stockout is not False for _, _, stockout in past):
                counts["censored_history"] += 1
                continue
            if not any(value > 0 for _, value, _ in past):
                counts["zero_history"] += 1
                if not include_zero_history:
                    continue
            future = rows[cut:cut + 28]
            if training and (len(future) < 28 or future[-1][0] > end
                             or any(value is None or (simulated and stockout is not False)
                                    for _, value, stockout in future)):
                counts["incomplete_or_censored_label"] += 1
                continue
            history = [{"units_sold": value, "stockout": stockout} for _, value, stockout in past]
            result.append((key, origin, history, future))
            counts["accepted"] += 1
    return result, dict(counts)


def extended_histories(candidates: list, series: dict, simulated: bool) -> list:
    by_origin = {key: {day: index for index, (day, _, _) in enumerate(rows)}
                 for key, rows in series.items()}
    histories = []
    for key, origin, _, _ in candidates:
        rows = series[key]
        cut = by_origin[key][origin]
        past = rows[max(0, cut - 84):cut]
        last_invalid = next((index for index in range(len(past) - 1, -1, -1)
                             if past[index][1] is None
                             or (simulated and past[index][2] is not False)), -1)
        usable = past[last_invalid + 1:]
        if len(usable) < MIN_HISTORY:
            raise ValueError("candidate has less than 28 valid history days")
        histories.append([{"units_sold": value, "stockout": stockout}
                          for _, value, stockout in usable])
    return histories


def history_pattern(history: list) -> str:
    if len(history) < MIN_HISTORY:
        raise ValueError("history pattern requires at least 28 days")
    active = sum(row["units_sold"] > 0 for row in history[-28:])
    if active:
        return "recent_sparse" if active <= 7 else "recent_active"
    if len(history) == MIN_HISTORY:
        return "recent_zero_no_prior_history"
    if any(row["units_sold"] > 0 for row in history[:-28]):
        return "recent_zero_prior_positive"
    return "recent_zero_no_prior_positive"


def simulated_series(dataset: dict) -> tuple:
    series, groups = {}, {}
    for variant in dataset["variants"]:
        key = ("simulated", variant["variant_id"])
        if key in series:
            raise ValueError(f"duplicate simulated series: {key}")
        series[key] = [(iso_day(row["date"]), row["units_sold"], row["stockout"])
                       for row in variant["days"]]
        groups[key] = variant["scenario"]
    return series, groups


def training_arrays(candidates: list) -> tuple:
    x, y = [], [[], [], []]
    for _, _, history, future in candidates:
        scale, features = shape_features(history)
        x.append(features)
        for index, (start, end) in enumerate(SEGMENTS):
            y[index].append(sum(value for _, value, _ in future[start:end]) / scale)
    return np.asarray(x, dtype=float), [np.asarray(values, dtype=float) for values in y]


def fit_candidates(real: list, simulated: list, seed: int, include_log: bool = False) -> tuple:
    real_x, real_y = training_arrays(real)
    sim_x, sim_y = training_arrays(simulated)
    size = min(len(real_x), len(sim_x))
    size -= size % 2
    if size < 20:
        raise ValueError("not enough matched real and simulated training windows")
    rng = random.Random(seed)
    real_ids = rng.sample(range(len(real_x)), size)
    sim_ids = rng.sample(range(len(sim_x)), size)
    batches = {
        "real_normalized": (real_x[real_ids], [values[real_ids] for values in real_y]),
        "synthetic_normalized": (sim_x[sim_ids], [values[sim_ids] for values in sim_y]),
        "mixed_normalized": (
            np.concatenate((real_x[real_ids[:size // 2]], sim_x[sim_ids[:size // 2]])),
            [np.concatenate((a[real_ids[:size // 2]], b[sim_ids[:size // 2]]))
             for a, b in zip(real_y, sim_y)],
        ),
    }
    label_stats = {
        domain: [
            {"segment_days": [start + 1, end], "p99": float(np.percentile(values, 99)),
             "max": float(np.max(values))}
            for values, (start, end) in zip(targets, SEGMENTS)
        ]
        for domain, targets in (("real", real_y), ("simulated", sim_y))
    }
    models = {name: train_models(x, y, seed, FEATURES) for name, (x, y) in batches.items()}
    if include_log:
        for name, (x, y) in batches.items():
            models[name.replace("_normalized", "_log")] = train_models(
                x, [np.log1p(values) for values in y], seed, FEATURES)
    return models, {
        "real_available": len(real_x), "simulated_available": len(sim_x),
        "windows_per_model": size, "mixed_windows_per_domain": size // 2,
        "normalized_label_distribution_before_sampling": label_stats,
    }


def score(candidates: list, end: date, models: dict, legacy: list, groups: dict,
          simulated: bool, extended: list | None = None, history_patterns: bool = False,
          cross_scenarios: bool = False, outcome_support: bool = False) -> list:
    sparse = extended is not None
    if history_patterns and not sparse:
        raise ValueError("history patterns require extended history")
    if outcome_support and not sparse:
        raise ValueError("outcome support requires sparse evaluation")
    if cross_scenarios and (not simulated or not history_patterns):
        raise ValueError("scenario-pattern groups require simulated histories and history patterns")
    methods = SPARSE_METHODS if sparse else METHODS
    if sparse and len(extended) != len(candidates):
        raise ValueError("extended histories must match candidate windows")
    normalized_methods = set(NORMALIZED_METHODS if sparse else METHODS[-3:])
    if set(models) != normalized_methods:
        raise ValueError("normalized models do not match evaluation methods")
    positive = [index for index, (_, _, history, _) in enumerate(candidates)
                if any(row["units_sold"] > 0 for row in history)]
    positive_set = set(positive)
    if not sparse and len(positive) != len(candidates):
        raise ValueError("normalized transfer requires a positive history mean")
    scale_features = [shape_features(candidates[index][2]) for index in positive]
    zero_indices = [index for index in range(len(candidates)) if index not in positive_set]
    predictions = {}
    if candidates:
        if positive:
            x = np.asarray([features for _, features in scale_features])
            scales = np.asarray([scale for scale, _ in scale_features])
        if sparse:
            zero_fallbacks = {}
            for index in zero_indices:
                rate = sum(row["units_sold"] for row in extended[index]) / len(extended[index])
                zero_fallbacks[index] = [rate * horizon for horizon in HORIZONS]
        for name, candidate in models.items():
            totals = np.zeros((len(candidates), len(HORIZONS)))
            if positive:
                segments = np.column_stack([model.predict(x, num_threads=1) for model in candidate])
                if not np.isfinite(segments).all():
                    raise ValueError(f"{name} returned a non-finite forecast")
                if name.endswith("_log"):
                    with np.errstate(over="raise", invalid="raise"):
                        segments = np.expm1(segments)
                totals[positive] = np.cumsum(np.maximum(segments, 0), axis=1) * scales[:, None]
            if sparse:
                for index, forecast in zero_fallbacks.items():
                    totals[index] = forecast
            if not np.isfinite(totals).all():
                raise ValueError(f"{name} returned a non-finite forecast")
            predictions[name] = totals
            if sparse:
                zero_fallback = totals.copy()
                zero_fallback[zero_indices] = 0
                predictions[f"{name}_zero"] = zero_fallback
        legacy_x = np.asarray([feature_vector(history, impute=False) for _, _, history, _ in candidates])
        legacy_segments = np.column_stack([model.predict(legacy_x, num_threads=1) for model in legacy])
        if not np.isfinite(legacy_segments).all():
            raise ValueError("current model returned a non-finite forecast")
        predictions["current_lgb"] = np.cumsum(np.maximum(legacy_segments, 0), axis=1)
    metrics_by_group = defaultdict(list)
    origins = defaultdict(set)
    products = defaultdict(set)
    eligible = Counter()
    outcome_series = defaultdict(set)
    outcome_dates = defaultdict(set)
    labels = {"all"} | {f"group:{value}" for value in groups.values()}
    if sparse:
        labels |= {"history:zero", "history:positive"}
    if history_patterns:
        labels |= {f"pattern:{pattern}" for pattern in HISTORY_PATTERNS}
    if cross_scenarios:
        labels |= {f"scenario-pattern:{scenario}:{pattern}"
                   for scenario in groups.values() for pattern in HISTORY_PATTERNS}
    if not simulated:
        labels |= {f"channel:{key[0]}" for key in groups}
    for method in methods:
        for horizon in HORIZONS:
            for label in labels:
                metrics_by_group[(method, horizon, label)] = []
    for index, (key, origin, history, future) in enumerate(candidates):
        labels_for_key = ["all", f"group:{groups[key]}"]
        if sparse:
            labels_for_key.append("history:positive" if index in positive_set else "history:zero")
        if history_patterns:
            pattern = history_pattern(extended[index])
            labels_for_key.append(f"pattern:{pattern}")
            if cross_scenarios:
                labels_for_key.append(f"scenario-pattern:{groups[key]}:{pattern}")
        if not simulated:
            labels_for_key.append(f"channel:{key[0]}")
        for label in labels_for_key:
            eligible[label] += 1
        rates = {method: baseline(history, method, False) for method in ("mean_28", "ses", "croston_sba")}
        rates["seasonal_naive_7"] = sum(row["units_sold"] for row in history[-7:]) / 7
        if sparse:
            rates["mean_extended"] = sum(row["units_sold"] for row in extended[index]) / len(extended[index])
            rates["croston_extended"] = baseline(extended[index], "croston_sba", False)
        for h_index, horizon in enumerate(HORIZONS):
            target = future[:horizon]
            if (len(target) < horizon or target[-1][0] > end
                    or any(value is None or (simulated and stockout is not False)
                           for _, value, stockout in target)):
                continue
            actual = sum(value for _, value, _ in target)
            if outcome_support:
                for label in labels_for_key:
                    outcome_key = (horizon, label, actual > 0)
                    outcome_series[outcome_key].add(key)
                    outcome_dates[outcome_key].add(origin)
            for method in methods:
                prediction = rates[method] * horizon if method in rates else float(predictions[method][index, h_index])
                for label in labels_for_key:
                    metric_key = (method, horizon, label)
                    metrics_by_group[metric_key].append((actual, prediction))
                    origins[metric_key].add(origin)
                    products[metric_key].add(key)
    results = []
    for (method, horizon, group), values in sorted(metrics_by_group.items()):
        row = {"method": method, "horizon": horizon, "group": group,
               "eligible_origins": eligible[group], "excluded_targets": eligible[group] - len(values),
               "origin_dates": len(origins[(method, horizon, group)]),
               "series": len(products[(method, horizon, group)]), **metrics(values)}
        if sparse:
            row["positive_target_windows"] = sum(actual > 0 for actual, _ in values)
        if outcome_support:
            for name, positive_target in (("positive", True), ("zero", False)):
                outcome_key = (horizon, group, positive_target)
                row[f"{name}_target_series"] = len(outcome_series[outcome_key])
                row[f"{name}_target_origin_dates"] = len(outcome_dates[outcome_key])
        results.append(row)
    return results


def choose_validation(scores: list, methods: tuple = METHODS, group: str = "all") -> dict:
    rows = [row for row in scores if row["horizon"] == 7 and row["group"] == group]
    if ({row["method"] for row in rows} != set(methods)
            or any(row["wape"] is None for row in rows)
            or len({row["count"] for row in rows}) != 1
            or not rows[0]["count"]):
        raise ValueError("validation must contain comparable 7-day WAPE for every method")
    best = min(rows, key=lambda row: (row["wape"], methods.index(row["method"])))
    return {"method": best["method"], "validation_wape": best["wape"], "windows": best["count"]}


def sparse_validation_selections(scores: list) -> dict:
    overall = choose_validation(scores, SPARSE_METHODS)
    overall["tied_methods"] = [
        method for method in SPARSE_METHODS
        if any(row["method"] == method and row["horizon"] == 7 and row["group"] == "all"
               and row["wape"] == overall["validation_wape"] for row in scores)
    ]
    rows = [row for row in scores if row["horizon"] == 7 and row["group"] == "history:zero"]
    if {row["method"] for row in rows} != set(SPARSE_METHODS):
        raise ValueError("sparse validation is missing zero-history candidates")
    support = {(row["count"], row["positive_target_windows"], row["positive_target_series"],
                row["zero_target_series"], row["positive_target_origin_dates"],
                row["zero_target_origin_dates"]) for row in rows}
    if len(support) != 1:
        raise ValueError("sparse validation candidates do not share outcome support")
    count, positive, positive_series, zero_series, positive_dates, zero_dates = support.pop()
    summary = {"windows": count, "positive_windows": positive, "zero_windows": count - positive,
               "positive_series": positive_series, "zero_series": zero_series,
               "positive_origin_dates": positive_dates, "zero_origin_dates": zero_dates}
    if positive < 20 or count - positive < 20 or positive_series < 5 or zero_series < 5:
        zero_selection = {"status": "insufficient_support", "method": None, **summary}
    else:
        zero_selection = {"status": "selected", **choose_validation(scores, SPARSE_METHODS, "history:zero"),
                          **summary}
        zero_selection["tied_methods"] = [
            method for method in SPARSE_METHODS
            if any(row["method"] == method and row["wape"] == zero_selection["validation_wape"]
                   for row in rows)
        ]
    return {"overall": overall, "zero_history": zero_selection}


def load_transfer_inputs(dataset: Path, profile_path: Path) -> tuple:
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    profiles = json.loads(profile_path.read_text(encoding="utf-8"))
    target = manifest["target"]
    if target not in SCHEMAS or profiles["source_target"] != target:
        raise ValueError("source target mismatch")
    if file_hash(dataset / "daily.csv") != manifest["normalized_sha256"]:
        raise ValueError("daily.csv does not match manifest checksum")
    if (profiles["source_daily_sha256"] != manifest["normalized_sha256"]
            or profiles["source_train_end"] != manifest["train_end"]):
        raise ValueError("profile provenance does not match source dataset")
    source_products = verify_disjoint(profiles)
    real_series = load_series(dataset / "daily.csv", target)
    strata = load_strata(dataset, manifest, real_series)
    if not strata:
        raise ValueError("direct transfer requires source strata")
    splits = {name: {} for name in ("train", "validation", "test")}
    source_hashes = {name: set() for name in splits}
    for key, rows in real_series.items():
        product_hash, split = source_split(target, key[1])
        source_hashes[split].add(product_hash)
        splits[split][key] = [(day, value, None) for day, value in rows]
    for split, samples in profiles["profiles"].items():
        if split not in splits or any(sample["product_hash"] not in source_hashes[split]
                                      or iso_day(sample["window_end"]) > iso_day(manifest["train_end"])
                                      for sample in samples):
            raise ValueError("profile contains a product or date outside its source split")

    train_end = iso_day(manifest["train_end"])
    validation_end = iso_day(manifest["validation_end"])
    test_end = iso_day(manifest["test_end"])
    if not train_end < validation_end < test_end:
        raise ValueError("invalid split endpoints")
    return manifest, profiles, strata, splits, source_products


def run(dataset: Path, profile_path: Path, legacy_dir: Path, out: Path, seed: int,
        train_skus: int = 150, eval_skus: int = 90, days: int = 180,
        sparse_sensitivity: bool = False, sparse_stress: bool = False,
        sparse_validation: bool = False, sparse_validation_skus: int = 150) -> dict:
    if out.exists():
        raise FileExistsError(f"output already exists: {out}")
    if train_skus < 1 or eval_skus < 1 or days < 84:
        raise ValueError("positive SKU counts and at least 84 days are required")
    if sparse_stress and (not sparse_sensitivity or eval_skus < 5 or days < 168):
        raise ValueError("sparse stress requires sparse sensitivity, at least five evaluation SKUs and 168 days")
    if sparse_validation and (not sparse_stress or sparse_validation_skus < 5):
        raise ValueError("sparse validation requires sparse stress and at least five validation SKUs")
    manifest, profiles, strata, splits, source_products = load_transfer_inputs(dataset, profile_path)
    target = manifest["target"]
    train_end = iso_day(manifest["train_end"])
    validation_end = iso_day(manifest["validation_end"])
    test_end = iso_day(manifest["test_end"])
    stride = 1 if target == "recorded_purchase_events" else 7
    real_train, real_train_counts = make_windows(splits["train"], date.min, train_end, 7, True, False)
    start = date(2025, 1, 1)
    synthetic_train = generate_proxy(profiles, "train", seed + 1, train_skus, days, start)
    sim_train_series, _ = simulated_series(synthetic_train)
    sim_end = start + timedelta(days=days - 1)
    sim_train, sim_train_counts = make_windows(sim_train_series, date.min, sim_end, 7, True, True)
    models, counts = fit_candidates(real_train, sim_train, seed + 2, include_log=sparse_sensitivity)
    legacy_metadata, legacy = load_model(legacy_dir)
    real_validation, real_validation_counts = make_windows(
        splits["validation"], train_end + timedelta(days=1), validation_end, stride, False, False, sparse_sensitivity)
    real_test, real_test_counts = make_windows(
        splits["test"], validation_end + timedelta(days=1), test_end, stride, False, False, sparse_sensitivity)
    sim_validation, sim_validation_groups = simulated_series(
        generate_proxy(profiles, "validation", seed + 3, eval_skus, days, start))
    sim_test, sim_test_groups = simulated_series(
        generate_proxy(profiles, "test", seed + 4, eval_skus, days, start))
    validation_windows, sim_validation_counts = make_windows(
        sim_validation, date.min, sim_end, 28, False, True, sparse_sensitivity)
    test_windows, sim_test_counts = make_windows(
        sim_test, date.min, sim_end, 28, False, True, sparse_sensitivity)
    history_availability = {}
    def evaluate(name, windows, series, end, groups, simulated, cross_scenarios=False,
                 outcome_support=False):
        extended = extended_histories(windows, series, simulated) if sparse_sensitivity else None
        if sparse_sensitivity:
            history_availability[name] = {
                "28_days": sum(len(history) == 28 for history in extended),
                "29_to_83_days": sum(28 < len(history) < 84 for history in extended),
                "84_days": sum(len(history) == 84 for history in extended),
            }
        return score(windows, end, models, legacy, groups, simulated, extended, sparse_stress,
                     cross_scenarios, outcome_support)
    validation = evaluate("simulated_validation", validation_windows, sim_validation, sim_end, sim_validation_groups, True)
    selection = choose_validation(validation, SPARSE_METHODS if sparse_sensitivity else METHODS)
    if sparse_validation:
        sparse_val_data = generate_sparse_stress(target, seed + 6, sparse_validation_skus, days, start,
                                                 partition="validation")
        sparse_val_series, sparse_val_groups = simulated_series(sparse_val_data)
        sparse_val_windows, sparse_val_counts = make_windows(
            sparse_val_series, date.min, sim_end, 28, False, True, True)
        sparse_val_scores = evaluate("simulated_sparse_validation", sparse_val_windows, sparse_val_series,
                                     sim_end, sparse_val_groups, True, True, True)
        sparse_selections = sparse_validation_selections(sparse_val_scores)
    report = {
        "target": target,
        "source_manifest_sha256": file_hash(dataset / "manifest.json"),
        "source_daily_sha256": manifest["normalized_sha256"],
        "profiles_sha256": file_hash(profile_path),
        "source_strata_sha256": manifest["strata_sha256"],
        "source_train_end": manifest["train_end"],
        "source_validation_end": manifest["validation_end"],
        "source_test_end": manifest["test_end"],
        "source_product_counts": source_products,
        "current_model_version": legacy_metadata["model_version"],
        "current_model_checksums": legacy_metadata["checksums"],
        "seed": seed,
        "train_skus": train_skus,
        "eval_skus": eval_skus,
        "simulated_days_per_series": days,
        "real_evaluation_stride_days": stride,
        "seed_offsets": {"simulated_train": 1, "model_and_sampling": 2,
                         "simulated_validation": 3, "simulated_test": 4},
        "training_windows": counts,
        "window_selection": {
            "real_train": real_train_counts, "synthetic_train": sim_train_counts,
            "real_validation": real_validation_counts, "real_test": real_test_counts,
            "simulated_validation": sim_validation_counts, "simulated_test": sim_test_counts,
        },
        "lightgbm_version": lgb.__version__,
        "numpy_version": np.__version__,
        "normalized_feature_names": list(FEATURES),
        "validation_selection": selection,
        "selection_policy": "lowest 7-day WAPE on uncensored simulated validation; ties follow method order",
        "real_validation": evaluate("real_validation", real_validation, splits["validation"], validation_end, strata, False),
        "real_test": evaluate("real_test", real_test, splits["test"], test_end, strata, False),
        "simulated_validation": validation,
        "simulated_test": evaluate("simulated_test", test_windows, sim_test, sim_end, sim_test_groups, True),
        "limitations": manifest["limitations"] + profiles["limitations"] + synthetic_train["assumptions"] + [
            manifest["missing_and_zero_policy"],
            "Real labels are observed transaction lines or purchase events, not verified units or demand.",
            "Scale normalization is an assumption and does not establish a conversion to POS units.",
            ("Zero-mean histories are evaluated with extended-mean or zero fallback for normalized models; "
             "normalized training still excludes them." if sparse_sensitivity else
             "Zero-mean histories are excluded for all methods; simulated histories and labels must be uncensored."),
            "Real stockout is unknown and recorded counts can be censored; no false stockout labels are created.",
            "Real test products and periods have been inspected before; no fresh independent holdout.",
            "Simulated test shares the training generator and uses profiles from held-out source products.",
            "Current model is evaluated as a fixed candidate, not the service's per-SKU selection policy.",
            "The service would reject real histories with unknown stockout; evaluating the fixed model here does not change that guard.",
            ("Original baselines and the fixed model use 28 days; extended baselines use up to 84 days."
             if sparse_sensitivity else
             "All baselines use 28-day histories; this differs from service behavior for longer histories."),
            "Not a production model, not an evaluation of offline Vietnam, and no artifacts are promoted.",
        ],
    }
    if sparse_sensitivity:
        report["sparse_sensitivity"] = {
            "methods": list(SPARSE_METHODS),
            "extended_history": "up to 84 consecutive known sales days before origin; stop at missing sales or simulated stockout",
            "zero_history_policy": "compare extended-history mean with zero fallback; no scale is invented",
            "log_target_policy": "train on log1p(normalized segment total); invert with expm1, then enforce nonnegative segments",
            "history_availability": history_availability,
        }
        report["limitations"] += [
            "Simulated histories and labels must be uncensored; real stockout remains unknown.",
            "The extended-history fallback is a research baseline, not evidence that dormant products will sell.",
            "Log-target regression changes the loss and can be biased after inverse transformation; it is not clipping.",
            "The 84-day lookback and fallback are assumptions, not calibrated Vietnam behavior.",
        ]
    if sparse_stress:
        stress = generate_sparse_stress(target, seed + 5, eval_skus, days, start)
        stress_series, stress_groups = simulated_series(stress)
        stress_windows, stress_counts = make_windows(stress_series, date.min, sim_end, 28, False, True, True)
        report["window_selection"]["simulated_sparse_stress"] = stress_counts
        report["simulated_sparse_stress"] = evaluate(
            "simulated_sparse_stress", stress_windows, stress_series, sim_end, stress_groups, True, True)
        report["sparse_stress"] = {
            "generator_version": stress["generator_version"], "seed": stress["seed"],
            "scenarios": sorted(set(stress_groups.values())),
            "history_patterns": list(HISTORY_PATTERNS),
            "history_pattern_policy": (
                "Only known history before the origin: 1-7 active days in the last 28 is recent_sparse; "
                "zero recent days are split by prior positive, no prior positive, or no prior history."
            ),
            "selection_policy": "Stress outcomes and scenario labels are evaluation-only; selection uses simulated validation.",
            "scenario_pattern_policy": "Scenario-pattern groups use simulation-only oracle labels and past-only history patterns.",
            "assumptions": stress["assumptions"],
        }
        report["limitations"] += stress["assumptions"] + [
            "Real history patterns do not establish that a product has permanently stopped or will resume.",
            "The seven-active-day threshold and scenario proportions are fixed exploratory assumptions.",
            "Stress windows can overlap and share simulated series; they are not independent retail observations.",
        ]
    if sparse_validation:
        report["seed_offsets"]["simulated_sparse_stress"] = 5
        report["seed_offsets"]["simulated_sparse_validation"] = 6
        report["window_selection"]["simulated_sparse_validation"] = sparse_val_counts
        report["simulated_sparse_validation"] = sparse_val_scores
        report["sparse_validation"] = {
            "generator_version": sparse_val_data["generator_version"], "seed": sparse_val_data["seed"],
            "partition": sparse_val_data["partition"], "skus": sparse_validation_skus,
            "selections": sparse_selections,
            "selection_policy": (
                "Exploratory lowest 7-day WAPE on sparse simulated validation, overall and separately "
                "for zero history; zero-history selection requires at least 20 windows and 5 series "
                "with positive targets and 20 windows and 5 series with zero targets. "
                "Exact ties are listed; the displayed method follows method order."
            ),
            "assumptions": sparse_val_data["assumptions"],
        }
        report["limitations"] += [
            "Sparse validation and stress use different random seeds but the same generator and scenario proportions.",
            "Zero-history support thresholds are exploratory, not statistical independence or evidence of accuracy.",
            "Sparse validation selection is separate from the original selection and does not change the service.",
        ]
    out.mkdir(parents=True, exist_ok=False)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--current-model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-skus", type=int, default=150)
    parser.add_argument("--eval-skus", type=int, default=90)
    parser.add_argument("--days", type=int, default=180)
    parser.add_argument("--sparse-sensitivity", action="store_true")
    parser.add_argument("--sparse-stress", action="store_true")
    parser.add_argument("--sparse-validation", action="store_true")
    parser.add_argument("--sparse-validation-skus", type=int, default=150)
    args = parser.parse_args()
    report = run(args.dataset, args.profiles, args.current_model, args.out,
                 args.seed, args.train_skus, args.eval_skus, args.days, args.sparse_sensitivity,
                 args.sparse_stress, args.sparse_validation, args.sparse_validation_skus)
    print(f"Compared direct transfer for {report['target']}; simulated validation selected "
          f"{report['validation_selection']['method']}; report: {args.out}")


if __name__ == "__main__":
    main()
