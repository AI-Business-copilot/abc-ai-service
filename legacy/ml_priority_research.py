"""Explore fixed ML-first forecasts; never create or promote service artifacts."""

import argparse
import json
import math
import random
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np

from direct_transfer import extended_histories, load_transfer_inputs, make_windows, simulated_series
from features import feature_vector
from hm_data import excluded_products, file_hash, iso_day
from observed_research import load_series, load_strata
from proxy_synthetic import generate as generate_proxy
from proxy_synthetic import generate_sparse_stress
from research import HORIZONS, SEGMENTS, baseline, metrics, train_models

FEATURES = ("log_mean_7", "log_mean_14", "log_mean_28", "log_std_28",
            "active_28", "signed_log_trend", "gap_28", "active_7", "active_previous_7")
EXTENDED_FEATURES = FEATURES + ("log_prior_mean", "prior_active", "gap_84", "history_fraction")
ML_METHODS = tuple(f"{domain}_{loss}" for domain in ("real", "synthetic", "mixed")
                   for loss in ("linear", "log", "poisson", "hurdle84"))


def build_features(history: list) -> list:
    base = feature_vector(history, impute=False)
    values = [row["units_sold"] for row in history[-28:]]
    trend = base[7]
    return [*(math.log1p(value) for value in base[:4]), base[4],
            math.copysign(math.log1p(abs(trend)), trend),
            next((index for index, value in enumerate(reversed(values)) if value > 0), 28) / 28,
            sum(value > 0 for value in values[-7:]) / 7,
            sum(value > 0 for value in values[-14:-7]) / 7]


def build_extended_features(history: list) -> list:
    if not 28 <= len(history) <= 84:
        raise ValueError("extended history must contain 28 to 84 days")
    prior = [row["units_sold"] for row in history[:-28]]
    values = [row["units_sold"] for row in history]
    return build_features(history) + [
        math.log1p(sum(prior) / len(prior)) if prior else 0,
        sum(value > 0 for value in prior) / len(prior) if prior else 0,
        next((index for index, value in enumerate(reversed(values)) if value > 0), len(values)) / 84,
        len(history) / 84,
    ]


def training_arrays(windows: list, extended: list | None = None) -> tuple:
    if extended is not None and len(extended) != len(windows):
        raise ValueError("extended histories must match training windows")
    histories = extended if extended is not None else [history for _, _, history, _ in windows]
    builder = build_extended_features if extended is not None else build_features
    x = np.asarray([builder(history) for history in histories], dtype=float)
    y = [np.asarray([sum(value for _, value, _ in future[start:end])
                     for _, _, _, future in windows], dtype=float)
         for start, end in SEGMENTS]
    return x, y


class HurdleSegment:
    def __init__(self, occurrence, magnitude):
        self.occurrence = occurrence
        self.magnitude = magnitude

    def predict(self, features, num_threads=1):
        probability = self.occurrence.predict(features, num_threads=num_threads)
        amount = self.magnitude.predict(features, num_threads=num_threads)
        if (not np.isfinite(probability).all() or not np.isfinite(amount).all()
                or np.any(probability < 0) or np.any(probability > 1)):
            raise ValueError("invalid hurdle model prediction")
        return probability * np.maximum(amount, 0)


def train_hurdle(x: np.ndarray, targets: list, seed: int) -> list:
    models = []
    for target in targets:
        positive = target > 0
        if not np.isfinite(target).all() or np.any(target < 0) or positive.sum() < 20 or (~positive).sum() < 20:
            raise ValueError("hurdle training requires at least 20 positive and 20 zero labels per segment")
        occurrence = lgb.train(
            {"objective": "binary", "learning_rate": 0.05, "num_leaves": 15,
             "min_data_in_leaf": 15, "seed": seed, "num_threads": 1,
             "verbosity": -1, "deterministic": True, "force_col_wise": True},
            lgb.Dataset(x, label=positive.astype(int), feature_name=list(EXTENDED_FEATURES)), num_boost_round=100,
        )
        magnitude = train_models(x[positive], [target[positive]], seed, EXTENDED_FEATURES)[0]
        models.append(HurdleSegment(occurrence, magnitude))
    return models


def fit_candidates(real: list, simulated: list, seed: int,
                   real_extended: list, simulated_extended: list) -> tuple:
    real_x, real_y = training_arrays(real)
    sim_x, sim_y = training_arrays(simulated)
    real_extended_x, _ = training_arrays(real, real_extended)
    sim_extended_x, _ = training_arrays(simulated, simulated_extended)
    size = min(len(real_x), len(sim_x))
    size -= size % 2
    if size < 20:
        raise ValueError("not enough matched real and simulated training windows")
    rng = random.Random(seed)
    real_ids = rng.sample(range(len(real_x)), size)
    sim_ids = rng.sample(range(len(sim_x)), size)
    batches = {
        "real": (real_x[real_ids], [values[real_ids] for values in real_y]),
        "synthetic": (sim_x[sim_ids], [values[sim_ids] for values in sim_y]),
        "mixed": (
            np.concatenate((real_x[real_ids[:size // 2]], sim_x[sim_ids[:size // 2]])),
            [np.concatenate((a[real_ids[:size // 2]], b[sim_ids[:size // 2]]))
             for a, b in zip(real_y, sim_y)],
        ),
    }
    extended_batches = {
        "real": real_extended_x[real_ids],
        "synthetic": sim_extended_x[sim_ids],
        "mixed": np.concatenate((real_extended_x[real_ids[:size // 2]],
                                 sim_extended_x[sim_ids[:size // 2]])),
    }
    models = {}
    for domain, (x, y) in batches.items():
        models[f"{domain}_linear"] = train_models(x, y, seed, FEATURES)
        models[f"{domain}_log"] = train_models(x, [np.log1p(values) for values in y], seed, FEATURES)
        models[f"{domain}_poisson"] = train_models(x, y, seed, FEATURES, objective="poisson")
        models[f"{domain}_hurdle84"] = train_hurdle(extended_batches[domain], y, seed)
    return models, {
        "real_available": len(real_x), "simulated_available": len(sim_x),
        "windows_per_model": size, "mixed_windows_per_domain": size // 2,
        "real_zero_history_available": sum(not any(row["units_sold"] for row in history) for _, _, history, _ in real),
        "simulated_zero_history_available": sum(not any(row["units_sold"] for row in history)
                                                for _, _, history, _ in simulated),
    }


def score(windows: list, end: date, models: dict, groups: dict, simulated: bool,
          extended: list | None = None) -> list:
    if not models or not set(models) <= set(ML_METHODS):
        raise ValueError("ML candidates do not match the declared methods")
    if ((extended is not None and len(extended) != len(windows))
            or (any(name.endswith("_hurdle84") for name in models) and extended is None)):
        raise ValueError("extended histories must match evaluation windows")
    predictions = {}
    if windows:
        x = np.asarray([build_features(history) for _, _, history, _ in windows], dtype=float)
        extended_x = (np.asarray([build_extended_features(history) for history in extended], dtype=float)
                      if extended is not None else None)
        for name, models_for_segments in models.items():
            if len(models_for_segments) != len(SEGMENTS):
                raise ValueError(f"{name} must contain three segment models")
            features = extended_x if name.endswith("_hurdle84") else x
            segments = np.column_stack([model.predict(features, num_threads=1) for model in models_for_segments])
            if not np.isfinite(segments).all():
                raise ValueError(f"{name} returned a non-finite forecast")
            if name.endswith("_log"):
                with np.errstate(over="raise", invalid="raise"):
                    segments = np.expm1(segments)
            if not np.isfinite(segments).all():
                raise ValueError(f"{name} returned a non-finite forecast")
            predictions[name] = np.cumsum(np.maximum(segments, 0), axis=1)
    pairs, series, origins = defaultdict(list), defaultdict(set), defaultdict(set)
    positive_series, positive_origins = defaultdict(set), defaultdict(set)
    for index, (key, origin, history, future) in enumerate(windows):
        labels = ["all", "history:positive" if any(row["units_sold"] for row in history) else "history:zero",
                  f"group:{groups[key]}"]
        if not simulated:
            labels.append(f"channel:{key[0]}")
        rates = {method: baseline(history, method, False) for method in ("mean_28", "ses", "croston_sba")}
        rates["seasonal_naive_7"] = sum(row["units_sold"] for row in history[-7:]) / 7
        if extended is not None:
            rates["mean_extended"] = sum(row["units_sold"] for row in extended[index]) / len(extended[index])
            rates["croston_extended"] = baseline(extended[index], "croston_sba", False)
        for i, horizon in enumerate(HORIZONS):
            target = future[:horizon]
            if (len(target) < horizon or target[-1][0] > end
                    or any(value is None or (simulated and stockout is not False)
                           for _, value, stockout in target)):
                continue
            actual = sum(value for _, value, _ in target)
            for method in (*rates, *models):
                prediction = rates[method] * horizon if method in rates else float(predictions[method][index, i])
                for label in labels:
                    metric_key = (method, horizon, label)
                    pairs[metric_key].append((actual, prediction))
                    series[metric_key].add(key)
                    origins[metric_key].add(origin)
                    if actual > 0:
                        positive_series[metric_key].add(key)
                        positive_origins[metric_key].add(origin)
    return [
        {"method": method, "horizon": horizon, "group": group,
         "series": len(series[(method, horizon, group)]),
         "origin_dates": len(origins[(method, horizon, group)]),
         "positive_target_series": len(positive_series[(method, horizon, group)]),
         "positive_target_origin_dates": len(positive_origins[(method, horizon, group)]),
         "positive_target_windows": sum(actual > 0 for actual, _ in values), **metrics(values)}
        for (method, horizon, group), values in sorted(pairs.items())
    ]


def choose_ml(validation: dict) -> dict:
    if set(validation) != {"real", "simulated"}:
        raise ValueError("selection requires real and simulated validation")
    scores = {name: [] for name in ML_METHODS}
    for rows in validation.values():
        for horizon in HORIZONS:
            candidates = [row for row in rows if row["group"] == "all" and row["horizon"] == horizon
                          and row["method"] in ML_METHODS]
            if ({row["method"] for row in candidates} != set(ML_METHODS)
                    or len(candidates) != len(ML_METHODS)
                    or len({(row["count"], row["series"], row["origin_dates"]) for row in candidates}) != 1
                    or any(not row["count"] or row["wape"] is None for row in candidates)):
                raise ValueError("validation must contain comparable ML candidates with defined WAPE")
            for row in candidates:
                scores[row["method"]].append(row["wape"])
    averages = {method: sum(values) / len(values) for method, values in scores.items()}
    best = min(ML_METHODS, key=lambda method: (averages[method], ML_METHODS.index(method)))
    return {"method": best, "mean_validation_wape": averages[best], "candidate_mean_wape": averages}


def load_product_holdout(dataset: Path, manifest: dict, holdout: Path, exclude_data: tuple) -> tuple:
    if not exclude_data:
        raise ValueError("holdout requires the explicitly excluded previous datasets")
    excluded, provenance = excluded_products(exclude_data, manifest["target"])
    if file_hash(dataset / "manifest.json") not in {row["manifest_sha256"] for row in provenance}:
        raise ValueError("holdout exclusions must include the model training dataset")
    holdout_manifest = json.loads((holdout / "manifest.json").read_text(encoding="utf-8"))
    if (holdout_manifest["target"] != manifest["target"]
            or holdout_manifest.get("exclusion_sources") != provenance
            or holdout_manifest.get("excluded_products") != len(excluded)
            or file_hash(holdout / "daily.csv") != holdout_manifest["normalized_sha256"]):
        raise ValueError("holdout provenance, target, exclusions or checksum mismatch")
    fields = ("train_end", "validation_end", "test_end")
    source_fields = (("source_transaction_sha256", "source_articles_sha256")
                     if manifest["target"] == "recorded_transaction_lines" else ("source_files_sha256",))
    if any(field not in manifest or field not in holdout_manifest
           or holdout_manifest[field] != manifest[field] for field in (*fields, *source_fields)):
        raise ValueError("holdout source or chronological split does not match the training dataset")
    series = load_series(holdout / "daily.csv", manifest["target"])
    if {key[1] for key in series} & excluded:
        raise ValueError("holdout product overlaps previously used products")
    strata = load_strata(holdout, holdout_manifest, series)
    if not strata:
        raise ValueError("holdout requires stratified product metadata")
    return holdout_manifest, strata, {key: [(day, value, None) for day, value in rows]
                                     for key, rows in series.items()}


def run(dataset: Path, profile_path: Path, out: Path, seed: int, train_skus: int = 150,
        eval_skus: int = 90, days: int = 180, holdout: Path | None = None,
        holdout_exclude_data: tuple = ()) -> dict:
    if out.exists():
        raise FileExistsError(f"output already exists: {out}")
    if train_skus < 1 or eval_skus < 5 or days < 168:
        raise ValueError("positive training SKUs, at least five evaluation SKUs and 168 days are required")
    manifest, profiles, strata, splits, product_counts = load_transfer_inputs(dataset, profile_path)
    train_end, validation_end, test_end = (iso_day(manifest[name])
                                           for name in ("train_end", "validation_end", "test_end"))
    start = date(2025, 1, 1)
    sim_end = start + timedelta(days=days - 1)
    stride = 1 if manifest["target"] == "recorded_purchase_events" else 7
    real_train, real_train_counts = make_windows(
        splits["train"], date.min, train_end, 7, True, False, True, allow_zero_training=True)
    sim_train, _ = simulated_series(generate_proxy(profiles, "train", seed + 1, train_skus, days, start))
    train_windows, sim_train_counts = make_windows(
        sim_train, date.min, sim_end, 7, True, True, True, allow_zero_training=True)
    models, counts = fit_candidates(real_train, train_windows, seed + 2,
                                    extended_histories(real_train, splits["train"], False),
                                    extended_histories(train_windows, sim_train, True))

    real_validation, real_validation_counts = make_windows(
        splits["validation"], train_end + timedelta(days=1), validation_end, stride, False, False, True)
    sim_validation, sim_validation_groups = simulated_series(
        generate_proxy(profiles, "validation", seed + 3, eval_skus, days, start))
    validation_windows, sim_validation_counts = make_windows(
        sim_validation, date.min, sim_end, 28, False, True, True)
    validation = {
        "real": score(real_validation, validation_end, models, strata, False,
                      extended_histories(real_validation, splits["validation"], False)),
        "simulated": score(validation_windows, sim_end, models, sim_validation_groups, True,
                           extended_histories(validation_windows, sim_validation, True)),
    }
    selection = choose_ml(validation)
    if holdout is None and holdout_exclude_data:
        raise ValueError("holdout exclusions require a holdout dataset")
    holdout_result = None
    if holdout is not None:
        holdout_manifest, holdout_strata, holdout_series = load_product_holdout(
            dataset, manifest, holdout, holdout_exclude_data)
        holdout_windows, holdout_counts = make_windows(
            holdout_series, validation_end + timedelta(days=1), test_end, stride, False, False, True)
        holdout_scores = score(holdout_windows, test_end, {selection["method"]: models[selection["method"]]},
                               holdout_strata, False, extended_histories(holdout_windows, holdout_series, False))
        if {row["horizon"] for row in holdout_scores if row["group"] == "all"} != set(HORIZONS):
            raise ValueError("holdout lacks complete evaluation windows for all horizons")
        holdout_result = {
            "manifest_sha256": file_hash(holdout / "manifest.json"),
            "daily_sha256": holdout_manifest["normalized_sha256"],
            "excluded_products": holdout_manifest["excluded_products"],
            "window_selection": holdout_counts,
            "selected_method": selection["method"],
            "scores": holdout_scores,
        }

    real_test, real_test_counts = make_windows(
        splits["test"], validation_end + timedelta(days=1), test_end, stride, False, False, True)
    sim_test, sim_test_groups = simulated_series(
        generate_proxy(profiles, "test", seed + 4, eval_skus, days, start))
    test_windows, sim_test_counts = make_windows(sim_test, date.min, sim_end, 28, False, True, True)
    stress, stress_groups = simulated_series(
        generate_sparse_stress(manifest["target"], seed + 5, eval_skus, days, start, partition="stress"))
    stress_windows, stress_counts = make_windows(stress, date.min, sim_end, 28, False, True, True)
    report = {
        "target": manifest["target"], "source_manifest_sha256": file_hash(dataset / "manifest.json"),
        "source_daily_sha256": manifest["normalized_sha256"], "profiles_sha256": file_hash(profile_path),
        "code_sha256": {name: file_hash(Path(__file__).with_name(name))
                        for name in ("ml_priority_research.py", "direct_transfer.py", "research.py", "forecast_core.py", "proxy_synthetic.py",
                                     "hm_data.py", "observed_research.py", "features.py")},
        "source_product_counts": product_counts,
        "source_train_end": manifest["train_end"], "source_validation_end": manifest["validation_end"],
        "source_test_end": manifest["test_end"], "seed": seed,
        "seed_offsets": {"simulated_train": 1, "model_and_sampling": 2, "simulated_validation": 3,
                         "simulated_test": 4, "sparse_stress": 5},
        "train_skus": train_skus, "eval_skus": eval_skus, "simulated_days": days,
        "features": list(FEATURES), "extended_features": list(EXTENDED_FEATURES),
        "lightgbm_version": lgb.__version__, "numpy_version": np.__version__,
        "training_windows": counts,
        "window_selection": {"real_train": real_train_counts, "simulated_train": sim_train_counts,
                             "real_validation": real_validation_counts, "simulated_validation": sim_validation_counts,
                             "real_test": real_test_counts, "simulated_test": sim_test_counts,
                             "sparse_stress": stress_counts},
        "selection_policy": "ML candidates only: equal average of WAPE across real and simulated validation and 7/14/28 days; one model for all horizons.",
        "validation_selection": selection, "validation": validation,
        "test": {"real": score(real_test, test_end, models, strata, False,
                               extended_histories(real_test, splits["test"], False)),
                 "simulated": score(test_windows, sim_end, models, sim_test_groups, True,
                                    extended_histories(test_windows, sim_test, True)),
                 "sparse_stress": score(stress_windows, sim_end, models, stress_groups, True,
                                        extended_histories(stress_windows, stress, True))},
        "limitations": manifest["limitations"] + profiles["limitations"] + [
            manifest["missing_and_zero_policy"],
            "Real labels are observed transaction lines or purchase events, not verified POS units or demand; real stockouts remain unknown.",
            "No conversion between source counts and simulated POS units is established; mixing domains is an experimental assumption.",
            "The original source test products and periods have previously been inspected; these results are exploratory, not an independent holdout.",
            "Simulated validation and test share the training generator; sparse stress uses a different artificial generator and oracle scenario labels.",
            "Windows can overlap and share series; source validation, especially REES46 28-day, may have few distinct origins.",
            "Log-target inversion may be biased; zero-history forecasts are produced by ML rather than a baseline fallback.",
            "Hurdle models use up to 84 observed history days; their estimated event probability is not calibrated.",
            "This experiment does not validate offline Vietnam performance, create service artifacts, or change operational selection.",
        ],
    }
    if holdout_result is not None:
        report["product_holdout"] = holdout_result
        report["limitations"].append(
            "Holdout products were excluded from the specified earlier samples, but share the same source, "
            "periods and selection assumptions; they are not an independent store, country or dataset."
        )
    out.mkdir(parents=True, exist_ok=False)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-skus", type=int, default=150)
    parser.add_argument("--eval-skus", type=int, default=90)
    parser.add_argument("--days", type=int, default=180)
    parser.add_argument("--holdout", type=Path)
    parser.add_argument("--holdout-exclude-data", type=Path, nargs="+", default=[])
    args = parser.parse_args()
    report = run(args.dataset, args.profiles, args.out, args.seed, args.train_skus, args.eval_skus, args.days,
                 args.holdout, tuple(args.holdout_exclude_data))
    print(f"Exploratory ML candidate: {report['validation_selection']['method']}; report: {args.out}")


if __name__ == "__main__":
    main()
