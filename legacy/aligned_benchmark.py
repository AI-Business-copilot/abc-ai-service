"""Compare source-specific ML forecasts with service-aligned horizons, without deployment."""

import argparse
import json
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np

from direct_transfer import load_transfer_inputs, simulated_series
from features import observed_values
from hm_data import file_hash, iso_day
from ml_priority_research import EXTENDED_FEATURES, build_extended_features, train_hurdle
from proxy_synthetic import generate, generate_sparse_stress
from research import (HORIZONS, NEXT_DAY_SEGMENTS, SEGMENTS, baseline, metrics, predict_method,
                      rolling_backtest, select_method, train_models)
from service import load_model, load_next_day_model

POLICIES = {"operational": SEGMENTS, "next_day": NEXT_DAY_SEGMENTS}
METHODS = ("linear", "log", "hurdle")
BASELINES = ("mean_28", "ses", "croston_sba")


def windows(series: dict, start: date, end: date, stride: int, simulated: bool, training: bool) -> tuple:
    if stride < 1:
        raise ValueError("stride must be positive")
    result = []
    counts = Counter({name: 0 for name in (
        "candidate_origins", "unknown_recent_sales", "unusable_recent_stock",
        "incomplete_training_target", "accepted")})
    for key, rows in series.items():
        for cut in range(28, len(rows), stride):
            origin = rows[cut][0]
            if not start <= origin <= end:
                continue
            counts["candidate_origins"] += 1
            past = rows[max(0, cut - 60):cut]
            if any(value is None for _, value, _ in past[-28:]):
                counts["unknown_recent_sales"] += 1
                continue
            if simulated and (any(stockout is None for _, _, stockout in past[-28:])
                              or sum(stockout is False for _, _, stockout in past[-28:]) < 7):
                counts["unusable_recent_stock"] += 1
                continue
            last_unknown = next((i for i in range(len(past) - 1, -1, -1)
                                 if past[i][1] is None or (simulated and past[i][2] is None)), -1)
            past = past[last_unknown + 1:]
            future = rows[cut:cut + 29]
            if training and (len(future) != 29 or future[-1][0] > end
                             or any(value is None or (simulated and stockout is not False)
                                    for _, value, stockout in future)):
                counts["incomplete_training_target"] += 1
                continue
            history = [{"units_sold": value, "stockout": stockout} for _, value, stockout in past]
            result.append((key, origin, history, future))
            counts["accepted"] += 1
    return result, dict(counts)


def features(history: list, simulated: bool) -> list:
    if not 28 <= len(history) <= 60:
        raise ValueError("history must contain 28 to 60 days")
    previous, recent = history[:-28], history[-28:]
    values = observed_values(previous, impute=simulated) + observed_values(recent, impute=simulated)
    prepared = [{"units_sold": value, "stockout": row["stockout"]}
                for row, value in zip(history, values)]
    return build_extended_features(prepared)


def training_arrays(candidates: list, simulated: bool) -> tuple:
    if len(candidates) < 20:
        raise ValueError("at least 20 fully observed training windows are required")
    if any(len(future) != 29 or any(value is None or (simulated and stockout is not False)
                                    for _, value, stockout in future)
           for _, _, _, future in candidates):
        raise ValueError("training requires 29 observed, uncensored target days")
    x = np.asarray([features(history, simulated) for _, _, history, _ in candidates])
    targets = {
        policy: [np.asarray([sum(value for _, value, _ in future[start:end])
                             for _, _, _, future in candidates])
                 for start, end in segments]
        for policy, segments in POLICIES.items()
    }
    return x, targets


def fit(candidates: list, simulated: bool, seed: int) -> tuple:
    x, targets = training_arrays(candidates, simulated)
    models = {
        "linear": {policy: train_models(x, y, seed, EXTENDED_FEATURES)
                   for policy, y in targets.items()},
        "log": {policy: train_models(x, [np.log1p(value) for value in y], seed, EXTENDED_FEATURES)
                for policy, y in targets.items()},
    }
    support = {
        policy: [{"positive": int(np.count_nonzero(y)), "zero": int(np.count_nonzero(y == 0))}
                 for y in values]
        for policy, values in targets.items()
    }
    if all(item["positive"] >= 20 and item["zero"] >= 20
           for items in support.values() for item in items):
        models["hurdle"] = {policy: train_hurdle(x, y, seed) for policy, y in targets.items()}
        hurdle_status = "trained"
    else:
        hurdle_status = "insufficient_segment_support"
    return models, {"training_windows": len(candidates), "hurdle": hurdle_status,
                    "segment_label_support": support}


def score(candidates: list, end: date, models: dict, groups: dict, simulated: bool,
          service_models: tuple | None = None, outcome_groups: bool = False,
          error_breakdown: bool = False, adaptive_models: dict | None = None) -> list:
    if service_models is not None and not simulated:
        raise ValueError("the service selector requires known simulated inventory")
    adaptive_models = {} if adaptive_models is None else adaptive_models
    if set(adaptive_models) & (set(models) | set(BASELINES) | {"service_selector"}):
        raise ValueError("adaptive model names must be distinct")
    for regular_method, _, sparse_method, _, threshold in adaptive_models.values():
        if (regular_method not in METHODS or sparse_method not in METHODS
                or isinstance(threshold, bool) or not isinstance(threshold, int) or not 0 <= threshold <= 28):
            raise ValueError("invalid adaptive expert or active-day threshold")
    predicted = {}
    routes = {}
    if candidates:
        x = np.asarray([features(history, simulated) for _, _, history, _ in candidates])
        cache = {}

        def expert_predictions(method, by_policy):
            cache_key = (method, id(by_policy))
            if cache_key in cache:
                return cache[cache_key]
            result = {}
            for policy in POLICIES:
                segments = np.column_stack([model.predict(x, num_threads=1) for model in by_policy[policy]])
                if method == "log":
                    with np.errstate(over="raise", invalid="raise"):
                        segments = np.expm1(segments)
                if not np.isfinite(segments).all():
                    raise ValueError(f"{method} returned non-finite predictions")
                result[policy] = np.cumsum(np.maximum(segments, 0), axis=1)
            cache[cache_key] = result
            return result

        for method, by_policy in models.items():
            predicted[method] = expert_predictions(method, by_policy)
        active_days = np.asarray([sum(row["units_sold"] > 0 for row in history[-28:])
                                  for _, _, history, _ in candidates])
        for name, (regular_method, regular_models, sparse_method, sparse_models, threshold) in adaptive_models.items():
            regular = expert_predictions(regular_method, regular_models)
            sparse = expert_predictions(sparse_method, sparse_models)
            routes[name] = active_days <= threshold
            predicted[name] = {policy: np.where(routes[name][:, None], sparse[policy], regular[policy])
                               for policy in POLICIES}
    pairs, series, origins, positive_series, positive_origins = (defaultdict(list), defaultdict(set),
                                                                 defaultdict(set), defaultdict(set),
                                                                 defaultdict(set))
    selected_methods = defaultdict(Counter)
    adaptive_routes = defaultdict(Counter)
    for index, (key, origin, history, future) in enumerate(candidates):
        labels = ("all", "history:positive" if any(row["units_sold"] > 0 for row in history[-28:])
                  else "history:zero", f"group:{groups[key]}")
        rates = {name: baseline(history, name, impute=simulated) for name in BASELINES}
        service_forecasts = {}
        selected = None
        if service_models is not None:
            current, next_day, impute = service_models
            selected = select_method(rolling_backtest(history, current, impute))
            service_forecasts = {
                "operational": predict_method(selected, current, history, impute),
                "next_day": predict_method(selected, next_day, history, impute),
            }
        for policy in POLICIES:
            offset = 0 if policy == "operational" else 1
            for h_index, horizon in enumerate(HORIZONS):
                target = future[offset:offset + horizon]
                if (len(target) != horizon or target[-1][0] > end
                        or any(value is None or (simulated and stockout is not False)
                               for _, value, stockout in target)):
                    continue
                actual = sum(value for _, value, _ in target)
                metric_labels = labels
                if outcome_groups and labels[1] == "history:zero":
                    outcome = "positive" if actual > 0 else "zero"
                    metric_labels += (f"history:zero/target:{outcome}",)
                methods = (*BASELINES, *models, *adaptive_models,
                           *(("service_selector",) if service_models is not None else ()))
                for method in methods:
                    prediction = (rates[method] * horizon if method in BASELINES
                                  else service_forecasts[policy][h_index] if method == "service_selector"
                                  else float(predicted[method][policy][index, h_index]))
                    for label in metric_labels:
                        metric_key = (policy, horizon, label, method)
                        pairs[metric_key].append((actual, prediction))
                        series[metric_key].add(key)
                        origins[metric_key].add(origin)
                        if actual > 0:
                            positive_series[metric_key].add(key)
                            positive_origins[metric_key].add(origin)
                        if method == "service_selector":
                            selected_methods[metric_key][selected] += 1
                        if method in adaptive_models:
                            adaptive_routes[metric_key]["sparse" if routes[method][index] else "regular"] += 1
    return [
        {"policy": policy, "horizon": horizon, "group": group, "method": method,
         "series": len(series[key]), "origin_dates": len(origins[key]),
         "positive_target_windows": sum(actual > 0 for actual, _ in values),
         "positive_target_series": len(positive_series[key]),
         "positive_target_origin_dates": len(positive_origins[key]),
         "actual_total": sum(actual for actual, _ in values), **metrics(values),
         **({"mean_overprediction": sum(max(prediction - actual, 0) for actual, prediction in values) / len(values),
             "mean_underprediction": sum(max(actual - prediction, 0) for actual, prediction in values) / len(values)}
            if error_breakdown else {}),
         **({"expert_routes": dict(adaptive_routes[key])} if method in adaptive_models else {}),
         **({"selected_methods": dict(selected_methods[key])} if method == "service_selector" else {})}
        for key, values in sorted(pairs.items())
        for policy, horizon, group, method in [key]
    ]


def select(validation: list, methods: tuple) -> dict:
    averages = {}
    expected = {(policy, horizon) for policy in POLICIES for horizon in HORIZONS}
    for method in methods:
        rows = [row for row in validation if row["group"] == "all" and row["method"] == method]
        if ({(row["policy"], row["horizon"]) for row in rows} != expected
                or len(rows) != len(expected) or any(row["wape"] is None for row in rows)):
            return {"status": "insufficient_support", "method": None}
        averages[method] = sum(row["wape"] for row in rows) / len(rows)
    for policy, horizon in expected:
        rows = [row for row in validation if row["group"] == "all" and row["method"] in methods
                and row["policy"] == policy and row["horizon"] == horizon]
        if len({(row["count"], row["series"], row["origin_dates"]) for row in rows}) != 1:
            raise ValueError("candidate validation support differs")
    return {"status": "selected", "method": min(methods, key=lambda method: (averages[method], methods.index(method))),
            "mean_validation_wape": averages,
            "minimum_origin_dates": min(row["origin_dates"] for row in validation
                                        if row["group"] == "all" and row["method"] in methods)}


def run(dataset: Path, profiles_path: Path, out: Path, seed: int, train_skus: int = 150,
        eval_skus: int = 90, days: int = 180, model_dir: Path | None = None) -> dict:
    if out.exists():
        raise FileExistsError(f"output already exists: {out}")
    if train_skus < 1 or eval_skus < 5 or days < 168:
        raise ValueError("positive training SKUs, at least five evaluation SKUs and 168 days are required")
    manifest_hash = file_hash(dataset / "manifest.json")
    profile_hash = file_hash(profiles_path)
    service_models = None
    service_info = {"status": "not_requested"}
    if model_dir is not None:
        metadata_hash = file_hash(model_dir / "metadata.json")
        metadata, current_models = load_model(model_dir)
        next_day_models = load_next_day_model(model_dir, metadata)
        if next_day_models is None:
            raise ValueError("service comparison requires next-day model artifacts")
        if metadata["impute_censored_history"] is not True:
            raise ValueError("service comparison requires the benchmark's imputed-history policy")
        service_models = (current_models, next_day_models, True)
        service_info = {"status": "enabled", "model_version": metadata["model_version"],
                        "metadata_sha256": metadata_hash, "checksums": metadata["checksums"]}
    manifest, profiles, strata, real, product_counts = load_transfer_inputs(dataset, profiles_path)
    train_end, validation_end, test_end = (iso_day(manifest[name])
                                           for name in ("train_end", "validation_end", "test_end"))
    sim_start = date(2025, 1, 1)
    sim_end = sim_start + timedelta(days=days - 1)
    simulated = {}
    sim_groups = {}
    for split, offset, count in (("train", 1, train_skus), ("validation", 3, eval_skus),
                                 ("test", 4, eval_skus)):
        simulated[split], sim_groups[split] = simulated_series(
            generate(profiles, split, seed + offset, count, days, sim_start))
    stress, stress_groups = simulated_series(
        generate_sparse_stress(manifest["target"], seed + 5, eval_skus, days, sim_start))
    stride = 1 if manifest["target"] == "recorded_purchase_events" else 7
    results = {}
    for domain, splits, is_sim in (("observed", real, False), ("simulated", simulated, True)):
        training, train_counts = windows(splits["train"], date.min, sim_end if is_sim else train_end,
                                         7, is_sim, True)
        models, fit_report = fit(training, is_sim, seed + 2)
        val, val_counts = windows(splits["validation"], date.min if is_sim else train_end + timedelta(days=1),
                                  sim_end if is_sim else validation_end, 28 if is_sim else stride, is_sim, False)
        val_scores = score(val, sim_end if is_sim else validation_end, models,
                           sim_groups["validation"] if is_sim else strata, is_sim)
        selection = select(val_scores, tuple(name for name in METHODS if name in models))
        chosen = {} if selection["method"] is None else {selection["method"]: models[selection["method"]]}
        test, test_counts = windows(splits["test"], date.min if is_sim else validation_end + timedelta(days=1),
                                    sim_end if is_sim else test_end, 28 if is_sim else stride, is_sim, False)
        domain_result = {
            "fit": fit_report, "window_selection": {"train": train_counts, "validation": val_counts,
                                                     "test": test_counts},
            "selection": selection, "validation": val_scores,
            "test": score(test, sim_end if is_sim else test_end, chosen,
                          sim_groups["test"] if is_sim else strata, is_sim,
                          service_models if is_sim else None),
        }
        if is_sim:
            stress_windows, stress_counts = windows(stress, date.min, sim_end, 28, True, False)
            domain_result["window_selection"]["stress"] = stress_counts
            domain_result["stress"] = score(stress_windows, sim_end, chosen, stress_groups, True, service_models)
        results[domain] = domain_result
    if (file_hash(dataset / "manifest.json") != manifest_hash or file_hash(profiles_path) != profile_hash
            or file_hash(dataset / "daily.csv") != manifest["normalized_sha256"]
            or file_hash(dataset / "strata.csv") != manifest["strata_sha256"]):
        raise ValueError("input changed during the benchmark")
    if model_dir is not None:
        if file_hash(model_dir / "metadata.json") != service_info["metadata_sha256"]:
            raise ValueError("service model metadata changed during the benchmark")
        names = [f"{prefix}{index}.txt" for prefix in ("segment-", "next-day-segment-") for index in range(3)]
        if any(file_hash(model_dir / name) != service_info["checksums"][name] for name in names):
            raise ValueError("service model changed during the benchmark")
    report = {
        "source_target": manifest["target"], "source_manifest_sha256": manifest_hash,
        "source_daily_sha256": manifest["normalized_sha256"], "source_strata_sha256": manifest["strata_sha256"],
        "profiles_sha256": profile_hash,
        "source_product_counts": product_counts,
        "code_sha256": {name: file_hash(Path(__file__).with_name(name))
                        for name in ("aligned_benchmark.py", "direct_transfer.py", "ml_priority_research.py",
                                     "research.py", "forecast_core.py", "features.py", "proxy_synthetic.py", "observed_research.py",
                                     "source_profiles.py", "hm_data.py", "synthetic.py", "sampling.py",
                                     "service.py")},
        "lightgbm_version": lgb.__version__, "numpy_version": np.__version__, "seed": seed,
        "source_splits": {name: manifest[name] for name in ("train_end", "validation_end", "test_end")},
        "simulated": {"train_skus": train_skus, "evaluation_skus": eval_skus, "days": days},
        "seed_offsets": {"simulated_train": 1, "model": 2, "simulated_validation": 3,
                         "simulated_test": 4, "sparse_stress": 5},
        "feature_names": list(EXTENDED_FEATURES),
        "service_comparison": service_info,
        "selection_policy": "For each domain independently, select an ML candidate using mean validation WAPE across both policies and three horizons; baseline methods do not select.",
        "results": results,
        "limitations": [
            "Observed transaction lines and purchase events are not verified POS units or latent demand; stock is unknown.",
            "The service stock guard cannot be applied to observed sources without inventing stock values.",
            "Simulated history uses the service stock guard and imputation; each scored simulated target must have no stockout.",
            "Training uses the same complete 29 future days for both policies; evaluation support is per horizon and policy.",
            "Inherited extended features use 84 as a scaling divisor even though history is capped at 60 days.",
            "Observed and simulated models are trained and selected separately; no units are converted or domains mixed.",
            "When enabled, the operational per-SKU service selector is compared only on simulated test and stress windows.",
            "The supplied artifact is used for the selector comparison; the running service's configuration is not inspected.",
            "Hurdle probabilities are not calibrated and log-target inversion may be biased.",
            "The observed test source and periods have already been inspected; simulated outcomes share assumptions with training.",
            "Sparse stress scenarios are simulated oracle labels, not observed product states.",
            "Sparse stress uses identical paths across source folds with the same seed; those results are not independent.",
            "Windows overlap and share series; low numbers of origin dates are weak evidence.",
            "No service model, selector, forecast or purchase order is changed or exported.",
        ],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as target:
        json.dump(report, target, indent=2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-dir", type=Path, help="optional service artifact for simulated selector comparison")
    args = parser.parse_args()
    report = run(args.dataset, args.profiles, args.out, args.seed, model_dir=args.model_dir)
    print(f"Research selections: { {name: result['selection'] for name, result in report['results'].items()} }; report: {args.out}")


if __name__ == "__main__":
    main()
