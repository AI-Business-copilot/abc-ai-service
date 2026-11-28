"""Explore sparse simulated training augmentation without changing the service."""

import argparse
import json
import random
from datetime import date, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np

from aligned_benchmark import BASELINES, METHODS, POLICIES, fit, score, windows
from direct_transfer import load_transfer_inputs, simulated_series
from hm_data import file_hash
from proxy_synthetic import STRESS_SCENARIOS, generate, generate_sparse_stress
from research import HORIZONS
from service import load_model, load_next_day_model

OFFSETS = {"regular_train": 11001, "sparse_train": 11002, "regular_validation": 12001,
           "sparse_validation": 12002, "regular_test": 13001, "sparse_test": 13002,
           "sampling": 14001, "model": 15001}
MIN_CLASS_WINDOWS = 20
MIN_CLASS_SERIES = 5
MIN_CLASS_ORIGINS = 3
COMPONENTS = ("regular", "sparse_positive", "sparse_zero", "sparse_all", "sparse_history_positive")
WEIGHT_SCHEMES = {
    "regular_focused": (0.4, 0.15, 0.15, 0.15, 0.15),
    "balanced": (0.2, 0.2, 0.2, 0.2, 0.2),
    "sparse_focused": (0.1, 0.225, 0.225, 0.225, 0.225),
}
SCENARIO_MIXTURES = {
    "uniform": dict(zip(STRESS_SCENARIOS, (0.2, 0.2, 0.2, 0.2, 0.2))),
    "dormant_heavy": dict(zip(STRESS_SCENARIOS, (0.3, 0.15, 0.1, 0.15, 0.3))),
    "resuming_heavy": dict(zip(STRESS_SCENARIOS, (0.1, 0.35, 0.2, 0.25, 0.1))),
}


def training_batches(regular: list, sparse: list, seed: int) -> tuple:
    size = min(len(regular), 2 * len(sparse))
    size -= size % 2
    if size < 20:
        raise ValueError("not enough matched regular and sparse training windows")
    rng = random.Random(seed)
    regular_sample = rng.sample(regular, size)
    sparse_sample = rng.sample(sparse, size // 2)
    augmented = regular_sample[:size // 2] + sparse_sample
    return regular_sample, augmented, {
        "windows_per_batch": size, "regular_available": len(regular), "sparse_available": len(sparse),
        "augmented_regular_windows": size // 2, "augmented_sparse_windows": size // 2,
        "regular_batch_series": len({item[0] for item in regular_sample}),
        "augmented_regular_series": len({item[0] for item in regular_sample[:size // 2]}),
        "augmented_sparse_series": len({item[0] for item in sparse_sample}),
    }


def quarter_mixed_batch(regular: list, augmented: list) -> tuple:
    size = len(regular)
    if size < 20 or size % 2 or len(augmented) != size or augmented[:size // 2] != regular[:size // 2]:
        raise ValueError("quarter mix requires matched regular and half-sparse batches")
    sparse_count = size // 4
    regular_part = regular[:size - sparse_count]
    sparse_part = augmented[size // 2:size // 2 + sparse_count]
    return regular_part + sparse_part, {
        "regular_windows": len(regular_part), "sparse_windows": len(sparse_part),
        "regular_series": len({item[0] for item in regular_part}),
        "sparse_series": len({item[0] for item in sparse_part}),
    }


def evaluate(candidates: list, end: date, model_sets: dict, groups: dict,
             service_models: tuple | None, error_breakdown: bool = False) -> list:
    result = []
    for index, (batch, models) in enumerate(model_sets.items()):
        rows = score(candidates, end, models, groups, True,
                     service_models if index == 0 else None, outcome_groups=True,
                     error_breakdown=error_breakdown)
        for row in rows:
            if row["method"] in models:
                row["method"] = f"{batch}:{row['method']}"
                result.append(row)
            elif index == 0 and row["method"] in (*BASELINES, "service_selector"):
                result.append(row)
    if not model_sets:
        return score(candidates, end, {}, groups, True, service_models, outcome_groups=True,
                     error_breakdown=error_breakdown)
    return result


def select(normal: list, sparse: list, methods: tuple, balanced: bool = False,
           component_weights: tuple | None = None) -> dict:
    if not methods or len(methods) != len(set(methods)):
        raise ValueError("selection requires distinct ML methods")
    if component_weights is not None:
        if (not balanced or len(component_weights) != len(COMPONENTS)
                or not all(np.isfinite(value) and value >= 0 for value in component_weights)
                or not np.isclose(sum(component_weights), 1.0, rtol=0, atol=1e-10)):
            raise ValueError("balanced component weights must be nonnegative and sum to one")
    scores = {method: [] for method in methods}
    support = []
    for policy in POLICIES:
        for horizon in HORIZONS:
            entries = {}
            components = [
                ("regular", normal, "all"),
                ("sparse_positive", sparse, "history:zero/target:positive"),
                ("sparse_zero", sparse, "history:zero/target:zero"),
            ]
            if balanced:
                components.extend((("sparse_all", sparse, "all"),
                                   ("sparse_history_positive", sparse, "history:positive")))
            for name, rows, group in components:
                matched = [row for row in rows if row["policy"] == policy and row["horizon"] == horizon
                           and row["group"] == group and row["method"] in methods]
                if len(matched) != len(methods) or {row["method"] for row in matched} != set(methods):
                    return {"status": "insufficient_support", "method": None,
                            "reason": f"missing {name} rows for {policy}/{horizon}"}
                if len({(row["count"], row["series"], row["origin_dates"], row["actual_total"])
                        for row in matched}) != 1:
                    raise ValueError("candidate validation support differs")
                entries[name] = {row["method"]: row for row in matched}
            reference = methods[0]
            pos, zero, regular = (entries[name][reference]
                                  for name in ("sparse_positive", "sparse_zero", "regular"))
            support.append({"policy": policy, "horizon": horizon,
                            "positive": {key: pos[key] for key in ("count", "series", "origin_dates")},
                            "zero": {key: zero[key] for key in ("count", "series", "origin_dates")}})
            if balanced:
                for name in ("sparse_all", "sparse_history_positive"):
                    row = entries[name][reference]
                    support[-1][name] = {key: row[key] for key in ("count", "series", "origin_dates")}
                    if (row["wape"] is None or row["actual_total"] <= 0
                            or row["count"] < MIN_CLASS_WINDOWS or row["series"] < MIN_CLASS_SERIES
                            or row["origin_dates"] < MIN_CLASS_ORIGINS):
                        return {"status": "insufficient_support", "method": None,
                                "reason": f"insufficient {name} for {policy}/{horizon}",
                                "support_checked": support}
            if (regular["wape"] is None or regular["origin_dates"] < MIN_CLASS_ORIGINS
                    or any(row["count"] < MIN_CLASS_WINDOWS or row["series"] < MIN_CLASS_SERIES
                           or row["origin_dates"] < MIN_CLASS_ORIGINS for row in (pos, zero))
                    or pos["actual_total"] <= 0):
                return {"status": "insufficient_support", "method": None,
                        "reason": f"insufficient outcomes for {policy}/{horizon}", "support_checked": support}
            positive_mean = pos["actual_total"] / pos["count"]
            for method in methods:
                a = entries["regular"][method]
                b = entries["sparse_positive"][method]
                c = entries["sparse_zero"][method]
                if a["wape"] is None or b["wape"] is None or c["mae"] is None:
                    raise ValueError("selection metrics are undefined despite supported outcomes")
                values = (a["wape"], b["wape"], c["mae"] / positive_mean)
                if balanced:
                    extra = (entries["sparse_all"][method]["wape"],
                             entries["sparse_history_positive"][method]["wape"])
                    if any(value is None for value in extra):
                        raise ValueError("balanced validation metrics are undefined despite supported outcomes")
                    values += extra
                if component_weights is None:
                    scores[method].extend(values)
                else:
                    scores[method].append(sum(weight * value for weight, value in zip(component_weights, values)))
    averages = {method: sum(values) / len(values) for method, values in scores.items()}
    return {"status": "selected",
            "method": min(methods, key=lambda method: (averages[method], methods.index(method))),
            "validation_objective": averages, "support": support}


def compare_selection(normal: list, sparse: list, model_sets: dict) -> dict:
    batches = tuple(model_sets)
    if len(batches) < 2:
        raise ValueError("comparison requires at least two training batches")
    selections = {}
    for batch, models in model_sets.items():
        methods = tuple(f"{batch}:{method}" for method in METHODS if method in models)
        selections[batch] = select(normal, sparse, methods)
    if any(result["status"] != "selected" for result in selections.values()):
        return {"status": "insufficient_support", "by_batch": selections, "matched_family": None}
    common = tuple(method for method in METHODS
                   if all(method in model_sets[batch] for batch in batches))
    if not common:
        raise ValueError("the training batches have no common model family")
    objectives = {
        method: sum(selections[batch]["validation_objective"][f"{batch}:{method}"]
                    for batch in batches) / len(batches)
        for method in common
    }
    return {"status": "selected", "by_batch": selections,
            "matched_family": min(common, key=lambda method: (objectives[method], common.index(method))),
            "matched_family_validation_objective": objectives}


def adaptive_candidates(model_sets: dict) -> tuple:
    candidates, descriptions = {}, {}
    for batch in ("quarter", "augmented"):
        for method in METHODS:
            if method not in model_sets["regular"] or method not in model_sets[batch]:
                continue
            for threshold in (0, 1, 3):
                name = f"gate{threshold}_{batch}_{method}"
                candidates[name] = (method, model_sets["regular"][method],
                                    method, model_sets[batch][method], threshold)
                descriptions[name] = {"regular_expert": f"regular:{method}",
                                      "sparse_expert": f"{batch}:{method}",
                                      "sparse_if_active_days_at_most": threshold}
    if not candidates:
        raise ValueError("adaptive comparison requires a common expert family")
    return candidates, descriptions


def evaluate_adaptive(candidates: list, end: date, gates: dict, groups: dict,
                      error_breakdown: bool = False) -> list:
    rows = score(candidates, end, {}, groups, True, outcome_groups=True,
                 error_breakdown=error_breakdown, adaptive_models=gates)
    return [row for row in rows if row["method"] in gates]


def scenario_sensitivity(rows: list, methods: tuple, mixtures: dict) -> list:
    if not methods or len(methods) != len(set(methods)):
        raise ValueError("scenario sensitivity requires distinct methods")
    for weights in mixtures.values():
        if (set(weights) != set(STRESS_SCENARIOS)
                or not all(np.isfinite(value) and value >= 0 for value in weights.values())
                or not np.isclose(sum(weights.values()), 1.0, rtol=0, atol=1e-10)):
            raise ValueError("scenario weights must cover all scenarios, be nonnegative and sum to one")
    results = []
    for policy in POLICIES:
        for horizon in HORIZONS:
            groups = {}
            reason = None
            for scenario in STRESS_SCENARIOS:
                matched = [row for row in rows if row["policy"] == policy and row["horizon"] == horizon
                           and row["group"] == f"group:{scenario}" and row["method"] in methods]
                if len(matched) != len(methods) or {row["method"] for row in matched} != set(methods):
                    reason = f"missing scenario {scenario}"
                    break
                if len({(row["count"], row["series"], row["origin_dates"], row["actual_total"])
                        for row in matched}) != 1:
                    raise ValueError("scenario test support differs between methods")
                reference = matched[0]
                if (reference["count"] < MIN_CLASS_WINDOWS or reference["series"] < MIN_CLASS_SERIES
                        or reference["origin_dates"] < MIN_CLASS_ORIGINS):
                    reason = f"insufficient scenario {scenario}"
                    break
                groups[scenario] = {row["method"]: row for row in matched}
            support = {name: {key: values[methods[0]][key] for key in ("count", "series", "origin_dates")}
                       for name, values in groups.items()}
            for mixture, weights in mixtures.items():
                for method in methods:
                    base = {"policy": policy, "horizon": horizon, "mixture": mixture,
                            "method": method, "support_checked": support}
                    if reason is not None:
                        results.append({**base, "status": "insufficient_support", "reason": reason})
                        continue
                    actual = sum(weights[s] * groups[s][method]["actual_total"] / groups[s][method]["count"]
                                 for s in STRESS_SCENARIOS)
                    over = sum(weights[s] * groups[s][method]["mean_overprediction"] for s in STRESS_SCENARIOS)
                    under = sum(weights[s] * groups[s][method]["mean_underprediction"] for s in STRESS_SCENARIOS)
                    results.append({**base, "status": "ok" if actual > 0 else "zero_actual",
                                    "mean_actual": actual, "mean_overprediction": over,
                                    "mean_underprediction": under, "mae": over + under,
                                    "wape": (over + under) / actual if actual > 0 else None})
    return results


def robust_select(normal: list, sparse: list, methods: tuple) -> dict:
    selections = {name: select(normal, sparse, methods, balanced=True, component_weights=weights)
                  for name, weights in WEIGHT_SCHEMES.items()}
    for name, selection in selections.items():
        if selection["status"] != "selected":
            return {"status": "insufficient_support", "method": None,
                    "reason": f"{name}: {selection['reason']}"}

    scenarios = scenario_sensitivity(sparse, methods, SCENARIO_MIXTURES)
    for row in scenarios:
        if row["status"] != "ok":
            return {"status": "insufficient_support", "method": None,
                    "reason": (f"{row['policy']}/{row['horizon']}/{row['mixture']}: "
                               f"{row.get('reason', row['status'])}"),
                    "validation_scenarios": scenarios}
        if not np.isfinite(row["wape"]):
            raise ValueError("non-finite scenario validation WAPE")

    objectives = {method: {} for method in methods}
    for method in methods:
        overall = [row["wape"] for row in sparse
                   if row["method"] == method and row["group"] == "all"
                   and row["policy"] in POLICIES and row["horizon"] in HORIZONS]
        if len(overall) != len(POLICIES) * len(HORIZONS) or not all(
                value is not None and np.isfinite(value) for value in overall):
            raise ValueError("invalid sparse overall validation WAPE")
        overall_mean = sum(overall) / len(overall)
        for scheme, weights in WEIGHT_SCHEMES.items():
            base = selections[scheme]["validation_objective"][method]
            for mixture in SCENARIO_MIXTURES:
                values = [row["wape"] for row in scenarios
                          if row["method"] == method and row["mixture"] == mixture]
                if len(values) != len(POLICIES) * len(HORIZONS):
                    raise ValueError("incomplete scenario validation WAPE")
                objective = base + weights[COMPONENTS.index("sparse_all")] * (
                    sum(values) / len(values) - overall_mean)
                if not np.isfinite(objective):
                    raise ValueError("non-finite robust validation objective")
                objectives[method][f"{scheme}/{mixture}"] = objective

    conditions = tuple(next(iter(objectives.values())))
    best = {condition: min(objectives[method][condition] for method in methods)
            for condition in conditions}
    regrets = {method: {condition: objectives[method][condition] - best[condition]
                        for condition in conditions} for method in methods}
    maximum = {method: max(regrets[method].values()) for method in methods}
    average = {method: sum(regrets[method].values()) / len(conditions) for method in methods}
    selected = min(methods, key=lambda method: (maximum[method], average[method], methods.index(method)))
    return {"status": "selected", "method": selected, "validation_objective": objectives,
            "validation_regret": regrets, "max_regret": maximum, "mean_regret": average,
            "validation_scenarios": scenarios}


def run(dataset: Path, profiles_path: Path, model_dir: Path, out: Path, seed: int,
        train_skus: int = 150, eval_skus: int = 150, days: int = 180,
        include_quarter_mix: bool = False, adaptive_history: bool = False,
        balanced_validation: bool = False, sensitivity: bool = False,
        robust_selection: bool = False) -> dict:
    if out.exists():
        raise FileExistsError(f"output already exists: {out}")
    if train_skus < 5 or eval_skus < 5 or days < 168:
        raise ValueError("at least five train/evaluation SKUs and 168 days are required")
    if balanced_validation and not adaptive_history:
        raise ValueError("balanced validation comparison requires adaptive history")
    if sensitivity and not balanced_validation:
        raise ValueError("sensitivity requires balanced validation")
    if robust_selection and not sensitivity:
        raise ValueError("robust selection requires sensitivity")
    manifest_hash, profile_hash = file_hash(dataset / "manifest.json"), file_hash(profiles_path)
    metadata_hash = file_hash(model_dir / "metadata.json")
    manifest, profiles, _, _, product_counts = load_transfer_inputs(dataset, profiles_path)
    metadata, current = load_model(model_dir)
    next_day = load_next_day_model(model_dir, metadata)
    if next_day is None or metadata["impute_censored_history"] is not True:
        raise ValueError("selector comparison needs next-day models and imputed-history policy")
    service_models = (current, next_day, True)
    start = date(2025, 1, 1)
    end = start + timedelta(days=days - 1)
    parts = {}
    counts = {}
    for split in ("train", "validation", "test"):
        count = train_skus if split == "train" else eval_skus
        regular_data = generate(profiles, split, seed + OFFSETS[f"regular_{split}"], count, days, start)
        sparse_partition = {"train": "training", "validation": "validation", "test": "stress"}[split]
        sparse_data = generate_sparse_stress(manifest["target"], seed + OFFSETS[f"sparse_{split}"],
                                             count, days, start, partition=sparse_partition)
        parts[split] = {}
        for domain, data in (("regular", regular_data), ("sparse", sparse_data)):
            series, groups = simulated_series(data)
            candidates, window_counts = windows(series, date.min, end, 7 if split == "train" else 28,
                                                True, split == "train")
            parts[split][domain] = (candidates, groups)
            counts[f"{domain}_{split}"] = window_counts
    regular_train = parts["train"]["regular"][0]
    sparse_train = parts["train"]["sparse"][0]
    regular_batch, augmented_batch, batch_report = training_batches(regular_train, sparse_train,
                                                                    seed + OFFSETS["sampling"])
    regular_models, regular_fit = fit(regular_batch, True, seed + OFFSETS["model"])
    augmented_models, augmented_fit = fit(augmented_batch, True, seed + OFFSETS["model"])
    model_sets = {"regular": regular_models, "augmented": augmented_models}
    fit_reports = {"regular": regular_fit, "augmented": augmented_fit}
    if include_quarter_mix or adaptive_history:
        quarter_batch, quarter_sampling = quarter_mixed_batch(regular_batch, augmented_batch)
        quarter_models, quarter_fit = fit(quarter_batch, True, seed + OFFSETS["model"])
        model_sets["quarter"] = quarter_models
        fit_reports["quarter"] = quarter_fit
        batch_report["quarter"] = quarter_sampling
    methods = tuple(f"{batch}:{method}" for batch, models in model_sets.items()
                    for method in METHODS if method in models)
    validation = {}
    for domain in ("regular", "sparse"):
        candidates, groups = parts["validation"][domain]
        validation[domain] = evaluate(candidates, end, model_sets, groups, service_models,
                                      error_breakdown=robust_selection)
    selection = select(validation["regular"], validation["sparse"], methods)
    comparison = compare_selection(validation["regular"], validation["sparse"], model_sets)
    adaptive = None
    gates = {}
    if adaptive_history:
        gates, descriptions = adaptive_candidates(model_sets)
        adaptive_validation = {}
        for domain in ("regular", "sparse"):
            candidates, groups = parts["validation"][domain]
            adaptive_validation[domain] = evaluate_adaptive(candidates, end, gates, groups,
                                                            error_breakdown=robust_selection)
        gate_selection = select(adaptive_validation["regular"], adaptive_validation["sparse"], tuple(gates))
        combined_selection = select(validation["regular"] + adaptive_validation["regular"],
                                    validation["sparse"] + adaptive_validation["sparse"],
                                    methods + tuple(gates))
        adaptive = {"candidates": descriptions, "validation": adaptive_validation,
                    "gate_selection": gate_selection, "combined_selection": combined_selection}
        if balanced_validation:
            combined_normal = validation["regular"] + adaptive_validation["regular"]
            combined_sparse = validation["sparse"] + adaptive_validation["sparse"]
            adaptive["balanced_validation"] = {
                "single": select(validation["regular"], validation["sparse"], methods, balanced=True),
                "gate": select(adaptive_validation["regular"], adaptive_validation["sparse"],
                               tuple(gates), balanced=True),
                "combined": select(combined_normal, combined_sparse, methods + tuple(gates), balanced=True),
                "minimum_additional_support": {"windows": MIN_CLASS_WINDOWS, "series": MIN_CLASS_SERIES,
                                               "origin_dates": MIN_CLASS_ORIGINS},
                "policy": (
                    "Equal mean over two policies, three horizons, and five validation components: "
                    "regular overall WAPE, sparse overall WAPE, sparse positive-history WAPE, "
                    "sparse zero-history positive-target WAPE, and sparse zero-history zero-target MAE "
                    "divided by the positive-target mean. Overlapping groups are deliberately weighted separately."
                ),
            }
            if sensitivity:
                schemes = {}
                for name, weights in WEIGHT_SCHEMES.items():
                    selection_result = (adaptive["balanced_validation"]["combined"] if name == "balanced"
                                        else select(combined_normal, combined_sparse, methods + tuple(gates),
                                                    balanced=True, component_weights=weights))
                    schemes[name] = {"weights": dict(zip(COMPONENTS, weights)), "selection": selection_result}
                adaptive["sensitivity"] = {"weight_schemes": schemes, "scenario_mixtures": SCENARIO_MIXTURES,
                                           "scenario_method": (
                                               "Reweight per-scenario mean error and actual by scenario share among "
                                               "eligible test windows; test labels are never used for selection."
                                           )}
                if robust_selection:
                    adaptive["robust_selection"] = robust_select(
                        combined_normal, combined_sparse, methods + tuple(gates))
    chosen = {}
    if selection["method"] is not None:
        batch, method = selection["method"].split(":")
        chosen = {batch: {method: model_sets[batch][method]}}
    comparison_models = {batch: dict(models) for batch, models in chosen.items()}
    if comparison["status"] == "selected":
        for batch in model_sets:
            batch_method = comparison["by_batch"][batch]["method"].split(":")[1]
            family = comparison["matched_family"]
            comparison_models.setdefault(batch, {}).update(
                {method: model_sets[batch][method] for method in (batch_method, family)})
    selected_gates = {}
    if adaptive is not None:
        gate_names = [adaptive["gate_selection"]["method"]]
        if balanced_validation:
            balanced = adaptive["balanced_validation"]
            gate_names.append(balanced["gate"]["method"])
            single_name = balanced["single"]["method"]
            if single_name is not None:
                batch, method = single_name.split(":")
                comparison_models.setdefault(batch, {})[method] = model_sets[batch][method]
            if sensitivity:
                for scheme in adaptive["sensitivity"]["weight_schemes"].values():
                    name = scheme["selection"]["method"]
                    if name in gates:
                        gate_names.append(name)
                    elif name is not None:
                        batch, method = name.split(":")
                        comparison_models.setdefault(batch, {})[method] = model_sets[batch][method]
                if robust_selection:
                    name = adaptive["robust_selection"]["method"]
                    if name in gates:
                        gate_names.append(name)
                    elif name is not None:
                        batch, method = name.split(":")
                        comparison_models.setdefault(batch, {})[method] = model_sets[batch][method]
        selected_gates = {name: gates[name] for name in gate_names if name is not None}
    for gate_name in selected_gates:
        for expert in ("regular_expert", "sparse_expert"):
            batch, method = descriptions[gate_name][expert].split(":")
            comparison_models.setdefault(batch, {})[method] = model_sets[batch][method]
    test = {}
    comparison_test = {}
    for domain in ("regular", "sparse"):
        candidates, groups = parts["test"][domain]
        rows = evaluate(candidates, end, comparison_models, groups, service_models, error_breakdown=True)
        comparison_test[domain] = rows
        test[domain] = [row for row in rows
                        if row["method"] == selection["method"]
                        or row["method"] in (*BASELINES, "service_selector")]
    comparison["test"] = comparison_test
    if adaptive is not None:
        adaptive["test"] = {}
        for domain in ("regular", "sparse"):
            candidates, groups = parts["test"][domain]
            adaptive["test"][domain] = comparison_test[domain] + evaluate_adaptive(
                candidates, end, selected_gates, groups, error_breakdown=True)
        if sensitivity:
            selected = tuple(dict.fromkeys(
                [item["selection"]["method"] for item in adaptive["sensitivity"]["weight_schemes"].values()
                 if item["selection"]["method"] is not None]
                + ([adaptive["robust_selection"]["method"]]
                   if robust_selection and adaptive["robust_selection"]["method"] is not None else [])))
            if selected:
                adaptive["sensitivity"]["scenario_status"] = "evaluated"
                adaptive["sensitivity"]["scenario_test"] = scenario_sensitivity(
                    adaptive["test"]["sparse"], selected + ("service_selector",), SCENARIO_MIXTURES)
            else:
                adaptive["sensitivity"]["scenario_status"] = "not_evaluated_no_validation_selection"
                adaptive["sensitivity"]["scenario_test"] = []
    if (file_hash(dataset / "manifest.json") != manifest_hash or file_hash(profiles_path) != profile_hash
            or file_hash(dataset / "daily.csv") != manifest["normalized_sha256"]
            or file_hash(dataset / "strata.csv") != manifest["strata_sha256"]
            or file_hash(model_dir / "metadata.json") != metadata_hash):
        raise ValueError("input changed during the experiment")
    model_names = [f"{prefix}{i}.txt" for prefix in ("segment-", "next-day-segment-") for i in range(3)]
    if any(file_hash(model_dir / name) != metadata["checksums"][name] for name in model_names):
        raise ValueError("service model changed during the experiment")
    report = {
        "source_target": manifest["target"], "source_manifest_sha256": manifest_hash,
        "source_daily_sha256": manifest["normalized_sha256"], "source_strata_sha256": manifest["strata_sha256"],
        "profiles_sha256": profile_hash, "source_product_counts": product_counts,
        "service_model_version": metadata["model_version"], "service_metadata_sha256": metadata_hash,
        "service_model_checksums": metadata["checksums"],
        "code_sha256": {name: file_hash(Path(__file__).with_name(name))
                        for name in ("sparse_mix_research.py", "aligned_benchmark.py", "proxy_synthetic.py",
                                     "direct_transfer.py", "ml_priority_research.py", "research.py", "forecast_core.py", "features.py",
                                     "source_profiles.py", "observed_research.py", "synthetic.py",
                                     "sampling.py", "hm_data.py", "service.py")},
        "lightgbm_version": lgb.__version__, "numpy_version": np.__version__, "seed": seed,
        "seed_offsets": OFFSETS, "simulated": {"train_skus_per_domain": train_skus,
                                                "evaluation_skus_per_domain": eval_skus, "days": days},
        "training": {"sampling": batch_report, **fit_reports},
        "window_selection": counts, "selection": selection, "validation": validation, "test": test,
        "paired_comparison": comparison,
        **({"adaptive_history": adaptive} if adaptive is not None else {}),
        "selection_policy": (
            "Equal mean over two policies, three horizons, and three validation components: "
            "regular overall WAPE, sparse zero-history positive-target WAPE, and sparse zero-history "
            "zero-target MAE divided by positive-target mean. Select ML only; baselines are not used in selection."
        ),
        "minimum_sparse_validation_support": {"windows_per_outcome": MIN_CLASS_WINDOWS,
                                              "series_per_outcome": MIN_CLASS_SERIES,
                                              "origin_dates_per_outcome": MIN_CLASS_ORIGINS},
        "limitations": [
            "All training batches use simulated POS units; source profiles are dimensionless proxies, not observed POS.",
            "Sparse training and validation use different seeds and IDs but the same artificial generator and scenario proportions.",
            "The same seeds generate identical sparse paths across source profiles; sources and windows are not independent replicates.",
            "Positive/zero future labels are used only for validation selection and diagnostics, never as input features.",
            "The equal objective weights, sampling mixture and support thresholds are exploratory, not calibrated business costs.",
            "Matched family minimizes the mean of the batches' validation objectives; test never chooses the family.",
            "Mean over/underprediction is forecast error in simulated units, not inventory cost or observed lost sales.",
            "Adaptive experts use observed active days in the last 28 days; they never use future outcomes or scenario labels.",
            *(["Robust selection uses simulated oracle scenario labels and future outcomes on validation only; "
               "they are not prediction features. Scenario reweighting changes only the sparse overall component."]
              if robust_selection else []),
            "The adaptive forecast uses two separately fitted experts, so its fitting cost exceeds a single expert.",
            "Selector comparisons use the supplied artifact, not a check of the running service's configuration.",
            "The available sources and generator have been previously inspected; test is exploratory, not an independent holdout.",
            "Stockouts and missing inventory are handled as in the aligned benchmark; latent demand is never used as a label or feature.",
            "No model is exported, promoted or connected to service or purchase orders.",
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
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-quarter-mix", action="store_true",
                        help="also train an approximately 25%% sparse batch with the same window budget")
    parser.add_argument("--adaptive-history", action="store_true",
                        help="evaluate two-expert gates based on observed active days; also fits the quarter mix")
    parser.add_argument("--balanced-validation", action="store_true",
                        help="also select with sparse overall and positive-history validation metrics")
    parser.add_argument("--sensitivity", action="store_true",
                        help="compare fixed validation weights and diagnostic test scenario mixtures")
    parser.add_argument("--robust-selection", action="store_true",
                        help="select ML by worst validation regret over fixed weights and scenario mixtures")
    args = parser.parse_args()
    if args.balanced_validation and not args.adaptive_history:
        parser.error("--balanced-validation requires --adaptive-history")
    if args.sensitivity and not args.balanced_validation:
        parser.error("--sensitivity requires --balanced-validation")
    if args.robust_selection and not args.sensitivity:
        parser.error("--robust-selection requires --sensitivity")
    report = run(args.dataset, args.profiles, args.model_dir, args.out, args.seed,
                 include_quarter_mix=args.include_quarter_mix, adaptive_history=args.adaptive_history,
                 balanced_validation=args.balanced_validation, sensitivity=args.sensitivity,
                 robust_selection=args.robust_selection)
    print(f"Validation selection: {report['selection']['status']} {report['selection']['method']}; report: {args.out}")
    if args.adaptive_history:
        adaptive = report["adaptive_history"]
        print(f"Adaptive selection: {adaptive['gate_selection']['status']} {adaptive['gate_selection']['method']}; "
              f"combined selection: {adaptive['combined_selection']['status']} "
              f"{adaptive['combined_selection']['method']}")
        if args.balanced_validation:
            balanced = adaptive["balanced_validation"]
            print(f"Balanced selection: {balanced['combined']['status']} {balanced['combined']['method']}")
            if args.sensitivity:
                for name, scheme in adaptive["sensitivity"]["weight_schemes"].items():
                    print(f"{name}: {scheme['selection']['status']} {scheme['selection']['method']}")
                if args.robust_selection:
                    robust = adaptive["robust_selection"]
                    print(f"Robust selection: {robust['status']} {robust['method']}")


if __name__ == "__main__":
    main()
