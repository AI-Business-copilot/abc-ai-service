"""Explore validation-only hurdle probability calibration; never modify the service."""

import argparse
import hashlib
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from direct_transfer import extended_histories, load_transfer_inputs, make_windows, simulated_series
from hm_data import file_hash, iso_day
from ml_priority_research import HurdleSegment, build_extended_features, fit_candidates, score
from proxy_synthetic import generate as generate_proxy
from proxy_synthetic import generate_sparse_stress
from research import HORIZONS, SEGMENTS

HURDLE_METHODS = tuple(f"{domain}_hurdle84" for domain in ("real", "synthetic", "mixed"))


def calibration_partition(key: tuple) -> str:
    digest = hashlib.sha256(f"calibration-v1:{key[1]}".encode("utf-8")).digest()
    return "calibration" if digest[0] < 128 else "selection"


def split_windows(windows: list, histories: list) -> dict:
    if len(windows) != len(histories):
        raise ValueError("histories must match windows")
    partitions = {name: ([], []) for name in ("calibration", "selection")}
    for window, history in zip(windows, histories):
        selected_windows, selected_histories = partitions[calibration_partition(window[0])]
        selected_windows.append(window)
        selected_histories.append(history)
    return partitions


def fit_offset(probabilities: list, labels: list, weights: list) -> float:
    probabilities = np.asarray(probabilities, dtype=float)
    labels = np.asarray(labels, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if (probabilities.ndim != 1 or not len(probabilities) or labels.shape != probabilities.shape
            or weights.shape != probabilities.shape or not np.isfinite(probabilities).all()
            or not np.isfinite(labels).all() or not np.isfinite(weights).all()
            or np.any(probabilities < 0) or np.any(probabilities > 1)
            or not np.isin(labels, [0, 1]).all() or np.any(weights <= 0)
            or not np.any(labels == 0) or not np.any(labels == 1)):
        raise ValueError("calibration requires valid probabilities and both outcome classes")
    logits = np.log(np.clip(probabilities, 1e-6, 1 - 1e-6) /
                    (1 - np.clip(probabilities, 1e-6, 1 - 1e-6)))
    target = float(np.average(labels, weights=weights))
    low, high = -40.0, 40.0
    for _ in range(100):
        offset = (low + high) / 2
        adjusted = 1 / (1 + np.exp(-np.clip(logits + offset, -40, 40)))
        if np.average(adjusted, weights=weights) < target:
            low = offset
        else:
            high = offset
    return (low + high) / 2


class OffsetProbability:
    def __init__(self, model, offset: float):
        self.model = model
        self.offset = offset

    def predict(self, features, num_threads=1):
        probability = np.asarray(self.model.predict(features, num_threads=num_threads), dtype=float)
        if not np.isfinite(probability).all() or np.any(probability < 0) or np.any(probability > 1):
            raise ValueError("invalid uncalibrated probability")
        probability = np.clip(probability, 1e-6, 1 - 1e-6)
        logits = np.log(probability / (1 - probability)) + self.offset
        return 1 / (1 + np.exp(-np.clip(logits, -40, 40)))


def eligible_segments(windows: list, histories: list, cutoff: date, simulated: bool,
                      start: int, end: int) -> list:
    if len(windows) != len(histories):
        raise ValueError("histories must match windows")
    selected = []
    for window, history in zip(windows, histories):
        future = window[3][start:end]
        if (len(future) == end - start and future[-1][0] <= cutoff
                and all(value is not None and (not simulated or stockout is False)
                        for _, value, stockout in future)):
            selected.append((window, history, int(sum(value for _, value, _ in future) > 0)))
    return selected


def calibrate(models: list, sources: dict) -> tuple:
    calibrated, diagnostics = [], []
    for index, (start, end) in enumerate(SEGMENTS):
        per_source = {}
        for name, (windows, histories, cutoff, simulated) in sources.items():
            selected = eligible_segments(windows, histories, cutoff, simulated, start, end)
            labels = np.asarray([row[2] for row in selected], dtype=int)
            per_source[name] = {
                "selected": selected, "labels": labels,
                "support": {"windows": len(selected), "positive": int(labels.sum()),
                            "zero": int(len(labels) - labels.sum()),
                            "products": len({row[0][0][1] for row in selected}),
                            "origin_dates": len({row[0][1] for row in selected})},
            }
        support = {name: data["support"] for name, data in per_source.items()}
        sufficient = all(item["positive"] >= 5 and item["zero"] >= 5
                         and item["products"] >= 5 and item["origin_dates"] >= 3
                         for item in support.values())
        sufficient = sufficient and sum(item["positive"] for item in support.values()) >= 20
        sufficient = sufficient and sum(item["zero"] for item in support.values()) >= 20
        if not sufficient:
            diagnostics.append({"segment": [start + 1, end], "status": "insufficient_support",
                                "support": support})
            continue
        all_probabilities, all_labels, all_weights = [], [], []
        for data in per_source.values():
            features = np.asarray([build_extended_features(row[1]) for row in data["selected"]])
            probabilities = models[index].occurrence.predict(features, num_threads=1)
            all_probabilities.extend(probabilities)
            all_labels.extend(data["labels"])
            all_weights.extend([1 / len(data["labels"])] * len(data["labels"]))
        offset = fit_offset(all_probabilities, all_labels, all_weights)
        calibrated.append(HurdleSegment(OffsetProbability(models[index].occurrence, offset),
                                        models[index].magnitude))
        diagnostics.append({"segment": [start + 1, end], "status": "fitted", "offset": offset,
                            "support": support})
    return (calibrated if len(calibrated) == len(SEGMENTS) else None), diagnostics


def probability_scores(windows: list, histories: list, cutoff: date, simulated: bool,
                       models: dict, adjusted: dict) -> list:
    result = []
    for index, (start, end) in enumerate(SEGMENTS):
        selected = eligible_segments(windows, histories, cutoff, simulated, start, end)
        if not selected:
            continue
        features = np.asarray([build_extended_features(row[1]) for row in selected])
        labels = np.asarray([row[2] for row in selected])
        for name, segments in models.items():
            candidates = [(name, segments[index].occurrence)]
            if name in adjusted:
                candidates.append((name + "_calibrated", adjusted[name][index].occurrence))
            for method, occurrence in candidates:
                probabilities = np.asarray(occurrence.predict(features, num_threads=1), dtype=float)
                if (probabilities.shape != labels.shape or not np.isfinite(probabilities).all()
                        or np.any(probabilities < 0) or np.any(probabilities > 1)):
                    raise ValueError("invalid probability predictions")
                for group in ("all", "history:zero", "history:positive"):
                    indices = [i for i, row in enumerate(selected)
                               if group == "all" or
                               (any(item["units_sold"] for item in row[0][2]) == (group == "history:positive"))]
                    if not indices:
                        continue
                    p, y = probabilities[indices], labels[indices]
                    result.append({
                        "method": method, "segment": [start + 1, end], "group": group,
                        "count": len(indices), "positive": int(y.sum()),
                        "series": len({selected[i][0][0] for i in indices}),
                        "origin_dates": len({selected[i][0][1] for i in indices}),
                        "mean_probability": float(p.mean()), "observed_rate": float(y.mean()),
                        "brier": float(np.mean((p - y) ** 2)),
                    })
    return result


def compare(windows: list, cutoff: date, models: dict, adjusted: dict,
            groups: dict, simulated: bool, histories: list) -> list:
    rows = score(windows, cutoff, models, groups, simulated, histories)
    if adjusted:
        corrected = score(windows, cutoff, adjusted, groups, simulated, histories)
        for row in corrected:
            if row["method"] in adjusted:
                row["method"] += "_calibrated"
                rows.append(row)
    return rows


def select(validation: dict, methods: list) -> dict:
    scores = {method: [] for method in methods}
    for rows in validation.values():
        for horizon in HORIZONS:
            selected = [row for row in rows if row["method"] in scores and row["group"] == "all"
                        and row["horizon"] == horizon]
            if (len(selected) != len(methods) or {row["method"] for row in selected} != set(methods)
                    or len({(row["count"], row["series"], row["origin_dates"]) for row in selected}) != 1
                    or any(row["wape"] is None for row in selected)):
                raise ValueError("selection requires comparable validation windows with defined WAPE")
            for row in selected:
                scores[row["method"]].append(row["wape"])
    averages = {method: sum(values) / len(values) for method, values in scores.items()}
    method = min(methods, key=lambda item: (averages[item], methods.index(item)))
    return {"method": method, "candidate_mean_validation_wape": averages}


def run(dataset: Path, profiles_path: Path, out: Path, seed: int,
        train_skus: int = 150, eval_skus: int = 90, days: int = 180) -> dict:
    if out.exists():
        raise FileExistsError(f"output already exists: {out}")
    if train_skus < 1 or eval_skus < 5 or days < 168:
        raise ValueError("positive training SKUs, at least five evaluation SKUs and 168 days are required")
    manifest, profiles, strata, splits, product_counts = load_transfer_inputs(dataset, profiles_path)
    train_end, validation_end, test_end = (iso_day(manifest[name])
                                           for name in ("train_end", "validation_end", "test_end"))
    start = date(2025, 1, 1)
    sim_end = start + timedelta(days=days - 1)
    stride = 1 if manifest["target"] == "recorded_purchase_events" else 7
    real_train, _ = make_windows(splits["train"], date.min, train_end, 7, True, False, True,
                                 allow_zero_training=True)
    sim_train, _ = simulated_series(generate_proxy(profiles, "train", seed + 1, train_skus, days, start))
    sim_train_windows, _ = make_windows(sim_train, date.min, sim_end, 7, True, True, True,
                                       allow_zero_training=True)
    all_models, training = fit_candidates(real_train, sim_train_windows, seed + 2,
                                          extended_histories(real_train, splits["train"], False),
                                          extended_histories(sim_train_windows, sim_train, True))
    models = {name: all_models[name] for name in HURDLE_METHODS}
    real_validation, _ = make_windows(splits["validation"], train_end + timedelta(days=1),
                                      validation_end, stride, False, False, True)
    sim_validation, sim_groups = simulated_series(
        generate_proxy(profiles, "validation", seed + 3, eval_skus, days, start))
    sim_windows, _ = make_windows(sim_validation, date.min, sim_end, 28, False, True, True)
    real_parts = split_windows(real_validation, extended_histories(real_validation, splits["validation"], False))
    sim_parts = split_windows(sim_windows, extended_histories(sim_windows, sim_validation, True))
    sources = {"real": (*real_parts["calibration"], validation_end, False),
               "simulated": (*sim_parts["calibration"], sim_end, True)}
    adjusted, calibration = {}, {}
    for name in HURDLE_METHODS:
        corrected, diagnostic = calibrate(models[name], sources)
        calibration[name] = diagnostic
        if corrected is not None:
            adjusted[name] = corrected
    validation = {
        "real": compare(real_parts["selection"][0], validation_end, models, adjusted, strata, False,
                        real_parts["selection"][1]),
        "simulated": compare(sim_parts["selection"][0], sim_end, models, adjusted, sim_groups, True,
                             sim_parts["selection"][1]),
    }
    methods = list(HURDLE_METHODS) + [name + "_calibrated" for name in HURDLE_METHODS if name in adjusted]
    selection = select(validation, methods)
    real_test, _ = make_windows(splits["test"], validation_end + timedelta(days=1),
                                test_end, stride, False, False, True)
    sim_test, test_groups = simulated_series(generate_proxy(profiles, "test", seed + 4, eval_skus, days, start))
    test_windows, _ = make_windows(sim_test, date.min, sim_end, 28, False, True, True)
    stress, stress_groups = simulated_series(
        generate_sparse_stress(manifest["target"], seed + 5, eval_skus, days, start, partition="stress"))
    stress_windows, _ = make_windows(stress, date.min, sim_end, 28, False, True, True)
    test_histories = {
        "real": extended_histories(real_test, splits["test"], False),
        "simulated": extended_histories(test_windows, sim_test, True),
        "sparse_stress": extended_histories(stress_windows, stress, True),
    }
    report = {
        "target": manifest["target"], "source_manifest_sha256": file_hash(dataset / "manifest.json"),
        "source_daily_sha256": manifest["normalized_sha256"], "profiles_sha256": file_hash(profiles_path),
        "code_sha256": {name: file_hash(Path(__file__).with_name(name))
                        for name in ("sparse_calibration.py", "ml_priority_research.py", "direct_transfer.py",
                                     "research.py", "forecast_core.py", "proxy_synthetic.py", "features.py")},
        "seed": seed, "train_skus": train_skus, "eval_skus": eval_skus, "days": days,
        "source_product_counts": product_counts, "training_windows": training,
        "calibration_policy": "Product-hash halves of validation; pooled real and simulated domains equally weighted. "
                              "Segment probability intercept only; require each domain >=5 positive and zero windows, "
                              "5 products, 3 origin dates and pooled >=20 positive and zero windows.",
        "calibration": calibration, "validation": validation, "validation_selection": selection,
        "probability_validation": {
            "real": probability_scores(*real_parts["selection"], validation_end, False, models, adjusted),
            "simulated": probability_scores(*sim_parts["selection"], sim_end, True, models, adjusted),
        },
        "probability_test": {
            "real": probability_scores(real_test, test_histories["real"], test_end, False, models, adjusted),
            "simulated": probability_scores(test_windows, test_histories["simulated"], sim_end, True, models, adjusted),
            "sparse_stress": probability_scores(stress_windows, test_histories["sparse_stress"],
                                                sim_end, True, models, adjusted),
        },
        "test": {
            "real": compare(real_test, test_end, models, adjusted, strata, False,
                            test_histories["real"]),
            "simulated": compare(test_windows, sim_end, models, adjusted, test_groups, True,
                                 test_histories["simulated"]),
            "sparse_stress": compare(stress_windows, sim_end, models, adjusted, stress_groups, True,
                                     test_histories["sparse_stress"]),
        },
        "limitations": manifest["limitations"] + profiles["limitations"] + [
            "Calibration pools observed source and simulated labels; it is not calibration for real Vietnam POS.",
            "Simulated validation products may reuse source weekday profiles across calibration and selection.",
            "The source and test products and periods have previously been inspected; test results are exploratory.",
            "Windows overlap and are not independent; support thresholds do not guarantee calibrated probabilities.",
            "Source stockouts remain unknown; simulated stockout windows are excluded.",
            "Selection compares hurdle candidates only, not the complete previous set of ML candidates.",
            "Uses up to 84 history days and day 1-28 segments, unlike the operational next-day forecast.",
            "No service artifacts or operational forecasts are changed.",
        ],
    }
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
    args = parser.parse_args()
    report = run(args.dataset, args.profiles, args.out, args.seed, args.train_skus, args.eval_skus, args.days)
    print(f"Exploratory hurdle candidate: {report['validation_selection']['method']}; report: {args.out}")


if __name__ == "__main__":
    main()
