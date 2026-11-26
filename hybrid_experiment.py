"""Compare original and source-shape-informed simulated POS training."""

import argparse
import json
import random
from collections import defaultdict
from datetime import date
from pathlib import Path

import lightgbm as lgb
import numpy as np

from features import feature_vector
from hm_data import file_hash
from proxy_synthetic import generate as generate_proxy
from research import HORIZONS, baseline, metrics, train_models, train_rows
from source_profiles import verify_disjoint
from synthetic import generate as generate_original


METHODS = ("mean_28", "ses", "croston_sba", "synthetic", "source_shape", "mixed")


def fit_candidates(original: dict, proxy: dict, seed: int) -> tuple:
    old_x, old_y = train_rows(original["variants"], len(original["variants"][0]["days"]), True)
    proxy_x, proxy_y = train_rows(proxy["variants"], len(proxy["variants"][0]["days"]), True)
    size = min(len(old_x), len(proxy_x))
    size -= size % 2
    if size < 20:
        raise ValueError("not enough matched training windows")
    rng = random.Random(seed)
    old_ids = rng.sample(range(len(old_x)), size)
    proxy_ids = rng.sample(range(len(proxy_x)), size)
    batches = {
        "synthetic": (old_x[old_ids], [values[old_ids] for values in old_y]),
        "source_shape": (proxy_x[proxy_ids], [values[proxy_ids] for values in proxy_y]),
        "mixed": (
            np.concatenate((old_x[old_ids[:size // 2]], proxy_x[proxy_ids[:size // 2]])),
            [np.concatenate((a[old_ids[:size // 2]], b[proxy_ids[:size // 2]]))
             for a, b in zip(old_y, proxy_y)],
        ),
    }
    return {name: train_models(x, y, seed) for name, (x, y) in batches.items()}, {
        "original_available": len(old_x),
        "source_shape_available": len(proxy_x),
        "windows_per_model": size,
        "mixed_windows_per_source": size // 2,
    }


def score(dataset: dict, models: dict) -> list:
    windows = []
    for variant in dataset["variants"]:
        days = variant["days"]
        for origin in range(28, len(days) - 28 + 1, 28):
            history = days[:origin]
            if sum(row["stockout"] is False for row in history[-28:]) < 7:
                continue
            windows.append((variant["scenario"], history, days[origin:origin + 28]))
    if not windows:
        raise ValueError("no evaluable simulated windows")
    features = np.asarray([feature_vector(history, impute=True) for _, history, _ in windows])
    predictions = {}
    for name, candidate in models.items():
        segments = np.column_stack([model.predict(features, num_threads=1) for model in candidate])
        if not np.isfinite(segments).all():
            raise ValueError(f"{name} returned a non-finite forecast")
        predictions[name] = np.cumsum(np.maximum(segments, 0), axis=1)
    scenarios = {"all"} | {variant["scenario"] for variant in dataset["variants"]}
    groups = defaultdict(list, {
        (method, horizon, scenario, target): []
        for method in METHODS for horizon in HORIZONS for scenario in scenarios
        for target in ("latent", "observed_uncensored")
    })
    for index, (scenario, history, future) in enumerate(windows):
        rates = {method: baseline(history, method, True) for method in METHODS[:3]}
        for h_index, horizon in enumerate(HORIZONS):
            target = future[:horizon]
            latent = sum(row["latent_demand"] for row in target)
            observed = sum(row["units_sold"] for row in target)
            uncensored = all(row["stockout"] is False for row in target)
            for method in METHODS:
                prediction = (rates[method] * horizon if method in rates
                              else float(predictions[method][index, h_index]))
                for group in ("all", scenario):
                    groups[(method, horizon, group, "latent")].append((latent, prediction))
                    if uncensored:
                        groups[(method, horizon, group, "observed_uncensored")].append((observed, prediction))
    return [
        {"method": method, "horizon": horizon, "scenario": scenario, "target": target,
         **metrics(pairs)}
        for (method, horizon, scenario, target), pairs in sorted(groups.items())
    ]


def select_validation(rows: list) -> dict:
    candidates = [row for row in rows
                  if row["horizon"] == 7 and row["scenario"] == "all"
                  and row["target"] == "observed_uncensored" and row["wape"] is not None]
    if not candidates or {row["method"] for row in candidates} != set(METHODS):
        raise ValueError("validation does not have comparable 7-day uncensored WAPE for every method")
    if len({row["count"] for row in candidates}) != 1:
        raise ValueError("validation methods do not share the same windows")
    best = min(candidates, key=lambda row: (row["wape"], METHODS.index(row["method"])))
    return {"method": best["method"], "validation_wape": best["wape"], "windows": best["count"]}


def run(profile_path: Path, out: Path, seed: int, train_skus: int, eval_skus: int, days: int) -> dict:
    if out.exists():
        raise FileExistsError(f"output already exists: {out}")
    if train_skus < 1 or eval_skus < 1 or days < 84:
        raise ValueError("positive SKU counts and at least 84 days are required")
    profiles = json.loads(profile_path.read_text(encoding="utf-8"))
    product_counts = verify_disjoint(profiles)
    start = date(2025, 1, 1)
    original = generate_original(seed + 1, train_skus, days, start)
    source_train = generate_proxy(profiles, "train", seed + 2, train_skus, days, start)
    models, counts = fit_candidates(original, source_train, seed + 3)
    source_validation = generate_proxy(profiles, "validation", seed + 4, eval_skus, days, start)
    validation = score(source_validation, models)
    selection = select_validation(validation)
    source_test = generate_proxy(profiles, "test", seed + 5, eval_skus, days, start)
    original_test = generate_original(seed + 6, eval_skus, days, start)
    report = {
        "profile_sha256": file_hash(profile_path),
        "source_target": profiles["source_target"],
        "source_train_end": profiles["source_train_end"],
        "source_product_counts": product_counts,
        "sector": source_train["variants"][0]["category"],
        "seed": seed,
        "seed_offsets": {"original_train": 1, "source_train": 2, "model_and_sampling": 3,
                         "source_validation": 4, "source_test": 5, "original_test": 6},
        "train_skus_per_generator": train_skus,
        "evaluation_skus_per_generator": eval_skus,
        "days_per_series": days,
        "training_windows": counts,
        "lightgbm_version": lgb.__version__,
        "numpy_version": np.__version__,
        "model_selection": "Lowest 7-day uncensored observed-sales WAPE on simulated source-validation; ties follow METHODS.",
        "validation_selection": selection,
        "source_validation": validation,
        "source_test": score(source_test, models),
        "original_generator_test": score(original_test, models),
        "limitations": profiles["limitations"] + source_train["assumptions"] + [
            "All POS outcomes and inventory are simulated; no real POS or Vietnam accuracy is established.",
            "Source profiles share a source train period but use disjoint product IDs across splits.",
            "Source test uses the same generation mechanism as source training; original test uses the original generator.",
            "Source-shape and mixed models are trained on simulated POS, not directly on real transaction labels.",
            "Selection on one synthetic validation set may overfit it; no model is promoted to the service.",
            "Latent demand is synthetic evaluation-only and is never a feature or training label.",
        ],
    }
    out.mkdir(parents=True, exist_ok=False)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-skus", type=int, default=150)
    parser.add_argument("--eval-skus", type=int, default=90)
    parser.add_argument("--days", type=int, default=180)
    args = parser.parse_args()
    report = run(args.profiles, args.out, args.seed, args.train_skus, args.eval_skus, args.days)
    print(f"Compared candidates for {report['sector']}; validation selected "
          f"{report['validation_selection']['method']}; report: {args.out}")


if __name__ == "__main__":
    main()
