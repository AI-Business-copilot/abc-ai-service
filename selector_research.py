"""Evaluate the deployed per-SKU selector against fixed methods on simulated POS data."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from research import HORIZONS, METHODS, compare_methods, metrics, rolling_backtest, select_method
from service import load_model, load_next_day_model

WINDOW = 60


def conservative_method(scores: dict, selected: str) -> str:
    baseline = scores["mean_28"]
    score = scores[selected]["wape"]
    if baseline["count"] < 3 or baseline["wape"] is None or score is None:
        return "mean_28"
    return selected if score < baseline["wape"] * 0.8 else "mean_28"


def evaluate(dataset: dict, models: list, next_day_models: list, impute: bool, first_origin: int) -> dict:
    if first_origin < WINDOW:
        raise ValueError("first origin must allow 60 days of history")
    results = {}
    eligibility = Counter()
    choices = {"selected": Counter(), "conservative": Counter()}
    for variant in dataset["variants"]:
        rows = variant["days"]
        for origin in range(first_origin, len(rows) - 29 + 1, 28):
            history = [
                {"date": row["date"], "units_sold": row["units_sold"], "stockout": row["stockout"]}
                for row in rows[origin - WINDOW:origin]
            ]
            recent = history[-28:]
            if any(row["stockout"] is None for row in recent) or sum(row["stockout"] is False for row in recent) < 7:
                eligibility["censored_history"] += 1
                continue
            last_unknown = next((i for i in range(len(history) - 1, -1, -1) if history[i]["stockout"] is None), -1)
            known = history[last_unknown + 1:]
            scores = rolling_backtest(known, models, impute)
            selected = select_method(scores)
            conservative = conservative_method(scores, selected)
            choices["selected"][selected] += 1
            choices["conservative"][conservative] += 1
            eligibility["eligible"] += 1
            forecasts = {
                "operational": compare_methods(models, known, impute),
                "next_day": compare_methods(next_day_models, known, impute),
            }
            for kind, predictions in forecasts.items():
                offset = 0 if kind == "operational" else 1
                for index, horizon in enumerate(HORIZONS):
                    target = rows[origin + offset:origin + offset + horizon]
                    clean = all(row["stockout"] is False for row in target)
                    outcomes = {"latent": sum(row["latent_demand"] for row in target)}
                    if clean:
                        outcomes["observed_uncensored"] = sum(row["units_sold"] for row in target)
                    for group in ("all", variant["scenario"]):
                        for outcome, actual in outcomes.items():
                            key = (kind, horizon, group, outcome)
                            entry = results.setdefault(key, {
                                "pairs": {method: [] for method in (*METHODS, "selected", "conservative")},
                                "series": set(), "origins": set(),
                                "choices": {"selected": Counter(), "conservative": Counter()},
                            })
                            entry["series"].add(variant["variant_id"])
                            entry["origins"].add(rows[origin]["date"])
                            entry["choices"]["selected"][selected] += 1
                            entry["choices"]["conservative"][conservative] += 1
                            for method in METHODS:
                                entry["pairs"][method].append((actual, predictions[method][index]))
                            entry["pairs"]["selected"].append((actual, predictions[selected][index]))
                            entry["pairs"]["conservative"].append((actual, predictions[conservative][index]))
    scores = []
    for (kind, horizon, group, outcome), entry in sorted(results.items()):
        baseline = entry["pairs"]["mean_28"]
        comparison = {}
        for policy in ("selected", "conservative"):
            counts = Counter()
            for (actual, mean_prediction), (_, chosen_prediction) in zip(baseline, entry["pairs"][policy]):
                difference = abs(chosen_prediction - actual) - abs(mean_prediction - actual)
                counts["better" if difference < 0 else "worse" if difference > 0 else "equal"] += 1
            comparison[policy] = {key: counts[key] for key in ("better", "worse", "equal")}
        scores.append({
            "forecast": kind, "horizon": horizon, "group": group, "outcome": outcome,
            "series": len(entry["series"]), "origin_dates": len(entry["origins"]),
            "selected_methods": {policy: dict(counts) for policy, counts in entry["choices"].items()},
            "policy_vs_mean_windows": comparison,
            "methods": {method: metrics(pairs) for method, pairs in entry["pairs"].items()},
        })
    return {
        "eligibility": dict(eligibility),
        "selected_methods": {policy: dict(counts) for policy, counts in choices.items()}, "scores": scores,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--first-origin", type=int, default=90)
    args = parser.parse_args()
    dataset_bytes = args.dataset.read_bytes()
    dataset = json.loads(dataset_bytes)
    metadata, models = load_model(args.model_dir)
    next_day_models = load_next_day_model(args.model_dir, metadata)
    if next_day_models is None:
        raise ValueError("model artifact does not contain next-day evaluation models")
    result = evaluate(dataset, models, next_day_models, metadata["impute_censored_history"], args.first_origin)
    report = {
        "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
        "dataset_seed": dataset["seed"],
        "generator_version": dataset["generator_version"],
        "model_version": metadata["model_version"],
        "model_checksums": metadata["checksums"],
        "first_origin": args.first_origin,
        "history_days": WINDOW,
        "assumptions": [
            "Simulation-only latent demand is used solely as an evaluation label.",
            "Selection uses only the prior 60 days and the service's 7-day rolling backtest.",
            "The experimental conservative policy requires at least three backtest windows and more than 20% WAPE improvement over mean; service remains unchanged.",
            "All methods are compared on the same eligible windows; future stockouts exclude observed labels.",
            "Scenario labels and latent demand are simulation-only, not evidence for actual retail performance.",
            "Windows and series may be dependent; no statistical significance or Vietnam calibration is assumed.",
        ],
        **result,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    print(f"Evaluated {result['eligibility'].get('eligible', 0)} windows; report: {args.out}")


if __name__ == "__main__":
    main()
