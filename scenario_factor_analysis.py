"""Compare isolated synthetic scenario drivers against a paired baseline."""

import argparse
from itertools import combinations
import json
import statistics
from datetime import date, timedelta
from pathlib import Path

from hm_data import file_hash
from proxy_synthetic_v2 import SCENARIOS, generate, validate_policy
from proxy_synthetic import SECTORS


METRICS = (
    "latent_demand_units",
    "units_sold",
    "lost_demand_units",
    "lost_stockout_units",
    "lost_closed_store_units",
    "stockout_variant_days",
    "closed_store_days",
    "ending_inventory_units",
)


def summarize(dataset: dict) -> dict:
    metrics = {name: 0 for name in METRICS}
    closed_dates = set()
    for variant in dataset["variants"]:
        days = variant["days"]
        metrics["latent_demand_units"] += sum(row["latent_demand"] for row in days)
        metrics["units_sold"] += sum(row["units_sold"] for row in days)
        metrics["lost_demand_units"] += sum(row["lost_demand"] for row in days)
        metrics["lost_stockout_units"] += sum(
            row["lost_demand_due_to_stockout"] for row in days
        )
        metrics["lost_closed_store_units"] += sum(
            row["lost_demand_due_to_closed_store"] for row in days
        )
        metrics["stockout_variant_days"] += sum(row["stockout"] for row in days)
        closed_dates.update(row["date"] for row in days if not row["store_open"])
        metrics["ending_inventory_units"] += days[-1]["stock_end_of_day"]
    metrics["closed_store_days"] = len(closed_dates)
    if (
        metrics["units_sold"] + metrics["lost_stockout_units"]
        + metrics["lost_closed_store_units"] != metrics["latent_demand_units"]
    ):
        raise ValueError("generated demand does not reconcile with sales and lost demand")
    return metrics


def metric_delta(metrics: dict, baseline: dict) -> dict:
    result = {}
    for name in METRICS:
        delta = metrics[name] - baseline[name]
        result[name] = {
            "absolute": delta,
            "percent": (100 * delta / baseline[name]) if baseline[name] else None,
        }
    return result


def analyze(profiles: dict, policy: dict, seeds: list, split: str,
            product_count: int, variants_per_product: int, days: int,
            start: date, interaction_level: str = "high") -> dict:
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("at least one seed is required")
    if any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds):
        raise ValueError("seeds must be integers")
    if len(seeds) != len(set(seeds)):
        raise ValueError("seeds must be unique")
    if interaction_level not in SCENARIOS:
        raise ValueError("interaction_level must be low, base or high")
    normalized_policy = validate_policy(policy)
    driver_ids = [event["event_id"] for event in normalized_policy["events"]]
    if normalized_policy["lifecycle"] is not None:
        driver_ids.append("lifecycle")
    if not driver_ids:
        raise ValueError("policy has no scenario drivers to analyze")

    baseline_overrides = {driver: "off" for driver in driver_ids}
    per_seed = []
    for seed in seeds:
        baseline_dataset = generate(
            profiles, split, policy, "base", seed, product_count,
            variants_per_product, days, start, baseline_overrides,
        )
        baseline = summarize(baseline_dataset)
        comparisons = []
        for driver in driver_ids:
            for level in SCENARIOS:
                overrides = {name: "off" for name in driver_ids}
                overrides[driver] = level
                dataset = generate(
                    profiles, split, policy, level, seed, product_count,
                    variants_per_product, days, start, overrides,
                )
                metrics = summarize(dataset)
                comparisons.append({
                    "driver": driver,
                    "level": level,
                    "metrics": metrics,
                    "delta_vs_baseline": metric_delta(metrics, baseline),
                })
        pairwise_interactions = []
        for first, second in combinations(driver_ids, 2):
            overrides = {name: "off" for name in driver_ids}
            overrides[first] = interaction_level
            overrides[second] = interaction_level
            combined_dataset = generate(
                profiles, split, policy, interaction_level, seed, product_count,
                variants_per_product, days, start, overrides,
            )
            combined = summarize(combined_dataset)
            singles = {
                driver: next(
                    comparison["metrics"]
                    for comparison in comparisons
                    if comparison["driver"] == driver
                    and comparison["level"] == interaction_level
                )
                for driver in (first, second)
            }
            additive_delta = {
                metric: singles[first][metric] - baseline[metric]
                + singles[second][metric] - baseline[metric]
                for metric in METRICS
            }
            combined_delta = metric_delta(combined, baseline)
            interaction_contrast = {
                metric: {
                    "absolute": combined_delta[metric]["absolute"] - additive_delta[metric],
                    "percent": (
                        100 * (combined_delta[metric]["absolute"] - additive_delta[metric])
                        / baseline[metric]
                        if baseline[metric] else None
                    ),
                }
                for metric in METRICS
            }
            pairwise_interactions.append({
                "drivers": [first, second],
                "level": interaction_level,
                "metrics": combined,
                "combined_delta_vs_baseline": combined_delta,
                "additive_single_driver_delta": additive_delta,
                "interaction_contrast_from_additive": interaction_contrast,
            })
        per_seed.append({
            "seed": seed,
            "baseline": baseline,
            "comparisons": comparisons,
            "pairwise_interactions": pairwise_interactions,
        })

    effects = []
    for driver in driver_ids:
        for level in SCENARIOS:
            runs = [
                next(
                    comparison
                    for comparison in seed_result["comparisons"]
                    if comparison["driver"] == driver and comparison["level"] == level
                )
                for seed_result in per_seed
            ]
            mean_delta_percent = {}
            for metric in METRICS:
                percentages = [
                    result["delta_vs_baseline"][metric]["percent"]
                    for result in runs
                    if result["delta_vs_baseline"][metric]["percent"] is not None
                ]
                mean_delta_percent[metric] = (
                    statistics.mean(percentages) if percentages else None
                )
            effects.append({
                "driver": driver,
                "level": level,
                "seed_count": len(runs),
                "mean_delta": {
                    metric: statistics.mean(
                        result["delta_vs_baseline"][metric]["absolute"] for result in runs
                    )
                    for metric in METRICS
                },
                "median_delta": {
                    metric: statistics.median(
                        result["delta_vs_baseline"][metric]["absolute"] for result in runs
                    )
                    for metric in METRICS
                },
                "mean_delta_percent": mean_delta_percent,
            })

    interaction_summaries = []
    for first, second in combinations(driver_ids, 2):
        runs = [
            next(
                interaction
                for interaction in seed_result["pairwise_interactions"]
                if interaction["drivers"] == [first, second]
            )
            for seed_result in per_seed
        ]
        interaction_summaries.append({
            "drivers": [first, second],
            "level": interaction_level,
            "seed_count": len(runs),
            "mean_combined_delta": {
                metric: statistics.mean(
                    run["combined_delta_vs_baseline"][metric]["absolute"] for run in runs
                )
                for metric in METRICS
            },
            "mean_interaction_contrast": {
                metric: statistics.mean(
                    run["interaction_contrast_from_additive"][metric]["absolute"]
                    for run in runs
                )
                for metric in METRICS
            },
            "median_interaction_contrast": {
                metric: statistics.median(
                    run["interaction_contrast_from_additive"][metric]["absolute"]
                    for run in runs
                )
                for metric in METRICS
            },
        })

    end = start + timedelta(days=days - 1)
    return {
        "report_version": 2,
        "experiment_design": "paired_one_factor_and_pairwise_interaction",
        "generator_version": "vietnam-localized-source-informed-v3",
        "source_target": profiles["source_target"],
        "category_mapping": SECTORS[profiles["source_target"]],
        "source_split": split,
        "scenario_policy_version": normalized_policy["policy_version"],
        "driver_ids": driver_ids,
        "interaction_level": interaction_level,
        "seeds": seeds,
        "product_count": product_count,
        "variants_per_product": variants_per_product,
        "date_range": {"start": start.isoformat(), "end": end.isoformat(), "days": days},
        "baseline_definition": "Every configured event and lifecycle driver is set to off.",
        "metrics": list(METRICS),
        "per_seed": per_seed,
        "driver_effects": effects,
        "pairwise_interactions": interaction_summaries,
        "limitations": [
            "Paired seeds control generator randomness; they are not independent retail data sources.",
            "All driver levels, POS-unit rates, variant shares and replenishment remain assumptions.",
            "Results measure simulator sensitivity, not causal effects, forecast accuracy or Vietnam store demand.",
            "Pairwise interaction contrasts include stochastic effects and inventory carry-over; they are simulator diagnostics, not causal estimates.",
            "Event-date windows may not overlap, so a pair contrast can reflect sequential inventory effects rather than simultaneous demand lift.",
            "REES46 is only an unverified cosmetics-domain proxy.",
        ],
    }


def run(profiles_path: Path, policy_path: Path, out: Path, seeds: list, split: str,
        product_count: int, variants_per_product: int, days: int, start: date,
        interaction_level: str = "high") -> dict:
    if out.exists():
        raise FileExistsError(f"output already exists: {out}")
    profiles_hash = file_hash(profiles_path)
    policy_hash = file_hash(policy_path)
    profiles = json.loads(profiles_path.read_text(encoding="utf-8"))
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    report = analyze(
        profiles, policy, seeds, split, product_count,
        variants_per_product, days, start, interaction_level,
    )
    if file_hash(profiles_path) != profiles_hash or file_hash(policy_path) != policy_hash:
        raise ValueError("source profiles or scenario policy changed during analysis")
    report["profiles_sha256"] = profiles_hash
    report["scenario_policy_sha256"] = policy_hash
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as target:
        json.dump(report, target, ensure_ascii=False, separators=(",", ":"))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), default="test")
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[42, 101, 2027, 31415, 65537]
    )
    parser.add_argument("--products", type=int, default=40)
    parser.add_argument("--variants-per-product", type=int, default=6)
    parser.add_argument("--days", type=int, default=120)
    parser.add_argument("--start", type=date.fromisoformat, default=date(2026, 11, 15))
    parser.add_argument("--interaction-level", choices=SCENARIOS, default="high")
    args = parser.parse_args()
    report = run(
        args.profiles, args.policy, args.out, args.seeds, args.split,
        args.products, args.variants_per_product, args.days, args.start,
        args.interaction_level,
    )
    print(json.dumps({
        "out": str(args.out),
        "source_target": report["source_target"],
        "seeds": len(report["seeds"]),
        "drivers": report["driver_ids"],
        "date_range": report["date_range"],
        "factor_comparisons": len(report["driver_effects"]),
        "pairwise_interactions": len(report["pairwise_interactions"]),
    }, indent=2))


if __name__ == "__main__":
    main()
