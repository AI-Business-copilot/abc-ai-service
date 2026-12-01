"""Generate inventory-consistent POS scenarios using source-derived weekday shapes."""

import argparse
import json
import math
import random
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

from hm_data import file_hash
from synthetic import poisson


SCENARIOS = ("steady", "intermittent", "volatile", "shift")
STRESS_SCENARIOS = ("retired", "paused_then_resumes", "renewal", "late_start", "never_active")
SECTORS = {"recorded_transaction_lines": "clothing", "recorded_purchase_events": "cosmetics"}


def sample_demand(rng: random.Random, rate: float) -> int:
    parts = max(1, math.ceil(rate / 20))
    return sum(poisson(rng, rate / parts) for _ in range(parts))


def generate(profiles: dict, split: str, seed: int, sku_count: int, days: int, start: date) -> dict:
    if sku_count < 1 or days < 1:
        raise ValueError("sku_count and days must be positive")
    if split not in ("train", "validation", "test"):
        raise ValueError("unknown source split")
    target = profiles["source_target"]
    if target not in SECTORS:
        raise ValueError("unsupported source target")
    by_product = defaultdict(list)
    for profile in profiles["profiles"][split]:
        factors = profile["weekday_factors"]
        if len(factors) != 7 or any(not isinstance(value, (int, float)) or
                                    not 0 <= value <= 7 for value in factors):
            raise ValueError("invalid weekday factors")
        if abs(sum(factors) - 7) > 1e-8:
            raise ValueError("weekday factors must have mean 1")
        by_product[profile["product_hash"]].append(factors)
    if not by_product:
        raise ValueError(f"no source products in split {split}")
    rng = random.Random(seed)
    products = sorted(by_product)
    variants = []
    for index in range(sku_count):
        source_id = rng.choice(products)
        source_factors = rng.choice(by_product[source_id])
        # Smoothing is a simulation assumption, not a measured channel correction.
        factors = [0.25 + 0.75 * value for value in source_factors]
        scenario = SCENARIOS[index % len(SCENARIOS)]
        base = rng.uniform(0.5, 4.0)
        interval = rng.randint(10, 18)
        stock = rng.randint(8, 40)
        opening = stock
        active_probability = rng.uniform(0.2, 0.5)
        shift_day = rng.randint(max(1, days // 4), max(1, 3 * days // 4))
        shift_factor = rng.uniform(0.4, 1.8)
        rows = []
        for day_index in range(days):
            day = start + timedelta(days=day_index)
            received = poisson(rng, base * interval * 0.8) if day_index and day_index % interval == 0 else 0
            stock += received
            rate = base * factors[day.weekday()]
            if scenario == "intermittent" and rng.random() >= active_probability:
                rate = 0
            elif scenario == "volatile":
                rate *= rng.lognormvariate(-0.5 * 0.6 ** 2, 0.6)
            elif scenario == "shift" and day_index >= shift_day:
                rate *= shift_factor
            latent = sample_demand(rng, rate) if rate else 0
            sold = min(stock, latent)
            stock -= sold
            rows.append({
                "date": day.isoformat(),
                "units_sold": sold,
                "received_qty": received,
                "units_returned": 0,
                "scrapped_qty": 0,
                "stock_end_of_day": stock,
                "stockout": stock == 0,
                "latent_demand": latent,
                "lost_demand": latent - sold,
            })
        variants.append({
            "variant_id": f"proxy-{index:05d}",
            "category": SECTORS[target],
            "scenario": scenario,
            "source_product_hash": source_id,
            "opening_stock": opening,
            "days": rows,
        })
    return {
        "generator_version": "source-shape-v1",
        "seed": seed,
        "source_split": split,
        "source_target": target,
        "start": start.isoformat(),
        "assumptions": [
            "Source weekday profiles are dimensionless proxies for demand shape, not verified demand.",
            "POS unit rates, intermittency, volatility, shifts and replenishment are simulated assumptions.",
            "No Vietnam holiday effect, returns or scrapping is calibrated or simulated.",
        ],
        "variants": variants,
    }


def generate_sparse_stress(target: str, seed: int, sku_count: int, days: int, start: date,
                           partition: str = "stress") -> dict:
    if target not in SECTORS:
        raise ValueError("unsupported source target")
    if sku_count < len(STRESS_SCENARIOS) or days < 168:
        raise ValueError("sparse stress needs at least five SKUs and 168 days")
    if partition not in ("stress", "validation", "training"):
        raise ValueError("unknown sparse simulation partition")
    rng = random.Random(seed)
    variants = []
    prefix = {"stress": "stress", "validation": "sparse-validation", "training": "sparse-training"}[partition]
    for index in range(sku_count):
        scenario = STRESS_SCENARIOS[index % len(STRESS_SCENARIOS)]
        base = rng.uniform(0.7, 3.0)
        stop = rng.randint(40, 65)
        resume = stop + rng.randint(40, 70)
        late_start = rng.randint(70, 125)
        next_event = rng.randint(0, 40)
        stock = 20
        rows = []
        for day_index in range(days):
            received = 20 - stock
            stock += received
            if scenario == "renewal":
                latent = rng.randint(1, 4) if day_index == next_event else 0
                if day_index == next_event:
                    next_event += rng.randint(25, 65)
            else:
                active = (scenario == "retired" and day_index < stop
                          or scenario == "paused_then_resumes" and (day_index < stop or day_index >= resume)
                          or scenario == "late_start" and day_index >= late_start)
                latent = sample_demand(rng, base) if active else 0
            sold = min(stock, latent)
            stock -= sold
            rows.append({
                "date": (start + timedelta(days=day_index)).isoformat(),
                "units_sold": sold, "received_qty": received, "units_returned": 0,
                "scrapped_qty": 0, "stock_end_of_day": stock, "stockout": stock == 0,
                "latent_demand": latent, "lost_demand": latent - sold,
            })
        variants.append({
            "variant_id": f"{prefix}-{index:05d}",
            "category": SECTORS[target],
            "scenario": scenario, "opening_stock": 20, "days": rows,
        })
    return {
        "generator_version": "sparse-stress-v1",
        "seed": seed,
        "partition": partition,
        "source_target": target,
        "start": start.isoformat(),
        "assumptions": [
            "Scenario proportions, rates and pause durations are constructed stress tests, not calibrated retail data.",
            "Retired, paused, renewal, late-start and never-active scenario names are simulation-only oracle labels.",
            "Scenario labels cover the full simulated lifetime, including before a retirement or pause.",
            "Daily replenishment up to 20 units is an artificial availability assumption, not a real shop policy.",
            "Stress data are independent of source profiles and are not Vietnam observations.",
            "The two sectors use identical scenario distributions; equal seeds produce identical stress paths.",
        ],
        "variants": variants,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--skus", type=int, default=150)
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument("--start", type=date.fromisoformat, default=date(2025, 1, 1))
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"output already exists: {args.out}")
    profiles = json.loads(args.profiles.read_text(encoding="utf-8"))
    dataset = generate(profiles, args.split, args.seed, args.skus, args.days, args.start)
    dataset["profiles_sha256"] = file_hash(args.profiles)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as target:
        json.dump(dataset, target, separators=(",", ":"))
    print(f"Generated {args.skus} simulated POS series from {args.split} source profiles: {args.out}")


if __name__ == "__main__":
    main()
