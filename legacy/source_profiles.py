"""Extract dimensionless observed weekday profiles for simulated POS research."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from hm_data import file_hash, iso_day
from observed_research import SCHEMAS, load_series


def source_split(target: str, product: str) -> tuple[str, str]:
    key = hashlib.sha256(f"{target}:{product}".encode("utf-8")).hexdigest()
    bucket = int(key[:16], 16) % 10
    return key, "train" if bucket < 6 else "validation" if bucket < 8 else "test"


def verify_disjoint(profiles: dict) -> dict:
    products = {
        split: {sample["product_hash"] for sample in profiles["profiles"][split]}
        for split in ("train", "validation", "test")
    }
    if any(not items for items in products.values()):
        raise ValueError("each profile split must contain products")
    if (products["train"] & products["validation"] or products["train"] & products["test"]
            or products["validation"] & products["test"]):
        raise ValueError("source products overlap across profile splits")
    return {split: len(items) for split, items in products.items()}


def describe_window(window: list[tuple]) -> dict | None:
    values = [value for _, value in window]
    total = sum(values)
    if total == 0:
        return None

    mean = total / len(values)
    active = [value > 0 for value in values]
    positive_values = [value for value in values if value > 0]
    positive_mean = sum(positive_values) / len(positive_values)
    first_half = sum(values[:14])
    return {
        "weekday_factors": [
            sum(value for day, value in window if day.weekday() == weekday) * 7 / total
            for weekday in range(7)
        ],
        "active_day_rate": sum(value > 0 for value in values) / len(values),
        "coefficient_of_variation": math.sqrt(
            sum((value - mean) ** 2 for value in values) / len(values)
        ) / mean,
        "positive_day_coefficient_of_variation": math.sqrt(
            sum((value - positive_mean) ** 2 for value in positive_values) / len(positive_values)
        ) / positive_mean,
        "active_to_zero_probability": transition_probability(active, True, False),
        "zero_to_active_probability": transition_probability(active, False, True),
        "max_zero_run_days": max_zero_run(values),
        "second_half_to_first_half_ratio": (
            sum(values[14:]) / first_half if first_half > 0 else None
        ),
    }


def transition_probability(states: list[bool], source: bool, target: bool) -> float | None:
    opportunities = sum(left == source for left in states[:-1])
    if not opportunities:
        return None
    transitions = sum(
        left == source and right == target
        for left, right in zip(states, states[1:])
    )
    return transitions / opportunities


def max_zero_run(values: list[int]) -> int:
    longest = current = 0
    for value in values:
        current = current + 1 if value == 0 else 0
        longest = max(longest, current)
    return longest


def extract(dataset: Path) -> dict:
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    target = manifest["target"]
    if target not in SCHEMAS:
        raise ValueError(f"unsupported source target: {target!r}")
    daily = dataset / "daily.csv"
    if file_hash(daily) != manifest["normalized_sha256"]:
        raise ValueError("daily.csv does not match manifest checksum")
    cutoff = iso_day(manifest["train_end"])
    series = load_series(daily, target)
    profiles = {"train": [], "validation": [], "test": []}
    for (channel, product), rows in sorted(series.items()):
        key, split = source_split(target, product)
        history = [(day, value) for day, value in rows if day <= cutoff]
        for start in range(0, len(history) - 27, 28):
            window = history[start:start + 28]
            if any(value is None for _, value in window):
                continue
            shape = describe_window(window)
            if shape is None:
                continue
            profiles[split].append({
                "product_hash": key,
                "channel": channel,
                "window_end": window[-1][0].isoformat(),
                **shape,
            })
    for split, samples in profiles.items():
        if not samples:
            raise ValueError(f"no usable profiles for source split {split}")
    return {
        "version": 3,
        "source_dataset": manifest["dataset"],
        "source_target": target,
        "source_daily_sha256": manifest["normalized_sha256"],
        "source_train_end": manifest["train_end"],
        "split_policy": "SHA-256 of target and product ID, modulo 10: 0-5 train, 6-7 validation, 8-9 test; shared across channels",
        "profile_policy": (
            "non-overlapping 28-day complete windows with positive observed count; "
            "retain dimensionless weekday, activity, dispersion, gap and half-window shape metrics"
        ),
        "profile_metrics": {
            "active_day_rate": "share of days with a positive recorded count",
            "coefficient_of_variation": "population standard deviation divided by mean recorded count",
            "positive_day_coefficient_of_variation": (
                "population standard deviation divided by mean, on positive-count days only"
            ),
            "active_to_zero_probability": (
                "observed transition frequency from positive-count to zero-count day"
            ),
            "zero_to_active_probability": (
                "observed transition frequency from zero-count to positive-count day"
            ),
            "max_zero_run_days": "longest consecutive run of zero recorded counts in the window",
            "second_half_to_first_half_ratio": (
                "second 14-day recorded-count sum divided by first-half sum; null when first half is zero"
            ),
            "weekday_factors": "weekday recorded-count sums normalized to mean 1",
        },
        "limitations": [
            "Observed counts may be censored or incomplete and are not true demand.",
            "Excluding zero-total windows and nonrandom source sampling bias these profiles.",
            "Profiles describe recorded patterns, not verified Vietnam or store-specific behavior.",
            "Purchase events are not units or orders; scaling into POS units is an explicit simulation assumption.",
            "Zero-day and dispersion metrics inherit each dataset's recorded-zero and completeness assumptions.",
        ],
        "profiles": profiles,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"output already exists: {args.out}")
    result = extract(args.dataset)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as target:
        json.dump(result, target, indent=2)
    print(f"Extracted profiles { {key: len(value) for key, value in result['profiles'].items()} }: {args.out}")


if __name__ == "__main__":
    main()
