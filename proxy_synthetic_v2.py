"""Generate source-informed POS scenarios with explicit local assumptions."""

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

from hm_data import file_hash
from proxy_synthetic import SECTORS, sample_demand
from synthetic import poisson


SCENARIOS = ("low", "base", "high")
DRIVER_LEVELS = (*SCENARIOS, "off")
PHASES = ("pre", "during", "post")
MAX_EFFECT_MULTIPLIER = 10.0
MAX_COMBINED_EFFECT_MULTIPLIER = 10.0
CATEGORY_EFFECTS = {"clothing", "cosmetics"}
V1_POLICY_KEYS = {
    "policy_version", "policy_status", "event_id", "event_date", "pre_days",
    "event_days", "post_days", "store_closed_offsets", "category_effects",
}
V2_POLICY_KEYS = {"policy_version", "policy_status", "events", "lifecycle"}
EVENT_KEYS = {
    "event_id", "event_type", "event_date", "date_basis", "pre_days", "event_days",
    "post_days", "store_closed_offsets", "category_effects",
}
LIFECYCLE_KEYS = {"initial_age_days", "phases"}


def is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_category_effects(category_effects: dict, phase_names: tuple,
                              label: str) -> None:
    if not isinstance(category_effects, dict) or set(category_effects) - CATEGORY_EFFECTS:
        raise ValueError(f"{label} contains an unsupported category")
    for category, scenarios in category_effects.items():
        if not isinstance(scenarios, dict) or set(scenarios) != set(SCENARIOS):
            raise ValueError(f"{label}/{category}: effects must define low, base and high")
        for scenario, phases in scenarios.items():
            if not isinstance(phases, dict) or set(phases) != set(phase_names):
                raise ValueError(
                    f"{label}/{category}/{scenario}: effects must define "
                    + ", ".join(phase_names)
                )
            for phase, multiplier in phases.items():
                if not is_number(multiplier) or not 0 <= multiplier <= MAX_EFFECT_MULTIPLIER:
                    raise ValueError(
                        f"{label}/{category}/{scenario}/{phase}: multiplier must be between "
                        f"0 and {MAX_EFFECT_MULTIPLIER:g}"
                    )


def parse_event_date(value, label: str) -> date:
    try:
        parsed = date.fromisoformat(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be an ISO calendar date") from error
    if value != parsed.isoformat():
        raise ValueError(f"{label} must be an ISO calendar date")
    return parsed


def validate_event(event: dict, index: int) -> dict:
    label = f"events[{index}]"
    if not isinstance(event, dict) or set(event) != EVENT_KEYS:
        raise ValueError(f"{label} has missing or unexpected fields")
    if not isinstance(event["event_id"], str) or not event["event_id"].strip():
        raise ValueError(f"{label}.event_id must be a non-empty string")
    if event["event_type"] not in ("holiday", "promotion"):
        raise ValueError(f"{label}.event_type must be holiday or promotion")
    if not isinstance(event["date_basis"], str) or not event["date_basis"].strip():
        raise ValueError(f"{label}.date_basis must describe the event-date provenance")
    event_date = parse_event_date(event["event_date"], f"{label}.event_date")
    for key in ("pre_days", "event_days", "post_days"):
        value = event[key]
        minimum = 1 if key == "event_days" else 0
        if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= 365:
            raise ValueError(f"{label}.{key} must be an integer from {minimum} to 365")

    closed = event["store_closed_offsets"]
    if not isinstance(closed, list) or any(
        isinstance(offset, bool) or not isinstance(offset, int)
        or not 0 <= offset < event["event_days"] for offset in closed
    ) or len(closed) != len(set(closed)):
        raise ValueError(f"{label}.store_closed_offsets must be unique event-day offsets")
    validate_category_effects(
        event["category_effects"], PHASES, f"{label}.category_effects"
    )
    return {**event, "event_date": event_date}


def validate_lifecycle(lifecycle: dict) -> dict:
    if not isinstance(lifecycle, dict) or set(lifecycle) != LIFECYCLE_KEYS:
        raise ValueError("lifecycle has missing or unexpected fields")
    age_range = lifecycle["initial_age_days"]
    if not isinstance(age_range, dict) or set(age_range) != {"min", "max"}:
        raise ValueError("lifecycle.initial_age_days must define min and max")
    minimum, maximum = age_range["min"], age_range["max"]
    if (
        isinstance(minimum, bool) or not isinstance(minimum, int) or minimum < 0
        or isinstance(maximum, bool) or not isinstance(maximum, int)
        or maximum < minimum or maximum > 3650
    ):
        raise ValueError("lifecycle initial age must be an ordered range from 0 to 3650 days")
    phases = lifecycle["phases"]
    if not isinstance(phases, list) or not phases:
        raise ValueError("lifecycle.phases must be a non-empty list")
    seen = set()
    normalized_phases = []
    for index, phase in enumerate(phases):
        label = f"lifecycle.phases[{index}]"
        if not isinstance(phase, dict) or set(phase) != {
            "phase_id", "duration_days", "category_effects"
        }:
            raise ValueError(f"{label} has missing or unexpected fields")
        phase_id = phase["phase_id"]
        if not isinstance(phase_id, str) or not phase_id.strip() or phase_id in seen:
            raise ValueError(f"{label}.phase_id must be unique and non-empty")
        seen.add(phase_id)
        duration = phase["duration_days"]
        if index == len(phases) - 1:
            if duration is not None:
                raise ValueError("the final lifecycle phase must have duration_days null")
        elif isinstance(duration, bool) or not isinstance(duration, int) or duration < 1:
            raise ValueError(f"{label}.duration_days must be a positive integer")
        validate_category_effects(
            phase["category_effects"], (phase_id,), f"{label}.category_effects"
        )
        normalized_phases.append(phase)
    return {
        "initial_age_days": age_range,
        "phases": normalized_phases,
    }


def validate_policy(policy: dict) -> dict:
    if not isinstance(policy, dict):
        raise ValueError("scenario policy must be an object")
    version = policy.get("policy_version")
    if isinstance(version, bool) or not isinstance(version, int) or version not in (1, 2):
        raise ValueError("unsupported scenario policy version")
    if policy.get("policy_status") != "illustrative_assumptions_not_calibrated":
        raise ValueError("scenario effects must be marked as uncalibrated assumptions")

    if version == 1:
        if set(policy) != V1_POLICY_KEYS:
            raise ValueError("calendar policy v1 has missing or unexpected fields")
        legacy_event = {
            "event_id": policy["event_id"],
            "event_type": "holiday",
            "event_date": policy["event_date"],
            "date_basis": "Legacy policy; event-date provenance was not recorded.",
            "pre_days": policy["pre_days"],
            "event_days": policy["event_days"],
            "post_days": policy["post_days"],
            "store_closed_offsets": policy["store_closed_offsets"],
            "category_effects": policy["category_effects"],
        }
        return {
            "policy_version": 1,
            "events": [validate_event(legacy_event, 0)],
            "lifecycle": None,
        }

    if set(policy) != V2_POLICY_KEYS:
        raise ValueError("scenario policy v2 has missing or unexpected fields")
    events = policy["events"]
    if not isinstance(events, list):
        raise ValueError("events must be a list")
    normalized_events = [validate_event(event, index) for index, event in enumerate(events)]
    event_ids = [event["event_id"] for event in normalized_events]
    if len(event_ids) != len(set(event_ids)):
        raise ValueError("event_id values must be unique")
    lifecycle = validate_lifecycle(policy["lifecycle"])
    return {
        "policy_version": 2,
        "events": normalized_events,
        "lifecycle": lifecycle,
    }


def validate_profile(profile: dict) -> None:
    if not isinstance(profile, dict):
        raise ValueError("source profile must be an object")
    factors = profile.get("weekday_factors")
    if not isinstance(factors, list) or len(factors) != 7 or any(
        not is_number(value) or not 0 <= value <= 7 for value in factors
    ) or abs(sum(factors) - 7) > 1e-8:
        raise ValueError("invalid source weekday factors")
    active_rate = profile.get("active_day_rate")
    positive_cv = profile.get("positive_day_coefficient_of_variation")
    if not is_number(active_rate) or not 0 < active_rate <= 1:
        raise ValueError("invalid source active_day_rate")
    if not is_number(positive_cv) or not 0 <= positive_cv <= 100:
        raise ValueError("invalid positive-day coefficient of variation")
    for key in ("active_to_zero_probability", "zero_to_active_probability"):
        if key not in profile:
            raise ValueError(f"source profile is missing {key}")
        value = profile.get(key)
        if value is not None and (not is_number(value) or not 0 <= value <= 1):
            raise ValueError(f"invalid source {key}")
    trend_ratio = profile.get("second_half_to_first_half_ratio")
    if "second_half_to_first_half_ratio" not in profile or (
        trend_ratio is not None and (not is_number(trend_ratio) or trend_ratio < 0)
    ):
        raise ValueError("invalid source second_half_to_first_half_ratio")


def event_phase(day: date, event: dict) -> str:
    offset = (day - event["event_date"]).days
    if -event["pre_days"] <= offset < 0:
        return "pre"
    if 0 <= offset < event["event_days"]:
        return "during"
    if event["event_days"] <= offset < event["event_days"] + event["post_days"]:
        return "post"
    return "outside"


def normalize_driver_scenarios(policy: dict, overrides: dict,
                               default_scenario: str) -> dict:
    if not isinstance(overrides, dict):
        raise ValueError("driver_scenarios must be a mapping")
    if any(not isinstance(driver, str) or not driver for driver in overrides):
        raise ValueError("scenario driver names must be non-empty strings")
    valid_drivers = {event["event_id"] for event in policy["events"]}
    if policy["lifecycle"] is not None:
        valid_drivers.add("lifecycle")
    unknown = set(overrides) - valid_drivers
    if unknown:
        raise ValueError(f"unknown scenario driver: {sorted(unknown)[0]}")
    for driver, level in overrides.items():
        if not isinstance(level, str) or level not in DRIVER_LEVELS:
            raise ValueError(
                f"driver scenario for {driver} must be low, base, high or off"
            )
    return {
        driver: overrides.get(driver, default_scenario)
        for driver in sorted(valid_drivers)
    }


def lifecycle_context(age_days: int, category: str, scenario: str,
                      lifecycle: dict) -> tuple:
    if lifecycle is None:
        return None, 1.0
    remaining_age = age_days
    phase = lifecycle["phases"][-1]
    for candidate in lifecycle["phases"]:
        duration = candidate["duration_days"]
        if duration is None or remaining_age < duration:
            phase = candidate
            break
        remaining_age -= duration
    multiplier = (
        phase["category_effects"].get(category, {})
        .get(scenario, {}).get(phase["phase_id"], 1.0)
    )
    return phase["phase_id"], multiplier


def daily_scenario_context(day: date, category: str, scenario: str, policy: dict,
                           lifecycle_age_days: int, driver_scenarios: dict) -> dict:
    active_events = []
    event_multiplier = 1.0
    store_open = True
    for event in policy["events"]:
        phase = event_phase(day, event)
        if phase == "outside":
            continue
        event_scenario = driver_scenarios[event["event_id"]]
        if event_scenario != "off":
            event_effects = event["category_effects"].get(category, {}).get(
                event_scenario, {}
            )
            event_multiplier *= event_effects.get(phase, 1.0)
        offset = (day - event["event_date"]).days
        if (
            event_scenario != "off"
            and phase == "during"
            and offset in event["store_closed_offsets"]
        ):
            store_open = False
        active_events.append({
            "event_id": event["event_id"],
            "event_type": event["event_type"],
            "date_basis": event["date_basis"],
            "phase": phase,
            "scenario": event_scenario,
        })

    if len(active_events) > 1:
        legacy_event_id, legacy_event_phase = None, "overlap"
    elif active_events:
        legacy_event_id = active_events[0]["event_id"]
        legacy_event_phase = active_events[0]["phase"]
    else:
        legacy_event_id, legacy_event_phase = None, "outside"

    lifecycle_scenario = driver_scenarios.get("lifecycle", "off")
    lifecycle_phase, lifecycle_multiplier = lifecycle_context(
        lifecycle_age_days,
        category,
        scenario if lifecycle_scenario == "off" else lifecycle_scenario,
        policy["lifecycle"],
    )
    if lifecycle_scenario == "off":
        lifecycle_multiplier = 1.0
    demand_multiplier = event_multiplier * lifecycle_multiplier
    if demand_multiplier > MAX_COMBINED_EFFECT_MULTIPLIER:
        raise ValueError(
            f"combined demand multiplier {demand_multiplier:g} exceeds "
            f"{MAX_COMBINED_EFFECT_MULTIPLIER:g} on {day.isoformat()}"
        )
    return {
        "event_id": legacy_event_id,
        "event_phase": legacy_event_phase,
        "event_ids": [event["event_id"] for event in active_events],
        "event_phases": {event["event_id"]: event["phase"] for event in active_events},
        "event_types": {event["event_id"]: event["event_type"] for event in active_events},
        "event_scenarios": {
            event["event_id"]: event["scenario"] for event in active_events
        },
        "event_date_basis": {
            event["event_id"]: event["date_basis"] for event in active_events
        },
        "event_multiplier": event_multiplier,
        "lifecycle_phase": lifecycle_phase,
        "lifecycle_age_days": lifecycle_age_days if lifecycle_phase is not None else None,
        "lifecycle_scenario": lifecycle_scenario,
        "lifecycle_multiplier": lifecycle_multiplier,
        "demand_multiplier": demand_multiplier,
        "store_open": store_open,
    }


def stable_seed(seed: int, *parts: str) -> int:
    value = ":".join([str(seed), *parts]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "big")


def generate(profiles: dict, split: str, policy: dict, scenario: str, seed: int,
             product_count: int, variants_per_product: int, days: int, start: date,
             driver_scenarios: dict = None) -> dict:
    if not isinstance(profiles, dict):
        raise ValueError("source profiles must be an object")
    if (
        isinstance(profiles.get("version"), bool)
        or not isinstance(profiles.get("version"), int)
        or profiles.get("version") != 3
    ):
        raise ValueError("source profile schema v3 is required")
    target = profiles.get("source_target")
    if target not in SECTORS:
        raise ValueError("unsupported source target")
    if split not in ("train", "validation", "test"):
        raise ValueError("unknown source split")
    if scenario not in SCENARIOS:
        raise ValueError("unknown calendar effect scenario")
    counts = (product_count, variants_per_product, days)
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 1
           for value in counts):
        raise ValueError("product_count, variants_per_product and days must be positive")
    normalized_policy = validate_policy(policy)
    effective_driver_scenarios = normalize_driver_scenarios(
        normalized_policy, {} if driver_scenarios is None else driver_scenarios, scenario
    )
    category = SECTORS[target]
    profile_rows = profiles.get("profiles", {}).get(split)
    if not profile_rows:
        raise ValueError(f"no source profiles in split {split}")

    by_product = defaultdict(list)
    for profile in profile_rows:
        validate_profile(profile)
        product_hash = profile.get("product_hash")
        if not isinstance(product_hash, str) or not product_hash:
            raise ValueError("source profile is missing product_hash")
        by_product[product_hash].append(profile)

    rng = random.Random(seed)
    source_products = sorted(by_product)
    end = start + timedelta(days=days - 1)
    if normalized_policy["policy_version"] == 1:
        event = normalized_policy["events"][0]
        if event["event_date"] - timedelta(days=event["pre_days"]) > end or (
            event["event_date"]
            + timedelta(days=event["event_days"] + event["post_days"] - 1) < start
        ):
            raise ValueError("calendar event window does not overlap the generated date range")

    products, variants = [], []
    for product_index in range(product_count):
        product_id = f"product-{product_index:04d}"
        source_id = rng.choice(source_products)
        profile = rng.choice(by_product[source_id])
        base_rate = rng.uniform(0.5, 4.0)
        lifecycle = normalized_policy["lifecycle"]
        if lifecycle is None:
            lifecycle_initial_age = 0
        else:
            age_rng = random.Random(stable_seed(seed, product_id, "lifecycle-age"))
            age_min = lifecycle["initial_age_days"]["min"]
            age_max = lifecycle["initial_age_days"]["max"]
            lifecycle_initial_age = age_rng.randint(age_min, age_max)
        profile_active_rate = profile["active_day_rate"]
        active_to_zero = profile["active_to_zero_probability"]
        zero_to_active = profile["zero_to_active_probability"]
        active_to_zero = 0.0 if active_to_zero is None else active_to_zero
        zero_to_active = 0.0 if zero_to_active is None else zero_to_active
        positive_cv = profile["positive_day_coefficient_of_variation"]
        lognormal_sigma = math.sqrt(math.log(positive_cv * positive_cv + 1))
        active = rng.random() < profile_active_rate
        variant_weights = [rng.gammavariate(1.0, 1.0) for _ in range(variants_per_product)]
        weight_total = sum(variant_weights)
        if weight_total <= 0:
            raise ValueError("could not create positive variant shares")
        shares = [weight / weight_total for weight in variant_weights]
        stock = [rng.randint(8, 40) for _ in range(variants_per_product)]
        opening_stock = list(stock)
        replenishment_intervals = [rng.randint(10, 18) for _ in range(variants_per_product)]
        variant_days = [[] for _ in range(variants_per_product)]

        products.append({
            "product_id": product_id,
            "category": category,
            "source_profile_metrics": {
                "active_day_rate": profile_active_rate,
                "positive_day_coefficient_of_variation": positive_cv,
                "active_to_zero_probability": active_to_zero,
                "zero_to_active_probability": zero_to_active,
                "weekday_factors": profile["weekday_factors"],
                "second_half_to_first_half_ratio": profile["second_half_to_first_half_ratio"],
            },
            "base_rate_units_per_day_assumption": base_rate,
            "lifecycle_initial_age_days": (
                lifecycle_initial_age if lifecycle is not None else None
            ),
        })

        for day_index in range(days):
            day = start + timedelta(days=day_index)
            event = daily_scenario_context(
                day, category, scenario, normalized_policy,
                lifecycle_initial_age + day_index, effective_driver_scenarios,
            )
            day_rng = random.Random(stable_seed(seed, product_id, day.isoformat(), "demand"))
            if day_index:
                active = (
                    day_rng.random() >= active_to_zero if active
                    else day_rng.random() < zero_to_active
                )
            noise = day_rng.lognormvariate(-0.5 * lognormal_sigma ** 2, lognormal_sigma)
            rate = (
                base_rate * profile["weekday_factors"][day.weekday()]
                * event["demand_multiplier"] * noise
                if active else 0
            )
            product_latent = sample_demand(day_rng, rate) if rate else 0
            allocated = Counter(day_rng.choices(
                range(variants_per_product), weights=shares, k=product_latent
            )) if product_latent else Counter()

            for variant_index in range(variants_per_product):
                variant_id = f"{product_id}-variant-{variant_index:02d}"
                variant_rng = random.Random(
                    stable_seed(seed, variant_id, day.isoformat(), "inventory")
                )
                received = 0
                interval = replenishment_intervals[variant_index]
                if event["store_open"] and day_index and day_index % interval == 0:
                    received = poisson(
                        variant_rng,
                        base_rate * shares[variant_index] * interval * 0.8,
                    )
                stock[variant_index] += received
                latent = allocated[variant_index]
                available = stock[variant_index]
                sold = min(available, latent) if event["store_open"] else 0
                lost = latent - sold
                lost_closed = latent if not event["store_open"] else 0
                lost_stockout = lost if event["store_open"] else 0
                stock[variant_index] -= sold
                variant_days[variant_index].append({
                    "date": day.isoformat(),
                    "units_sold": sold,
                    "received_qty": received,
                    "units_returned": 0,
                    "scrapped_qty": 0,
                    "stock_end_of_day": stock[variant_index],
                    "stockout": event["store_open"] and lost > 0,
                    "latent_demand": latent,
                    "lost_demand": lost,
                    "lost_demand_due_to_closed_store": lost_closed,
                    "lost_demand_due_to_stockout": lost_stockout,
                    "product_latent_demand": product_latent,
                    **event,
                })

        for variant_index in range(variants_per_product):
            variants.append({
                "variant_id": f"{product_id}-variant-{variant_index:02d}",
                "product_id": product_id,
                "category": category,
                "variant_share_assumption": shares[variant_index],
                "opening_stock": opening_stock[variant_index],
                "days": variant_days[variant_index],
            })

    return {
        "generator_version": "vietnam-localized-source-informed-v3",
        "output_schema_version": 3,
        "seed": seed,
        "source_split": split,
        "source_target": target,
        "category_mapping": category,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "calendar_scenario": scenario,
        "driver_scenarios": effective_driver_scenarios,
        "scenario_policy": policy,
        "scenario_policy_version": normalized_policy["policy_version"],
        "source_profile_version": profiles["version"],
        "source_daily_sha256": profiles.get("source_daily_sha256"),
        "products": products,
        "variants": variants,
        "assumptions": [
            "Source profiles shape weekday, on/off transitions and positive-day variation; they are observed event-count patterns, not latent demand.",
            "POS units, product-level rates, variant shares and replenishment are explicit simulation assumptions.",
            "Event and lifecycle multipliers are illustrative assumptions, not measured effects.",
            "Overlapping event and lifecycle multipliers are multiplied; this composition is itself an uncalibrated assumption.",
            "Promotion effects do not estimate discount elasticity or causal lift.",
            "REES46 products are not verified cosmetics; the cosmetics mapping is only a source-domain proxy.",
            "Latent demand and event context are simulation labels/features and are not currently consumed by the production forecast service.",
        ],
    }


def run(profiles_path: Path, policy_path: Path, out: Path, split: str, scenario: str,
        seed: int, product_count: int, variants_per_product: int, days: int,
        start: date, driver_scenarios: dict = None) -> dict:
    if out.exists():
        raise FileExistsError(f"output already exists: {out}")
    profiles_hash = file_hash(profiles_path)
    policy_hash = file_hash(policy_path)
    profiles = json.loads(profiles_path.read_text(encoding="utf-8"))
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    report = generate(
        profiles, split, policy, scenario, seed, product_count,
        variants_per_product, days, start, driver_scenarios,
    )
    if file_hash(profiles_path) != profiles_hash or file_hash(policy_path) != policy_hash:
        raise ValueError("source profiles or calendar policy changed during generation")
    report["profiles_sha256"] = profiles_hash
    report["calendar_policy_sha256"] = policy_hash
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as target:
        json.dump(report, target, ensure_ascii=False, separators=(",", ":"))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--calendar-policy", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), required=True)
    parser.add_argument("--scenario", choices=SCENARIOS, required=True)
    parser.add_argument(
        "--driver-scenario",
        action="append",
        default=[],
        metavar="DRIVER=LEVEL",
        help="Override one event or lifecycle driver with low, base, high or off",
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--products", type=int, default=40)
    parser.add_argument("--variants-per-product", type=int, default=6)
    parser.add_argument("--days", type=int, default=120)
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    args = parser.parse_args()
    driver_scenarios = {}
    for selection in args.driver_scenario:
        driver, separator, level = selection.partition("=")
        if not separator or not driver or driver in driver_scenarios:
            parser.error("--driver-scenario must be unique DRIVER=LEVEL entries")
        if level not in DRIVER_LEVELS:
            parser.error("--driver-scenario LEVEL must be low, base, high or off")
        driver_scenarios[driver] = level
    report = run(
        args.profiles, args.calendar_policy, args.out, args.split, args.scenario,
        args.seed, args.products, args.variants_per_product, args.days, args.start,
        driver_scenarios,
    )
    print(json.dumps({
        "out": str(args.out),
        "products": len(report["products"]),
        "variants": len(report["variants"]),
        "source_target": report["source_target"],
        "calendar_scenario": report["calendar_scenario"],
        "date_range": [report["start"], report["end"]],
    }, indent=2))


if __name__ == "__main__":
    main()
