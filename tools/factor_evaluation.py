"""Does applying the shop's own weekday, promotion and event factors make forecasts closer on worlds the model never saw?

Three steps, so each side runs its own production code:

  python tools/factor_evaluation.py dump  --out DIR      # model forecasts of every week of the stress worlds (this file)
  npx ts-node scripts/factor-evaluation.ts DIR            # the backend measures the factors week by week (abc-backend)
  python tools/factor_evaluation.py score --out DIR      # the service applies them; errors with and without (this file)

Only development worlds are used: the stress worlds (221-224, drivers weaker, stronger, fewer promotions, noisier) and a
calibration world (211) with the training assumptions, as the control. The locked test and integration worlds are not opened.
"""

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from abcml.features import schema
from abcml.features.builder import DatasetView
from abcml.features.history_baselines import history_rates
from abcml.model import artifact
from abcml.serving.adjustments import FactorAdjustments, day_multipliers, event_phases
from abcml.training import worlds

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "artifacts" / "models" / "v2-deploy-synthetic-v3-yearly"
WORLDS = {211: worlds.CALIBRATION, 221: worlds.STRESS, 222: worlds.STRESS, 223: worlds.STRESS, 224: worlds.STRESS}
HISTORY_CAP = schema.HISTORY_DAYS  # what the backend sends and the deployed model was trained with
FIRST_FORECAST = date(2024, 7, 7)  # half a year of forecasts before the first evaluated week
FIRST_SCORED, LAST_SCORED = date(2025, 1, 5), date(2025, 12, 1)
SPARSE_RATE = 0.2  # below this mean_28 the service answers with the baseline, which takes no factors
SMALL_SHOPS, SMALL_SIZE = 5, 40
H = schema.HORIZON


def sundays(first: date, last: date):
    day = first
    while day <= last:
        yield day
        day += timedelta(days=7)


def dump(out: Path) -> None:
    predictor = artifact.load(MODEL)
    out.mkdir(parents=True, exist_ok=True)
    for seed, purpose in WORLDS.items():
        ds = worlds.load_world(ROOT / "data" / "worlds", seed, purpose)
        view = DatasetView(ds, history_cap=HISTORY_CAP)
        start = date.fromisoformat(str(ds["dates"][0]))
        index = lambda day: (day - start).days
        skus = np.arange(len(ds["variant_id"]))
        forecasts = []
        for origin in sundays(FIRST_FORECAST, LAST_SCORED):
            t = index(origin)
            ready = skus[view.listed_before(t) >= 35]
            batch = view.batch(ready, t)
            _, daily = predictor.daily(batch)
            mean28 = history_rates(batch)["mean_28"]
            for row, sku in enumerate(ready):
                forecasts.append({"sku": int(sku), "origin": origin.isoformat(), "model": bool(mean28[row] >= SPARSE_RATE),
                                  "daily": [round(float(value), 4) for value in daily[row]],
                                  "discounts": [round(float(value), 4) for value in batch.future_discount[row]]})
        last = index(LAST_SCORED) + H
        rng = np.random.default_rng(seed)
        shops = {"large": skus.tolist()}
        for number in range(SMALL_SHOPS):
            shops[f"small-{number + 1}"] = sorted(rng.choice(skus, SMALL_SIZE, replace=False).tolist())
        payload = {
            "seed": seed, "start": start.isoformat(), "days": last, "shops": shops,
            "store_open": ds["store_open"][:last].astype(int).tolist(),
            "skus": [{"id": str(ds["variant_id"][sku]), "category": str(ds["category"][sku]), "sector": str(ds["sector"][sku]),
                      "units": ds["units_sold"][sku, :last].astype(int).tolist(),
                      "stockout": ds["stockout"][sku, :last].astype(int).tolist(),
                      "listed": ds["listed"][sku, :last].astype(int).tolist(),
                      "discount": [round(float(value), 4) for value in ds["discount"][sku, :last]]} for sku in skus],
            "forecasts": forecasts,
        }
        (out / f"world-{seed}.json").write_text(json.dumps(payload), encoding="utf-8")
        print(f"world {seed}: {len(forecasts)} forecasts")


def _errors(actual, forecast, mask):
    a, f = actual[mask], forecast[mask]
    return float(np.abs(a - f).sum()), float((f - a).sum()), float(a.sum())


def score(out: Path) -> dict:
    report = {}
    for seed in WORLDS:
        if not (out / f"factors-{seed}.json").exists():
            continue
        data = json.loads((out / f"world-{seed}.json").read_text(encoding="utf-8"))
        measured = json.loads((out / f"factors-{seed}.json").read_text(encoding="utf-8"))
        start = date.fromisoformat(data["start"])
        units = np.array([sku["units"] for sku in data["skus"]], dtype=float)
        stockout = np.array([sku["stockout"] for sku in data["skus"]], dtype=bool)
        listed = np.array([sku["listed"] for sku in data["skus"]], dtype=bool)
        store_open = np.array(data["store_open"], dtype=bool)
        by_origin = {}
        for forecast in data["forecasts"]:
            by_origin.setdefault(forecast["origin"], {})[forecast["sku"]] = forecast
        phases = {}
        world = {}
        for shop, members in data["shops"].items():
            totals = {}
            adjusted_share = []
            for origin_text, adjustments in measured["shops"][shop].items():
                origin = date.fromisoformat(origin_text)
                if not FIRST_SCORED <= origin <= LAST_SCORED:
                    continue
                t = (origin - start).days
                days = [origin + timedelta(days=step) for step in range(H)]
                for day in days:
                    if day not in phases:
                        phases[day] = event_phases(day)
                touched = 0
                for sku in members:
                    forecast = by_origin.get(origin_text, {}).get(sku)
                    if forecast is None or not forecast["model"]:
                        continue
                    daily = np.array(forecast["daily"])
                    discounts = np.array(forecast["discounts"])
                    given = adjustments.get(data["skus"][sku]["id"])
                    factors = day_multipliers(origin, discounts, FactorAdjustments.model_validate(given) if given else None)
                    touched += bool(given)
                    actual = units[sku, t:t + H]
                    usable = ~stockout[sku, t:t + H] & listed[sku, t:t + H] & store_open[t:t + H]
                    kinds = {
                        "all": np.ones(H, dtype=bool),
                        "promotion": discounts >= 0.05,
                        "event": np.array([bool(phases[day]) for day in days]),
                    }
                    kinds["plain"] = ~kinds["promotion"] & ~kinds["event"]
                    for horizon in (7, 14, 28):
                        window = np.arange(H) < horizon
                        for kind, picked in kinds.items():
                            mask = usable & window & picked
                            if not mask.any():
                                continue
                            entry = totals.setdefault(f"{horizon}|{kind}", np.zeros(7))
                            before_abs, before_bias, actual_sum = _errors(actual, daily, mask)
                            after_abs, after_bias, _ = _errors(actual, daily * factors, mask)
                            # What ordering reads: the product's total over the window, not each day.
                            entry += [before_abs, after_abs, before_bias, after_bias, actual_sum, abs(before_bias), abs(after_bias)]
                total = sum(1 for sku in members if by_origin.get(origin_text, {}).get(sku, {}).get("model"))
                adjusted_share.append(touched / total if total else 0.0)
            world[shop] = {
                "adjusted_share": round(float(np.mean(adjusted_share)), 3) if adjusted_share else 0.0,
                "wape": {key: {"before": round(v[0] / v[4], 4), "after": round(v[1] / v[4], 4),
                               "total_before": round(v[5] / v[4], 4), "total_after": round(v[6] / v[4], 4),
                               "bias_before": round(v[2] / v[4], 4), "bias_after": round(v[3] / v[4], 4)}
                         for key, v in sorted(totals.items()) if v[4] > 0},
            }
        world["statuses"] = measured.get("statuses", {})
        report[str(seed)] = world
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("dump", "score"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.step == "dump":
        dump(args.out)
    else:
        report = score(args.out)
        print("world shop adjusted | total error 7d all, 14d all, 7d event days, 7d promotion days (before -> after) | bias 14d")
        for seed, world in report.items():
            for shop in [name for name in world if name != "statuses"]:
                w = world[shop]["wape"]
                cells = [f"{w[k]['total_before']:.3f}->{w[k]['total_after']:.3f}" if k in w else "-" for k in ("7|all", "14|all", "7|event", "7|promotion")]
                print(seed, shop, f"{world[shop]['adjusted_share']:.2f}", " ".join(cells), f"{w['14|all']['bias_before']:+.3f}->{w['14|all']['bias_after']:+.3f}")


if __name__ == "__main__":
    main()
