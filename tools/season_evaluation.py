"""How the served forecast does in the weeks a season starts and ends, with and without the backend's level correction.

  python tools/season_evaluation.py collect --model DIR --out DIR [--history 400] [--worlds dev|nominal]
  python tools/season_evaluation.py report  --run NAME=DIR [--run NAME=DIR ...] [--json FILE]
  python tools/season_evaluation.py holdout --model NAME=DIR [--model NAME=DIR ...] --out DIR   # once only

`collect` sends one request a week (as the backend does: true age, up to `--history` days, 28-day plan) for 200 SKUs of each
world: the 120 with the widest season swing and 80 others, the same SKUs for every model. `--history 300` plays a shop that
has used the system for less than a year. Development worlds only (validation, and the weaker and stronger stress worlds,
sim-v3 and sim-v4); the locked test and integration worlds are never opened. `holdout` opens the locked season holdout
worlds (901-904, other season shapes) once, collects every model given on them and writes the report; a second run is refused.

`report` scores every SKU-origin on the 7, 14 and 28 days ahead that ran out of stock on none of them, grouped by the
season phase of those days: the simulator's own season multiplier over the window against the 28 days before the origin.
Methods: the 28-day mean, the model alone, and the model times the level correction the backend would have applied then
(`computeCorrection` in abc-backend/src/modules/ai-forecast/forecast-accuracy.ts, replayed week by week on the run's own
forecasts). WAPE and bias are over the summed units; "over" and "under" split the error into units forecast too many (what
an order would have overbought) and too few.
"""

import argparse
import json
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

from abcml.features import builder, schema
from abcml.serving import app as v2_api
from abcml.serving.schemas import RequestV2
from abcml.training import worlds

ROOT = Path(__file__).resolve().parents[1]
WORLDS_DIR = ROOT / "data" / "worlds"
NOMINAL = [(201, worlds.VALIDATION), (202, worlds.VALIDATION), (601, worlds.VALIDATION), (602, worlds.VALIDATION)]
STRESS = [(221, worlds.STRESS), (222, worlds.STRESS), (621, worlds.STRESS), (622, worlds.STRESS)]
PLANS = {"dev": NOMINAL + STRESS, "nominal": NOMINAL}
SEASONAL_SKUS, OTHER_SKUS = 120, 80
WARMUP_FROM, SCORE_FROM, SCORE_TO = date(2024, 11, 17), date(2025, 1, 5), date(2025, 12, 21)  # warm-up feeds the correction only
WINDOWS = (7, 14, 28)
PHASES = (("strong_start", 1.10, np.inf), ("start", 1.05, 1.10), ("stable", 0.95, 1.05), ("end", 0.90, 0.95), ("strong_end", -np.inf, 0.90))
NEW_SKU_DAYS = 392  # younger than this at the origin: no own sales a year before the forecast and the 28 days before them

# abc-backend forecast-accuracy.ts: CORRECTION and SALES_DISPERSION
MIN_WINDOWS, MAX_WINDOWS, MIN_DEVIATION, DEADBAND, LOW, HIGH, MIN_EVIDENCE, DISPERSION = 2, 6, 0.1, 0.05, 0.7, 1.5, 2, 1.5


def level_correction(windows: list) -> float:
    """The backend's level correction from past weeks, newest first, each (sold, raw forecast)."""
    used = windows[:MAX_WINDOWS]
    if len(used) < MIN_WINDOWS:
        return 1.0
    ratios = [sold / predicted for sold, predicted in used]
    recent = ratios[:3]
    if not (all(r > 1 + MIN_DEVIATION for r in recent) or all(r < 1 - MIN_DEVIATION for r in recent)):
        return 1.0
    sold, expected = sum(s for s, _ in used), sum(p for _, p in used)
    band = MIN_EVIDENCE * np.sqrt(DISPERSION / expected) if expected > 0 else 0.0
    if not sold > 0 or abs(np.log(sold / expected)) < band:
        return 1.0
    scale = 1 + (float(np.median(ratios)) - 1) * (len(used) / (len(used) + 1))
    if abs(scale - 1) < DEADBAND:
        return 1.0
    return min(HIGH, max(LOW, round(scale, 2)))


def chosen_skus(ds, origin: int, seed: int) -> np.ndarray:
    """The SKUs listed for the 60 days before the first origin: the widest season swings over the scored year, then others."""
    listed = np.flatnonzero(ds["listed"][:, origin - 60:origin].all(axis=1))
    season = ds["oracle_season"][listed][:, origin:origin + 400]
    swing = season.max(axis=1) / np.maximum(season.min(axis=1), 1e-9)
    order = listed[np.argsort(-swing, kind="stable")]
    seasonal, rest = order[:SEASONAL_SKUS], order[SEASONAL_SKUS:]
    rng = np.random.default_rng(seed)
    others = rng.choice(rest, min(OTHER_SKUS, len(rest)), replace=False) if len(rest) else rest
    return np.sort(np.concatenate([seasonal, others]).astype(int))


def request(ds, dates: list, origin: int, skus: np.ndarray, history: int) -> dict:
    """What the backend sends for these SKUs at this origin, as if the shop had only `history` days of data."""
    groups = sorted({str(ds["category"][sku]) for sku in skus})
    variants = []
    for sku in skus:
        first = max(int(np.argmax(ds["listed"][sku])), origin - history)
        start = max(first, origin - schema.HISTORY_DAYS)
        variants.append({
            "variant_id": str(sku), "group_id": str(ds["category"][sku]), "age_days": origin - first,
            "history": [{"date": dates[t].isoformat(), "units_sold": int(ds["units_sold"][sku, t]), "stockout": bool(ds["stockout"][sku, t]),
                         "discount": float(ds["discount"][sku, t]), "store_open": bool(ds["store_open"][t]),
                         "regular_price": float(ds["regular_price"][sku, t])} for t in range(start, origin)],
            "plan": [{"date": dates[t].isoformat(), "discount": float(ds["discount"][sku, t]), "store_open": bool(ds["store_open"][t])}
                     for t in range(origin, origin + schema.HORIZON)]})
    # The group totals of the whole shop, as the backend sends them; a model of an older feature schema ignores them.
    return {"request_id": "season-evaluation", "as_of": dates[origin - 1].isoformat(), "variants": variants,
            "groups": [{"group_id": group, "history": builder.group_totals(ds, group, origin, history)} for group in groups]}


def collect(model: Path, out: Path, history: int, plan: list) -> None:
    engine = v2_api.load_engine(model)
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.json").write_text(json.dumps({"model": str(model), "version": getattr(engine, "model_version", None),
                                              "history": history, "worlds": [seed for seed, _ in plan]}, indent=2), encoding="utf-8")
    for seed, purpose in plan:
        ds = worlds.load_world(WORLDS_DIR, seed, purpose)
        dates = [date.fromisoformat(str(value)) for value in ds["dates"]]
        index = {day: position for position, day in enumerate(dates)}
        first, last = index[WARMUP_FROM], index[SCORE_TO]
        skus = chosen_skus(ds, first, seed)
        origins = np.arange(first, last + 1, 7)
        rates = np.full((len(origins), len(skus), schema.HORIZON), np.nan, dtype=np.float32)
        for row, origin in enumerate(origins):
            live = np.flatnonzero(ds["listed"][skus, origin - 1].astype(bool))
            if not len(live):
                continue
            output = engine.run(RequestV2.model_validate(request(ds, dates, int(origin), skus[live], history)))
            for column, result in zip(live, output["results"]):
                if result["status"] == "OK":
                    rates[row, column] = result["daily"]
            print(f"world {seed} {dates[origin]}", flush=True)
        np.savez_compressed(out / f"world-{seed}.npz", skus=skus, origins=origins, rates=rates)


HOLDOUT_ACCESS = ROOT / "artifacts" / "evaluation" / "season" / "holdout-access.json"


def holdout(models: dict, out: Path) -> dict:
    """The one-shot season acceptance: every model on the season holdout worlds, then the report."""
    if HOLDOUT_ACCESS.exists():
        raise PermissionError(f"the season holdout worlds were already used ({HOLDOUT_ACCESS})")
    HOLDOUT_ACCESS.parent.mkdir(parents=True, exist_ok=True)
    HOLDOUT_ACCESS.write_text(json.dumps({"time": datetime.now(timezone.utc).isoformat(), "models": {k: str(v) for k, v in models.items()},
                                          "worlds": list(worlds.ROLE_SEEDS_SEASON[worlds.SEASON_HOLDOUT])}, indent=2), encoding="utf-8")
    plan = [(seed, worlds.SEASON_HOLDOUT) for seed in worlds.ROLE_SEEDS_SEASON[worlds.SEASON_HOLDOUT]]
    report = {}
    with worlds.season_holdout_access():
        for seed, _ in plan:
            worlds.ensure_world(WORLDS_DIR, seed)
        for name, model in models.items():
            collect(model, out / name, schema.HISTORY_DAYS, plan)
            report[name] = summarise(score_run(out / name))
            print_table(name, report[name], "all", "7")
            print_table(name, report[name], "all", "14")
    (HOLDOUT_ACCESS.parent / "holdout-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _phase(value: float) -> str:
    return next(name for name, low, high in PHASES if low <= value < high)


def score_run(directory: Path) -> list:
    """One row per scored SKU-origin and window."""
    meta = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    rows = []
    for seed in meta["worlds"]:
        purpose = worlds.role_of(seed)
        ds = worlds.load_world(WORLDS_DIR, seed, purpose)
        dates = [date.fromisoformat(str(value)) for value in ds["dates"]]
        saved = np.load(directory / f"world-{seed}.npz")
        skus, origins, rates = saved["skus"], saved["origins"], saved["rates"]
        units, stockout = ds["units_sold"].astype(float), ds["stockout"].astype(bool)
        listed, season = ds["listed"].astype(bool), ds["oracle_season"]
        for column, sku in enumerate(skus):
            first_listed = int(np.argmax(listed[sku]))
            past = []  # newest last: (sold, raw forecast) of clean 7-day windows that had ended
            for row, origin in enumerate(origins):
                forecast = rates[row, column]
                scale = level_correction(list(reversed([item[1:] for item in past if item[0] + 7 <= origin])))
                if np.isnan(forecast[0]):
                    continue
                before = slice(origin - 28, origin)
                clean_before = ~stockout[sku, before] & listed[sku, before]
                mean_28 = units[sku, before][clean_before].mean() if clean_before.sum() >= 7 else np.nan
                week = slice(origin, origin + 7)
                if not stockout[sku, week].any() and listed[sku, week].all() and forecast[:7].sum() > 0:
                    past.append((origin, float(units[sku, week].sum()), float(forecast[:7].sum())))
                if dates[origin] < SCORE_FROM or np.isnan(mean_28):
                    continue
                for window in WINDOWS:
                    days = slice(origin, origin + window)
                    if stockout[sku, days].any() or not listed[sku, days].all():
                        continue
                    model = float(forecast[:window].sum())
                    rows.append({
                        "seed": seed, "nominal": seed in {s for s, _ in NOMINAL}, "window": window,
                        "phase": _phase(float(season[sku, days].mean() / season[sku, before].mean())),
                        "new": origin - max(first_listed, origin - meta["history"]) < NEW_SKU_DAYS,
                        "actual": float(units[sku, days].sum()), "mean_28": float(mean_28 * window),
                        "model": model, "corrected": model * scale, "scaled": scale != 1.0,
                    })
    return rows


def metrics(rows: list, key: str) -> dict:
    actual = np.array([row["actual"] for row in rows])
    forecast = np.array([row[key] for row in rows])
    total = actual.sum()
    if total <= 0:
        return {}
    error = forecast - actual
    return {"wape": float(np.abs(error).sum() / total), "bias": float(error.sum() / total),
            "over": float(np.clip(error, 0, None).sum() / total), "under": float(np.clip(-error, 0, None).sum() / total)}


SLICES = {
    "all": lambda row: True,
    "nominal": lambda row: row["nominal"],
    "stress": lambda row: not row["nominal"],
    "new_skus": lambda row: row["new"],
}


def summarise(rows: list) -> dict:
    result = {}
    for slice_name, keep in SLICES.items():
        for window in WINDOWS:
            for phase, _, _ in PHASES:
                part = [row for row in rows if row["window"] == window and row["phase"] == phase and keep(row)]
                if not part:
                    continue
                result.setdefault(slice_name, {}).setdefault(str(window), {})[phase] = {
                    "windows": len(part), "units": float(sum(row["actual"] for row in part)),
                    "scaled_share": float(np.mean([row["scaled"] for row in part])),
                    **{method: metrics(part, method) for method in ("mean_28", "model", "corrected")},
                }
    return result


def print_table(name: str, summary: dict, slice_name: str, window: str) -> None:
    part = summary.get(slice_name, {}).get(window)
    if not part:
        return
    print(f"\n{name} / {slice_name} / {window} days")
    print(f"{'phase':13}{'windows':>8}{'units':>9} | {'WAPE m28':>9}{'model':>8}{'+level':>8} | {'bias m28':>9}{'model':>8}{'+level':>8} | {'over':>6}{'under':>7} | {'scaled':>7}")
    for phase, _, _ in PHASES:
        cell = part.get(phase)
        if not cell:
            continue
        values = [cell[m] for m in ("mean_28", "model", "corrected")]
        print(f"{phase:13}{cell['windows']:>8}{cell['units']:>9.0f} | " + "".join(f"{v['wape'] * 100:>8.1f}%" for v in values)
              + " | " + "".join(f"{v['bias'] * 100:>+8.1f}%" for v in values)
              + f" | {values[2]['over'] * 100:>5.1f}%{values[2]['under'] * 100:>6.1f}% | {cell['scaled_share'] * 100:>6.1f}%")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("collect", "report", "holdout"))
    parser.add_argument("--model", action="append", default=[], help="DIR (collect) or NAME=DIR (holdout)")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--history", type=int, default=schema.HISTORY_DAYS)
    parser.add_argument("--worlds", choices=tuple(PLANS), default="dev")
    parser.add_argument("--run", action="append", default=[], help="NAME=DIR of a collected run")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.step == "collect":
        if len(args.model) != 1 or not args.out:
            parser.error("collect needs one --model and --out")
        collect(Path(args.model[0]), args.out, args.history, PLANS[args.worlds])
        return
    if args.step == "holdout":
        if not args.model or not args.out:
            parser.error("holdout needs --model NAME=DIR (one or more) and --out")
        holdout({item.split("=", 1)[0]: Path(item.split("=", 1)[1]) for item in args.model}, args.out)
        return
    report = {}
    for item in args.run:
        name, directory = item.split("=", 1)
        report[name] = summarise(score_run(Path(directory)))
        for slice_name in SLICES:
            print_table(name, report[name], slice_name, "7")
        print_table(name, report[name], "all", "14")
        print_table(name, report[name], "all", "28")
    if args.json:
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
