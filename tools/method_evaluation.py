"""How does the model compare with simple methods, and does blending its ordinary level with one make forecasts closer?

  python tools/method_evaluation.py collect --out DIR   # forecasts of every week of the development worlds
  python tools/method_evaluation.py report  --out DIR   # tune blend weights on the calibration worlds, report on stress worlds

A blend only touches the ordinary level. The model's own plain forecast (no promotion, no event) is compared with a
simple method's plain-day level; the ratio is mixed in with weight 1-w, and the model's promotion, event, weekday and
closure shape stays on top:  blend_day = model_day * (w + (1-w) * simple_level / model_plain_level).

Weights are chosen per demand class on the calibration worlds (211, 212) and reported on the stress worlds (221-224),
which they never saw. The locked test and integration worlds are not opened.
"""

import argparse
import json
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from abcml.features import schema
from abcml.features.builder import DatasetView
from abcml.features.compute import compute_features
from abcml.features.history_baselines import history_rates
from abcml.features.level_baselines import CLASSES, PROMOTION_DEPTH, demand_class, level_rates, plain_days, weekday_daily
from abcml.model import artifact
from abcml.serving.adjustments import event_phases
from abcml.training import worlds

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "artifacts" / "models" / "v2-deploy-synthetic-v3-yearly"
TUNE = {211: worlds.CALIBRATION, 212: worlds.CALIBRATION}
REPORT = {221: worlds.STRESS, 222: worlds.STRESS, 223: worlds.STRESS, 224: worlds.STRESS}
HISTORY_CAP = schema.HISTORY_DAYS  # what the backend sends and the deployed model was trained with
FIRST, LAST = date(2025, 1, 5), date(2025, 12, 1)
SPARSE_RATE = 0.2  # the service answers with mean_28 below this
RATIO_CLIP = (1 / 3, 3.0)
WEIGHTS = np.round(np.arange(0, 1.01, 0.1), 2)
LEVELS = ("mean", "ses", "croston")
H = schema.HORIZON
SPANS = (7, 14)


def sundays(first: date, last: date):
    day = first
    while day <= last:
        yield day
        day += timedelta(days=7)


def plain_model(predictor, batch) -> np.ndarray:
    """The model's forecast with no promotion and no calendar event: its view of the ordinary level."""
    quiet = replace(batch, future_discount=np.zeros_like(batch.future_discount))
    features, base = compute_features(quiet)
    names = {name: position for position, name in enumerate(schema.FEATURE_NAMES)}
    for name in schema.EVENT_COLUMNS:
        features[:, :, names[name]] = np.nan
    features[:, :, names["is_public_holiday"]] = 0
    rates = predictor.rates(features.reshape(batch.skus * H, -1), np.repeat(base, H)).reshape(batch.skus, H)
    return rates * batch.future_open


def collect(out: Path) -> None:
    predictor = artifact.load(MODEL)
    out.mkdir(parents=True, exist_ok=True)
    phases = {}
    for seed, purpose in {**TUNE, **REPORT}.items():
        ds = worlds.load_world(ROOT / "data" / "worlds", seed, purpose)
        view = DatasetView(ds, history_cap=HISTORY_CAP)
        start = date.fromisoformat(str(ds["dates"][0]))
        units, stockout, listed = ds["units_sold"].astype(float), ds["stockout"].astype(bool), ds["listed"].astype(bool)
        store_open = ds["store_open"].astype(bool)
        skus = np.arange(len(ds["variant_id"]))
        rows = {key: [] for key in ("sku", "origin", "klass", "sparse", "promo", "event", "width14", "disagree",
                                     *[f"{name}{span}" for name in ("actual", "model", "mean28", "ses", "croston", "weekday")
                                       for span in SPANS], *[f"ratio_{level}" for level in LEVELS])}
        for origin in sundays(FIRST, LAST):
            t = (origin - start).days
            ready = skus[view.listed_before(t) >= 35]
            batch = view.batch(ready, t)
            _, daily = predictor.daily(batch)
            plain = plain_model(predictor, batch)
            raw = history_rates(batch)
            levels = level_rates(batch)
            weekday = weekday_daily(batch)
            klass = demand_class(batch)
            open_days = np.maximum(batch.future_open.sum(axis=1), 1)
            plain_level = plain.sum(axis=1) / open_days
            days = [origin + timedelta(days=step) for step in range(H)]
            for day in days:
                if day not in phases:
                    phases[day] = bool(event_phases(day))
            event_day = np.array([phases[day] for day in days])
            usable = ~stockout[ready, t:t + H] & listed[ready, t:t + H] & store_open[None, t:t + H]
            actual = units[ready, t:t + H] * usable
            open_usable = usable & batch.future_open
            total14 = daily[:, :14].sum(axis=1)
            width = np.zeros(len(ready))
            if predictor.calibration is not None:
                eventful = (batch.future_discount[:, :14] > 0).any(axis=1) | (~batch.future_open[:, :14]).any(axis=1)
                quantiles = predictor.calibration.quantiles(14, total14, eventful)
                levels_at = predictor.calibration.levels
                width = (quantiles[:, levels_at.index(0.90)] - quantiles[:, levels_at.index(0.10)]) / np.maximum(total14, 1e-9)
            rows["sku"].append(ready)
            rows["origin"].append(np.full(len(ready), t))
            rows["klass"].append(klass)
            rows["sparse"].append(raw["mean_28"] < SPARSE_RATE)
            rows["promo"].append((batch.future_discount[:, :7] >= PROMOTION_DEPTH).any(axis=1))
            rows["event"].append(np.repeat(event_day[:7].any(), len(ready)))
            rows["width14"].append(width)
            rows["disagree"].append(np.abs(np.log((plain_level + 0.05) / (levels["mean"] + 0.05))))
            for span in SPANS:
                mask = usable[:, :span]
                rows[f"actual{span}"].append(actual[:, :span].sum(axis=1))
                rows[f"model{span}"].append((daily[:, :span] * mask).sum(axis=1))
                count = open_usable[:, :span].sum(axis=1)
                rows[f"mean28{span}"].append(raw["mean_28"] * count)
                rows[f"ses{span}"].append(raw["ses"] * count)
                rows[f"croston{span}"].append(raw["croston_sba"] * count)
                rows[f"weekday{span}"].append((weekday[:, :span] * mask).sum(axis=1))
            for level in LEVELS:
                rows[f"ratio_{level}"].append(np.clip(levels[level] / np.maximum(plain_level, 1e-6), *RATIO_CLIP))
        arrays = {key: np.concatenate(value) for key, value in rows.items()}
        np.savez_compressed(out / f"world-{seed}.npz", **arrays)
        print(f"world {seed}: {len(arrays['sku'])} forecasts, plain-day share {plain_days(batch).mean():.2f}")


def load(out: Path, seeds) -> dict:
    parts = []
    for seed in seeds:
        data = dict(np.load(out / f"world-{seed}.npz"))
        data["world"] = np.full(len(data["sku"]), seed)
        parts.append(data)
    return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}


def wape(forecast: np.ndarray, actual: np.ndarray) -> float:
    total = actual.sum()
    return float(np.abs(forecast - actual).sum() / total) if total > 0 else float("nan")


def bias(forecast: np.ndarray, actual: np.ndarray) -> float:
    total = actual.sum()
    return float((forecast - actual).sum() / total) if total > 0 else float("nan")


def blended(data: dict, span: int, level: str, weight) -> np.ndarray:
    return data[f"model{span}"] * (weight + (1 - weight) * data[f"ratio_{level}"])


def tune(data: dict) -> dict:
    """Per demand class, the simple level and weight with the lowest 7- and 14-day error on the calibration worlds."""
    chosen = {}
    for index, name in enumerate(CLASSES):
        rows = data["klass"] == index
        if not rows.any():
            chosen[name] = {"level": "mean", "weight": 1.0, "rows": 0}
            continue
        best = None
        for level in LEVELS:
            for weight in WEIGHTS:
                score = np.mean([wape(blended(data, span, level, weight)[rows], data[f"actual{span}"][rows]) for span in SPANS])
                if best is None or score < best[0] - 1e-9:
                    best = (score, level, float(weight))
        model_score = np.mean([wape(data[f"model{span}"][rows], data[f"actual{span}"][rows]) for span in SPANS])
        chosen[name] = {"level": best[1], "weight": best[2], "rows": int(rows.sum()), "score": round(best[0], 4),
                        "model_score": round(float(model_score), 4)}
    return chosen


def policy(data: dict, span: int, chosen: dict) -> np.ndarray:
    result = data[f"model{span}"].copy()
    for index, name in enumerate(CLASSES):
        rows = data["klass"] == index
        result[rows] = blended(data, span, chosen[name]["level"], chosen[name]["weight"])[rows]
    return result


def methods(data: dict, span: int, chosen: dict) -> dict:
    sparse = data["sparse"]
    return {
        "model": data[f"model{span}"],
        "service": np.where(sparse, data[f"mean28{span}"], data[f"model{span}"]),
        "mean_28": data[f"mean28{span}"], "ses": data[f"ses{span}"], "croston": data[f"croston{span}"],
        "weekday": data[f"weekday{span}"],
        "blend50": blended(data, span, "mean", 0.5),
        "blend_class": policy(data, span, chosen),
    }


def table(data: dict, chosen: dict, title: str, rows: np.ndarray | None = None) -> None:
    rows = np.ones(len(data["sku"]), dtype=bool) if rows is None else rows
    print(f"\n{title}  ({int(rows.sum())} forecasts)")
    by_span = {span: methods(data, span, chosen) for span in SPANS}
    print(f"{'method':<12}" + "".join(f"{'wape' + str(s):>9}{'bias' + str(s):>9}" for s in SPANS))
    for name in by_span[7]:
        cells = "".join(f"{wape(by_span[s][name][rows], data[f'actual{s}'][rows]):>9.3f}"
                        f"{bias(by_span[s][name][rows], data[f'actual{s}'][rows]):>+9.3f}" for s in SPANS)
        print(f"{name:<12}{cells}")


def breakdown(data: dict, chosen: dict, title: str) -> None:
    names = ("model", "service", "weekday", "croston", "blend50", "blend_class")
    groups = {
        "promo week": data["promo"], "event week": data["event"] & ~data["promo"], "plain week": ~data["promo"] & ~data["event"],
        **{name: data["klass"] == index for index, name in enumerate(CLASSES)},
        "sparse": data["sparse"], **{f"world {seed}": data["world"] == seed for seed in np.unique(data["world"])},
    }
    print(f"\n{title}: 7-day WAPE")
    print(f"{'group':<14}{'n':>7}" + "".join(f"{name:>12}" for name in names))
    by = methods(data, 7, chosen)
    for group, rows in groups.items():
        if not rows.any():
            continue
        print(f"{group:<14}{int(rows.sum()):>7}" + "".join(f"{wape(by[name][rows], data['actual7'][rows]):>12.3f}" for name in names))


def signals(data: dict) -> None:
    """Does a forecast's error grow with its interval width, or with how far the model's level is from the simple one?"""
    print("\nconfidence signals: 14-day WAPE of the model by tercile (low -> high)")
    rows = ~data["sparse"]
    for name in ("width14", "disagree"):
        values = data[name][rows]
        cuts = np.quantile(values, (1 / 3, 2 / 3))
        bucket = np.digitize(values, cuts)
        cells = [wape(data["model14"][rows][bucket == b], data["actual14"][rows][bucket == b]) for b in range(3)]
        print(f"{name:<10} " + "  ".join(f"{cell:.3f}" for cell in cells) + f"   cuts {cuts[0]:.2f} / {cuts[1]:.2f}")
    width = data["width14"][rows]
    disagree = data["disagree"][rows]
    w_cut = np.quantile(width, 2 / 3)
    d_cut = np.quantile(disagree, 2 / 3)
    for label, mask in (("narrow, agree", (width < w_cut) & (disagree < d_cut)), ("narrow, disagree", (width < w_cut) & (disagree >= d_cut)),
                        ("wide, agree", (width >= w_cut) & (disagree < d_cut)), ("wide, disagree", (width >= w_cut) & (disagree >= d_cut))):
        print(f"  {label:<18} n={int(mask.sum()):>6}  wape14 {wape(data['model14'][rows][mask], data['actual14'][rows][mask]):.3f}")


def report(out: Path) -> dict:
    tuning = load(out, TUNE)
    chosen = tune(tuning)
    print("weights chosen on the calibration worlds (weight = share of the model's level):")
    for name, entry in chosen.items():
        print(f"  {name:<13} {entry}")
    table(tuning, chosen, "calibration worlds 211, 212 (seen by the tuning)")
    stress = load(out, REPORT)
    table(stress, chosen, "stress worlds 221-224 (unseen)")
    breakdown(stress, chosen, "stress worlds")
    signals(stress)
    (out / "chosen.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("collect", "report"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.step == "collect":
        collect(args.out)
    else:
        report(args.out)


if __name__ == "__main__":
    main()
