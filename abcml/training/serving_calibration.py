"""Choices of the serving layer (fallback gate, confidence cuts), made on validation worlds and confirmed on stress worlds.

Requests are built exactly like the backend does (up to 400 days of history, true age, 28-day plan) and sent through the engine,
so these numbers describe the deployed path rather than the offline frames. Locked worlds are never opened.
"""

import json
from datetime import date
from pathlib import Path

import numpy as np

from abcml.features import builder, schema
from abcml.model.calibration import is_eventful
from abcml.serving import app as v2_api
from abcml.serving.schemas import RequestV2
from abcml.training import worlds

HISTORY = schema.HISTORY_DAYS  # what the backend sends (60 days until 2026-12-21)
FIRST_ORIGIN = 60  # first origin tried; the period filter below decides
ORIGIN_STEP = 28
MAX_SKUS = 200
GATE_RATIOS = (None, 1.0, 1.15, 1.3, 1.5, 2.0)


def _requests(ds, origin: int, skus: np.ndarray) -> dict:
    dates = [date.fromisoformat(str(value)) for value in ds["dates"]]
    groups = sorted({str(ds["category"][sku]) for sku in skus})
    variants = []
    for sku in skus:
        first = int(np.argmax(ds["listed"][sku]))
        start = max(first, origin - HISTORY)
        variants.append({
            "variant_id": str(sku), "group_id": str(ds["category"][sku]), "age_days": origin - first,
            # The list price of the past days, as the backend reads it from the sales; the plan leaves it out (the backend
            # only knows today's price), so a change inside the window is learned once it has happened.
            "history": [{"date": dates[t].isoformat(), "units_sold": int(ds["units_sold"][sku, t]), "stockout": bool(ds["stockout"][sku, t]),
                         "discount": float(ds["discount"][sku, t]), "store_open": bool(ds["store_open"][t]),
                         "regular_price": float(ds["regular_price"][sku, t])} for t in range(start, origin)],
            "plan": [{"date": dates[t].isoformat(), "discount": float(ds["discount"][sku, t]), "store_open": bool(ds["store_open"][t])}
                     for t in range(origin, origin + 28)]})
    return {"request_id": "experiment", "as_of": dates[origin - 1].isoformat(), "variants": variants,
            "groups": [{"group_id": group, "history": builder.group_totals(ds, group, origin, HISTORY)} for group in groups]}


def collect(root: Path, engine, purpose: str, seed: int) -> list:
    ds = worlds.load_world(root, seed, purpose)
    dates = [date.fromisoformat(str(value)) for value in ds["dates"]]
    first_day, last_day = worlds.PERIODS[purpose]
    rng = np.random.default_rng(seed)
    rows = []
    for origin in range(FIRST_ORIGIN, len(dates) - 28, ORIGIN_STEP):
        if not first_day <= dates[origin] <= last_day:
            continue
        listed = np.flatnonzero(ds["listed"][:, origin - 1] & (ds["listed"][:, origin - 1 - 27:origin].sum(axis=1) >= 28))
        if len(listed) > MAX_SKUS:
            listed = np.sort(rng.choice(listed, MAX_SKUS, replace=False))
        output = engine.run(RequestV2.model_validate(_requests(ds, origin, listed)))
        for sku, result in zip(listed, output["results"]):
            if result["status"] != "OK":
                continue
            entry = {"seed": seed, "origin": origin, "sku": int(sku), "age": int(origin - np.argmax(ds["listed"][sku])),
                     "backtest": result["backtest"], "confidence_width": None}
            for window in (7, 14):
                stock = ds["stockout"][sku, origin:origin + window]
                opened = ds["store_open"][origin:origin + window]
                entry[f"usable{window}"] = bool(not stock.any())
                entry[f"actual{window}"] = int(ds["units_sold"][sku, origin:origin + window].sum())
                entry[f"model{window}"] = result["totals"][f"d{window}"] if result["model"] == "LIGHTGBM_V2" else None
            by_model = {item["model"]: item for item in result["comparison"]}
            entry["model7"], entry["model14"] = by_model["LIGHTGBM_V2"]["totals"]["d7"], by_model["LIGHTGBM_V2"]["totals"]["d14"]
            entry["base7"], entry["base14"] = by_model["MEAN_28"]["totals"]["d7"], by_model["MEAN_28"]["totals"]["d14"]
            band = result["quantiles"]["d14"]
            entry["width14"] = (band["p90"] - band["p10"]) / max(entry["model14"], 1e-9)
            entry["eventful7"] = bool(is_eventful(np.array([[p["discount"] for p in _plan(ds, sku, origin)[:7]]]),
                                                  np.array([[p["store_open"] for p in _plan(ds, sku, origin)[:7]]]))[0])
            rows.append(entry)
    return rows


def _plan(ds, sku: int, origin: int) -> list:
    return [{"discount": float(ds["discount"][sku, t]), "store_open": bool(ds["store_open"][t])} for t in range(origin, origin + 7)]


def _wape(rows: list, pick) -> float | None:
    actual = sum(row["actual7"] for row in rows)
    return None if actual == 0 else sum(abs(pick(row) - row["actual7"]) for row in rows) / actual


def _gated(row: dict, ratio) -> float:
    bt = row["backtest"]
    if ratio is not None and bt["count"] >= 3 and bt["model"] and bt["mean_28"]:
        model, base = bt["model"]["wape"], bt["mean_28"]["wape"]
        if model is not None and base and model > ratio * base:
            return row["base7"]
    return row["model7"]


def gate_table(rows: list) -> dict:
    usable = [row for row in rows if row["usable7"]]
    sparse = [row for row in usable if row["base7"] < 3.5]  # mean_28 below 0.5 units/day
    table = {}
    for ratio in GATE_RATIOS:
        key = "none" if ratio is None else str(ratio)
        table[key] = {
            "all": _wape(usable, lambda row: _gated(row, ratio)), "sparse": _wape(sparse, lambda row: _gated(row, ratio)),
            "switched_share": float(np.mean([_gated(row, ratio) != row["model7"] for row in usable])),
        }
    table["mean_28"] = {"all": _wape(usable, lambda row: row["base7"]), "sparse": _wape(sparse, lambda row: row["base7"])}
    table["windows"] = len(usable)
    table["sparse_windows"] = len(sparse)
    return table


def confidence_table(rows: list, cuts: tuple) -> dict:
    usable = [row for row in rows if row["usable14"]]
    tiers = {"HIGH": [], "MEDIUM": [], "LOW": []}
    for row in usable:
        tiers["HIGH" if row["width14"] <= cuts[0] else "MEDIUM" if row["width14"] <= cuts[1] else "LOW"].append(row)
    result = {}
    for name, members in tiers.items():
        actual = sum(row["actual14"] for row in members)
        result[name] = {"windows": len(members), "wape14": None if actual == 0 else sum(abs(row["model14"] - row["actual14"]) for row in members) / actual}
    return result


def run(root: Path, run_dir: Path, model_dir: Path) -> dict:
    engine = v2_api.load_engine(model_dir)
    collected = {}
    for purpose, seeds in ((worlds.VALIDATION, worlds.deploy_seeds(worlds.VALIDATION)), (worlds.STRESS, worlds.deploy_seeds(worlds.STRESS))):
        rows = []
        for seed in seeds:
            rows += collect(root, engine, purpose, seed)
            print(f"collected {purpose} {seed}: {len(rows)} rows", flush=True)
        collected[purpose] = rows
    validation = collected[worlds.VALIDATION]
    widths = np.array([row["width14"] for row in validation if row["usable14"]])
    cuts = (float(np.quantile(widths, 1 / 3)), float(np.quantile(widths, 2 / 3)))
    result = {
        "gate": {purpose: gate_table(rows) for purpose, rows in collected.items()},
        "confidence_cuts": cuts,
        "confidence": {purpose: confidence_table(rows, cuts) for purpose, rows in collected.items()},
    }
    (run_dir / "experiment-serving.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
