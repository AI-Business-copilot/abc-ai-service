"""One-shot acceptance of the deployed model through the v2 API path on the locked integration worlds.

Requests are built like the backend does (up to 400 days of history, true age, 28-day plan of discounts and opening days),
answered by the serving engine, and scored with the same windows, groups and replenishment replay as the Phase 4 test run.
The registered criteria are in docs/roadmap.md (5.9). Nothing here may be used to change the model or the serving settings.
"""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from abcml.features import builder, schema
from abcml.features.builder import EVAL_WINDOWS
from abcml.model.calibration import LEVELS
from abcml.serving import app as v2_api
from abcml.serving.schemas import RequestV2
from abcml.training import business, evaluate, evaluation, experiments, final_evaluation, serving_calibration, worlds

ACCESS_FILE = "integration-access.json"
HORIZON = schema.HORIZON
HISTORY_CAP = None  # the backend sends the model's full window (it sent 60 days at the one-shot run of 2026-12-01)
QUANTILE_KEYS = [f"p{int(round(level * 100)):02d}" for level in LEVELS]
SPARSE_RATE = 0.5  # units/day of the reference forecast below which a series counts as sparse
_MEAN_28 = schema.FEATURE_NAMES.index("mean_28")
_STD_28 = schema.FEATURE_NAMES.index("std_28")

CRITERIA = {
    "gain_shifted_7_nominal_min": 0.18,
    "coverage_p10_p90": (0.77, 0.83),
    "fill_gain_min": 0.03,
    "total_wape_loss_max": 0.005,
}


def engine_outputs(engine, ds, frame) -> dict:
    """Run the engine on every (series, origin) window of a frame, one request per origin (at most 200 variants each)."""
    count = len(frame) // HORIZON
    sku = frame.meta["sku_index"].reshape(count, HORIZON)[:, 0]
    origin = frame.meta["origin_index"].reshape(count, HORIZON)[:, 0]
    rates = np.zeros((count, HORIZON))
    valid = np.zeros(count, dtype=bool)
    always_model_7 = np.zeros(count)
    quantiles = {window: np.full((count, len(LEVELS)), np.nan) for window in (7, 14, 28)}
    for day in np.unique(origin):
        members = np.flatnonzero(origin == day)
        for start in range(0, len(members), serving_calibration.MAX_SKUS):
            chunk = members[start:start + serving_calibration.MAX_SKUS]
            request = RequestV2.model_validate(serving_calibration._requests(ds, int(day), sku[chunk]))
            for index, result in zip(chunk, engine.run(request)["results"]):
                if result["status"] != "OK":
                    continue
                valid[index] = True
                rates[index] = result["daily"]
                always_model_7[index] = {item["model"]: item for item in result["comparison"]}["LIGHTGBM_V2"]["totals"]["d7"]
                for window in quantiles:
                    quantiles[window][index] = [result["quantiles"][f"d{window}"][key] for key in QUANTILE_KEYS]
    return {"rates": rates.reshape(-1), "valid": valid, "always_model_7": always_model_7, "quantiles": quantiles,
            "sku": sku, "origin": origin}


def _table(frame, outputs: dict) -> dict:
    table = evaluation.build_table(frame, {"model": outputs["rates"]})
    for window in EVAL_WINDOWS:
        table[window]["usable"] = table[window]["usable"] & outputs["valid"]
    return table


def _pool(parts: list) -> dict:
    return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}


def _pool_tables(tables: list) -> dict:
    return {window: _pool([table[window] for table in tables]) for window in tables[0]}


def _groups(table: dict, window: int) -> dict:
    sparse = table[window]["mean_28"] < SPARSE_RATE * window
    shifted = evaluation.shift_groups(table, window)
    return {"all": np.ones(len(sparse), dtype=bool), **shifted, "sparse": sparse, "sparse_shifted": sparse & shifted["shifted"],
            "dense": ~sparse}


def accuracy(table: dict, quantiles: dict, always_model_7: np.ndarray) -> dict:
    report = evaluation.report(table, ("mean_28", "model"), lambda window: _groups(table, window))
    result = {"report": report, "gain": evaluation.gain_table(report, "model"), "coverage": {}}
    for window in EVAL_WINDOWS:
        data, matrix = table[window], quantiles[window]
        use = data["usable"] & (data["model"] >= 3.0) & ~np.isnan(matrix[:, 0])
        actual = data["actual"][use]
        low, high = matrix[use, LEVELS.index(0.1)], matrix[use, LEVELS.index(0.9)]
        result["coverage"][str(window)] = {"windows": int(use.sum()),
                                           "p10_p90": float(((actual >= low) & (actual <= high)).mean()) if use.any() else None}
    use = table[7]["usable"]
    chosen = evaluate._wape(table[7]["model"][use], table[7]["actual"][use])
    always = evaluate._wape(always_model_7[use], table[7]["actual"][use])
    result["chosen_vs_always_model_7"] = {"chosen": chosen, "always_model": always, "loss": chosen - always}
    return result


def replenishment(engine, ds, seed: int, purpose: str) -> dict:
    start, end = worlds.PERIODS[purpose]
    frame = builder.build(ds, seed, stride=business.REVIEW, seed=0, regular=True, first_origin_date=start,
                          last_origin_date=end - timedelta(days=HORIZON - 1), history_cap=HISTORY_CAP)
    outputs = engine_outputs(engine, ds, frame)
    table = evaluation.build_table(frame, {"model": outputs["rates"]})
    mean_28 = frame.X[::HORIZON, _MEAN_28]
    matrix = outputs["quantiles"][14]
    # Windows the service could not forecast fall back to the baseline level, as the backend would show no suggestion for them.
    matrix = np.where(np.isnan(matrix), (np.nan_to_num(mean_28, nan=0.0) * final_evaluation.BUSINESS_HORIZON)[:, None], matrix)
    targets, family = business.policy_targets(
        {"model": table[14]["model"]}, {"model": matrix}, mean_28, frame.X[::HORIZON, _STD_28], None,
        final_evaluation.BUSINESS_HORIZON, final_evaluation.LEVEL_COLUMNS)
    results = business.simulate(ds["oracle_latent_demand"], outputs["sku"], outputs["origin"], targets, first_day=0)
    return {"policies": results, "family": family, "vs_mean_28": business.compare(results, family, "model", "mean_28")}


def judge(nominal: dict, misspecified: dict, fills: dict) -> dict:
    low, high = CRITERIA["coverage_p10_p90"]
    gain = nominal["gain"]["7"]["shifted"]
    sparse = nominal["report"]["7"]["sparse"]["actual"]
    sparse_ok = sparse["model"]["wape"] <= sparse["mean_28"]["wape"]
    shifted_sparse = nominal["report"]["7"]["sparse_shifted"]["actual"]
    coverage = {window: entry["p10_p90"] for window, entry in nominal["coverage"].items()}
    fill = float(np.mean([fills[seed]["vs_mean_28"]["model@P90"]["fill_gain"] for seed in fills]))
    return {
        "1_gain_shifted_7_nominal": {"value": gain, "pass": gain is not None and gain >= CRITERIA["gain_shifted_7_nominal_min"]},
        "1_gain_shifted_7_misspecified": {"value": {seed: item["gain"]["7"]["shifted"] for seed, item in misspecified.items()},
                                          "pass": all((item["gain"]["7"]["shifted"] or 0) > 0 for item in misspecified.values())},
        "2_sparse_not_worse": {"model": sparse["model"]["wape"], "mean_28": sparse["mean_28"]["wape"], "pass": bool(sparse_ok),
                               "sparse_shifted": {"model": shifted_sparse["model"]["wape"], "mean_28": shifted_sparse["mean_28"]["wape"]}},
        "2_total_loss_vs_always_model": {"value": nominal["chosen_vs_always_model_7"]["loss"],
                                         "pass": nominal["chosen_vs_always_model_7"]["loss"] <= CRITERIA["total_wape_loss_max"]},
        "3_coverage_p10_p90": {"value": coverage, "pass": all(value is not None and low <= value <= high for value in coverage.values())},
        "4_fill_gain_p90": {"value": fill, "pass": fill >= CRITERIA["fill_gain_min"]},
    }


def _evaluate(root: Path, model_dir: Path, plan: list, nominal_count: int, out: Path, name: str) -> dict:
    from abcml.training import data

    engine = v2_api.load_engine(model_dir)
    tables, outputs, per_world, fills = {}, {}, {}, {}
    for seed, purpose in plan:
        ds = worlds.load_world(root, seed, purpose)
        frame = data.frame_for(root, seed, purpose, HISTORY_CAP)
        outputs[seed] = engine_outputs(engine, ds, frame)
        tables[seed] = _table(frame, outputs[seed])
        per_world[seed] = accuracy(tables[seed], outputs[seed]["quantiles"], outputs[seed]["always_model_7"])
        fills[seed] = replenishment(engine, ds, seed, purpose)
        print(f"{name} world {seed}: gain7 shifted {per_world[seed]['gain']['7']['shifted']}", flush=True)
    nominal_seeds = [seed for seed, _ in plan[:nominal_count]]
    other_seeds = [seed for seed, _ in plan[nominal_count:]]
    pooled_quantiles = {window: np.concatenate([outputs[seed]["quantiles"][window] for seed in nominal_seeds]) for window in (7, 14, 28)}
    nominal = accuracy(_pool_tables([tables[seed] for seed in nominal_seeds]), pooled_quantiles,
                       np.concatenate([outputs[seed]["always_model_7"] for seed in nominal_seeds]))
    judgement = judge(nominal, {seed: per_world[seed] for seed in other_seeds}, {seed: fills[seed] for seed in nominal_seeds})
    payload = {"criteria": CRITERIA, "judgement": judgement, "nominal": nominal,
               "per_world": {str(seed): item for seed, item in per_world.items()}, "replenishment": {str(k): v for k, v in fills.items()}}
    experiments._write(out / f"{name}-report.json", payload)
    return judgement


def dry_run(root: Path, model_dir: Path, out: Path) -> dict:
    """The same pipeline on development worlds (validation as nominal, the weaker and stronger stress worlds as mis-specified),
    sim-v3 and sim-v4 alike."""
    plan = [(seed, worlds.VALIDATION) for seed in worlds.deploy_seeds(worlds.VALIDATION)]
    plan += [(seed, worlds.STRESS) for seed in worlds.ROLE_SEEDS[worlds.STRESS][:2] + worlds.ROLE_SEEDS_V4[worlds.STRESS][:2]]
    return _evaluate(root, model_dir, plan, len(worlds.deploy_seeds(worlds.VALIDATION)), out, "integration-dry-run")


def run(root: Path, model_dir: Path, out: Path) -> dict:
    """Evaluate the frozen deployment model once on the integration worlds. Refuses a second run."""
    out.mkdir(parents=True, exist_ok=True)
    access = out / ACCESS_FILE
    if access.exists():
        raise PermissionError(f"the integration worlds were already used ({access})")
    access.write_text(json.dumps({
        "time": datetime.now(timezone.utc).isoformat(), "worlds": list(worlds.ROLE_SEEDS[worlds.INTEGRATION]),
        "model": str(model_dir), "model_sha256": final_evaluation.checksum(model_dir / "model.txt"),
        "serving": json.loads((model_dir / "serving.json").read_text(encoding="utf-8")),
    }, indent=2), encoding="utf-8")
    plan = [(seed, worlds.INTEGRATION) for seed in worlds.ROLE_SEEDS[worlds.INTEGRATION]]
    with worlds.integration_access():
        return _evaluate(root, model_dir, plan, 4, out, "integration")
