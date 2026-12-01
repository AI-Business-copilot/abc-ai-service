"""Final comparison of candidates on a group of worlds, and the one-shot run on the locked test worlds."""

import hashlib
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from abcml.features import builder, schema
from abcml.model.calibration import LEVELS
from abcml.training import baselines, business, data, evaluate, evaluation, experiments, worlds

HORIZON = schema.HORIZON
ACCESS_FILE = "test-access.json"
BUSINESS_HORIZON = business.LEAD + business.REVIEW
_STD_28 = schema.FEATURE_NAMES.index("std_28")
_MEAN_28 = schema.FEATURE_NAMES.index("mean_28")
LEVEL_COLUMNS = {level: position for position, level in enumerate(LEVELS)}


def _slices(table: dict, frame, window: int) -> dict:
    contexts = evaluation.context_masks(frame, window)
    series = evaluation.series_masks(frame, window)
    return {**contexts, **evaluation.shift_groups(table, window), **series}


def evaluate_group(root: Path, purpose: str, seeds: tuple, candidates: dict, rule: baselines.CalendarRule,
                   v1_dir: Path | None = None, v1_sample: int = 6000) -> dict:
    """Accuracy, intervals and the replenishment replay of every candidate on the given worlds."""
    frames = [data.frame_for(root, seed, purpose) for seed in seeds]
    frame = frames[0] if len(frames) == 1 else builder.concatenate(frames)
    del frames
    datasets = {seed: worlds.load_world(root, seed, purpose) for seed in seeds}
    rates = {name: predictor.rates(frame.X, frame.baseline) for name, predictor in candidates.items()}
    history = baselines.window_forecasts(frame, datasets)
    rates["calendar_rule"] = rule.rates(frame.X, frame.baseline)
    extra = {}
    mask = None
    if v1_dir is not None:
        extra, mask = evaluation.v1_forecasts(frame, datasets, v1_dir, sample=v1_sample)
    table = evaluation.build_table(frame, rates, {w: history[w] | extra.get(w, {}) for w in history})
    methods = ("mean_28", "baseline_only", "ses", "croston_sba", "seasonal_naive_7", "calendar_rule", *candidates)
    result = {"worlds": list(seeds), "windows": int(len(frame) // HORIZON), "methods": list(methods)}

    def all_and_shift(window):
        return {"all": np.ones(len(table[window]["usable"]), dtype=bool), **evaluation.shift_groups(table, window)}

    result["overall"] = evaluation.report(table, methods, all_and_shift)
    result["slices"] = evaluation.report(table, methods, lambda window: _slices(table, frame, window))
    result["intervals"] = {}
    for name, predictor in candidates.items():
        def groups(window, name=name):
            base = {"all": np.ones(len(table[window]["usable"]), dtype=bool), "high_volume": table[window][name] >= 3.0}
            return base | {key: value for key, value in evaluation.context_masks(frame, window).items()}

        result["intervals"][name] = evaluation.interval_report(predictor.calibration, table, name, groups)
    if mask is not None:
        subset = ("mean_28", "ses", "croston_sba", "calendar_rule", *candidates, "v1_service", "v1_lightgbm")
        result["v1_subset"] = evaluation.report(
            table, subset, lambda window: {"all": mask & np.ones(len(mask), dtype=bool),
                                           **{k: v & mask for k, v in evaluation.shift_groups(table, window).items()},
                                           **{k: v & mask for k, v in evaluation.context_masks(frame, window).items()
                                              if k in ("plain", "promo_light", "promo_deep", "tet_pre", "gift", "shopping")}})
        result["v1_sample_windows"] = int(mask.sum())
    return result


def replenishment(root: Path, purpose: str, seeds: tuple, candidates: dict, rule: baselines.CalendarRule) -> dict:
    """Replay the order-up-to policy on regular weekly reviews of each world and compare at equal inventory."""
    start, end = worlds.PERIODS[purpose]
    per_world = {}
    for seed in seeds:
        ds = worlds.load_world(root, seed, purpose)
        frame = builder.build(ds, seed, stride=business.REVIEW, seed=0, regular=True, first_origin_date=start,
                              last_origin_date=end - timedelta(days=HORIZON - 1))
        rates = {name: predictor.rates(frame.X, frame.baseline) for name, predictor in candidates.items()}
        rates["calendar_rule"] = rule.rates(frame.X, frame.baseline)
        table = evaluation.build_table(frame, rates)
        count = len(frame) // HORIZON
        sku = frame.meta["sku_index"].reshape(count, -1)[:, 0]
        origin = frame.meta["origin_index"].reshape(count, -1)[:, 0]
        quantiles = {name: predictor.calibration.quantiles(14, table[14][name], table[14]["eventful"])
                     for name, predictor in candidates.items()}
        targets, family = business.policy_targets(
            {name: table[14][name] for name in candidates}, quantiles, frame.X[::HORIZON, _MEAN_28],
            frame.X[::HORIZON, _STD_28], table[14]["calendar_rule"], BUSINESS_HORIZON, LEVEL_COLUMNS)
        results = business.simulate(ds["oracle_latent_demand"], sku, origin, targets, first_day=0)
        comparisons = {name: business.compare(results, family, name, "mean_28") for name in candidates}
        comparisons["calendar_rule_vs_mean_28"] = business.compare(results, family, "calendar_rule", "mean_28")
        per_world[str(seed)] = {"policies": results, "family": family, "vs_mean_28": comparisons}
    return per_world


def checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_test(root: Path, run: Path, out: Path, candidates: dict, candidate_dirs: dict, rule, v1_dir: Path,
             force_reason: str | None = None) -> dict:
    """Evaluate the frozen candidates on the locked test worlds. Refuses a second run unless a reason is given."""
    out.mkdir(parents=True, exist_ok=True)
    access = out / ACCESS_FILE
    if access.exists() and not force_reason:
        raise PermissionError(f"the test worlds were already used ({access}); a documented reason is required")
    record = {"time": datetime.now(timezone.utc).isoformat(), "worlds": list(worlds.ROLE_SEEDS[worlds.TEST]),
              "candidates": {name: checksum(path / "model.txt") for name, path in candidate_dirs.items()},
              "forced": force_reason}
    access.write_text(json.dumps(record, indent=2), encoding="utf-8")
    nominal = worlds.ROLE_SEEDS[worlds.TEST][:4]
    started = time.time()
    with worlds.test_access():
        payload = {"access": record, "nominal": evaluate_group(root, worlds.TEST, nominal, candidates, rule, v1_dir)}
        payload["nominal_replenishment"] = replenishment(root, worlds.TEST, nominal, candidates, rule)
        for seed in worlds.ROLE_SEEDS[worlds.TEST][4:]:
            payload[f"misspecified_{seed}"] = evaluate_group(root, worlds.TEST, (seed,), candidates, rule)
            payload[f"misspecified_{seed}_config"] = worlds.world_config(seed).to_dict()
    payload["seconds"] = round(time.time() - started, 1)
    experiments._write(out / "test-report.json", payload)
    return payload
