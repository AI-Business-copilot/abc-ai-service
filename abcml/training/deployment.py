"""Choices for the deployed model: visible history length, feature subset and unknown categories.

Only validation and stress worlds are used; the locked worlds stay closed.
"""

import json
from pathlib import Path

import numpy as np

from abcml.features import schema
from abcml.training import baselines, data, evaluate, experiments, train, worlds

STORE_CATEGORY_FEATURES = ("category_id", "sector_id")
DROPPED_FEATURES = STORE_CATEGORY_FEATURES
# The year-ago group is kept: with the full window it lowered the 28-day WAPE on validation and stress from 28.9% to 28.3%
# (2026-12-21). A shop with less than a year of history leaves it empty, as the model saw for young series in training.
# The group season features are left out (2026-12-22): the best set (group_recent) missed the criteria registered in
# docs/roadmap.md, the backend sends no group totals, and a model trained with them would see zeros when serving.
DROPPED_GROUPS = ("group_season",)
CAPS = (60, 120, schema.HISTORY_DAYS)


def deploy_columns() -> list:
    """Schema columns of the deployment model: no store categories (the real tree differs)."""
    dropped = set(DROPPED_FEATURES) | {name for group in DROPPED_GROUPS for name in schema.FEATURE_GROUPS[group]}
    return [index for index, name in enumerate(schema.FEATURE_NAMES) if name not in dropped]


def _cap(value: int) -> int | None:
    return None if value == schema.HISTORY_DAYS else value


def history_cap_experiment(root: Path, run: Path) -> dict:
    """Train with the history the backend could send and measure the loss against full history."""
    params, variant = experiments.tuned_params(run), train.VARIANTS["V4"]
    results = {}
    configs = {"all_features": None, "deploy": deploy_columns()}
    for cap in CAPS:
        train_arrays = data.training_arrays(data.assemble(root, worlds.TRAIN, history_cap=_cap(cap)))
        frames = {"validation-%d" % seed: (data.frame_for(root, seed, worlds.VALIDATION, _cap(cap)), worlds.VALIDATION, seed)
                  for seed in worlds.ROLE_SEEDS[worlds.VALIDATION]}
        frames |= {"stress-%d" % seed: (data.frame_for(root, seed, worlds.STRESS, _cap(cap)), worlds.STRESS, seed)
                   for seed in worlds.ROLE_SEEDS[worlds.STRESS]}
        valid_arrays = data.training_arrays(frames["validation-201"][0])
        for label, columns in configs.items():
            booster, _ = train.fit(variant, params, train_arrays, valid_arrays, rounds=experiments.ROUNDS,
                                   early_stopping=experiments.PATIENCE, columns=columns)
            entry = {}
            for name, (frame, purpose, seed) in frames.items():
                rates = train.predict_rates(booster, variant, frame.X, frame.baseline, columns)
                _, rep = experiments.score_frame(frame, {seed: worlds.load_world(root, seed, purpose)}, {"model": rates})
                entry[name] = experiments.summarize(rep, "model")
            results[f"cap{cap}-{label}"] = entry
            shifted = np.mean([item["actual"]["7"]["shifted"] for item in entry.values()])
            stable = np.mean([item["actual"]["7"]["stable"] for item in entry.values()])
            print(f"cap {cap} {label}: shifted {shifted:.3f} stable {stable:.3f}", flush=True)
    experiments._write(run / "experiment-deploy-cap.json", results)
    return results


def unknown_category_experiment(root: Path, run: Path, predictor) -> dict:
    """Model A with every store category replaced by 'unknown' versus its normal inputs."""
    index = {name: position for position, name in enumerate(schema.FEATURE_NAMES)}
    results = {}
    for seed in worlds.ROLE_SEEDS[worlds.VALIDATION]:
        frame = data.frame_for(root, seed, worlds.VALIDATION)
        datasets = {seed: worlds.load_world(root, seed, worlds.VALIDATION)}
        masked = frame.X.copy()
        masked[:, index["category_id"]] = schema.UNKNOWN_CATEGORY
        masked[:, index["sector_id"]] = schema.UNKNOWN_SECTOR
        rates = {"normal": predictor.rates(frame.X, frame.baseline), "unknown_category": predictor.rates(masked, frame.baseline)}
        _, rep = experiments.score_frame(frame, datasets, rates)
        results[str(seed)] = {name: experiments.summarize(rep, name) for name in rates}
    experiments._write(run / "experiment-unknown-category.json", results)
    return results


DEPLOY_CAP = schema.HISTORY_DAYS  # the backend sends up to the model's full window (60 days until 2026-12-21)
DEPLOY_ROUNDS = 3000
DEPLOY_PATIENCE = 100
DEPLOY_VARIANT = "V4-deploy-price"
# Trained, stopped and calibrated on sim-v3 and sim-v4 worlds together (2026-12-21): with list price features this lowered the
# 28-day WAPE in all 12 validation and stress worlds of both kinds against sim-v3 training without them.


def train_deploy(root: Path, run: Path, out: Path) -> dict:
    """Train, calibrate and package the deployment model (visible history of DEPLOY_CAP days, reduced features)."""
    from abcml.model import artifact
    from abcml.model.calibration import WINDOWS, Calibration
    from abcml.model.predictor import Predictor
    from abcml.training import pipeline

    info = json.loads((run / "train.json").read_text(encoding="utf-8"))
    params = info["variants"]["V4"]["params"]
    variant, columns = train.VARIANTS["V4"], deploy_columns()
    seeds = {role: worlds.deploy_seeds(role) for role in (worlds.TRAIN, worlds.VALIDATION, worlds.CALIBRATION)}
    train_arrays = data.training_arrays(data.assemble(root, worlds.TRAIN, seeds[worlds.TRAIN], _cap(DEPLOY_CAP)))
    validation = data.assemble(root, worlds.VALIDATION, seeds[worlds.VALIDATION], _cap(DEPLOY_CAP))
    booster, _ = train.fit(variant, params, train_arrays, data.training_arrays(validation), rounds=DEPLOY_ROUNDS,
                           early_stopping=DEPLOY_PATIENCE, columns=columns)
    predictor = Predictor(booster, offset=True, columns=columns)

    calibration_frame = data.assemble(root, worlds.CALIBRATION, seeds[worlds.CALIBRATION], _cap(DEPLOY_CAP))
    table = evaluate.window_table(calibration_frame, predictor.rates(calibration_frame.X, calibration_frame.baseline))
    usable = {window: table[window]["usable"] for window in WINDOWS}
    calibration = Calibration.fit({w: table[w]["model"][usable[w]] for w in WINDOWS},
                                  {w: table[w]["actual"][usable[w]] for w in WINDOWS},
                                  {w: table[w]["eventful"][usable[w]] for w in WINDOWS})
    rates = predictor.rates(validation.X, validation.baseline)
    coverage = pipeline.coverage_report(calibration, evaluate.window_table(validation, rates))
    datasets = {seed: worlds.load_world(root, seed, worlds.VALIDATION) for seed in seeds[worlds.VALIDATION]}
    _, rep = experiments.score_frame(validation, datasets, {"model": rates})
    summary = experiments.summarize(rep, "model")
    extra = {"deployment": {"history_cap": DEPLOY_CAP, "dropped_features": list(DROPPED_FEATURES),
                            "dropped_groups": list(DROPPED_GROUPS)},
             "worlds": {role: list(value) for role, value in seeds.items()}, "validation_summary": summary, "coverage_validation": coverage, "best_iteration": booster.best_iteration}
    artifact.save(out, booster, calibration, variant=DEPLOY_VARIANT, offset=True,
                  params=params | {"learning_rate": 0.03}, columns=columns, extra=extra)
    reloaded = artifact.load(out)
    rows = np.random.default_rng(0).choice(len(validation), size=5000, replace=False)
    if not np.array_equal(reloaded.rates(validation.X[rows], validation.baseline[rows]),
                          predictor.rates(validation.X[rows], validation.baseline[rows])):
        raise RuntimeError("reloaded artifact does not reproduce the predictions")
    return {"artifact": str(out), "gain_7_shifted": summary["actual"]["7"]["shifted"], "gain_7_stable": summary["actual"]["7"]["stable"]}


SEASON_PHASES = (("strong_start", 1.10, np.inf), ("start", 1.05, 1.10), ("stable", 0.95, 1.05), ("end", 0.90, 0.95),
                 ("strong_end", -np.inf, 0.90))
GROUP_SEASON = schema.FEATURE_GROUPS["group_season"]
# Feature sets compared for the group season (2026-12-22): none, the group's year-ago ratio with event days kept or left out,
# and with this past week of the group on top.
SEASON_VARIANTS = {
    "none": GROUP_SEASON,
    "group": ("group_lag364_ratio_noevent", "group_recent_ratio"),
    "group_noevent": ("group_lag364_ratio", "group_recent_ratio"),
    "group_recent": ("group_lag364_ratio_noevent",),
}


def season_phase(table: dict, datasets: dict, window: int) -> np.ndarray:
    """Season phase of every (series, origin) window: the simulator's season multiplier over the window against the 28 days
    before the origin (the same split as tools/season_evaluation.py)."""
    data = table[window]
    ratio = np.empty(len(data["sku"]))
    for world in np.unique(data["world"]):
        rows = np.flatnonzero(data["world"] == world)
        season = datasets[int(world)]["oracle_season"]
        sku, origin = data["sku"][rows], data["origin"][rows]
        ahead = np.stack([season[sku, origin + step] for step in range(window)], axis=1).mean(axis=1)
        before = np.stack([season[sku, origin - step] for step in range(1, 29)], axis=1).mean(axis=1)
        ratio[rows] = ahead / before
    labels = np.empty(len(ratio), dtype=object)
    for name, low, high in SEASON_PHASES:
        labels[(ratio >= low) & (ratio < high)] = name
    return labels


def season_report(table: dict, datasets: dict) -> dict:
    """WAPE and bias of the model by season phase and window, on windows that ran out of stock on no day."""
    result = {}
    for window in (7, 14, 28):
        data, phases = table[window], season_phase(table, datasets, window)
        result[str(window)] = {}
        for name, _, _ in SEASON_PHASES + (("all", None, None),):
            use = data["usable"] & ((phases == name) if name != "all" else True)
            actual, model = data["actual"][use], data["model"][use]
            result[str(window)][name] = {"windows": int(use.sum()), "wape": evaluate._wape(model, actual), "bias": evaluate._bias(model, actual)}
    return result


def season_feature_experiment(root: Path, run: Path) -> dict:
    """Train the deployment setup once per group season feature set and compare them on validation and stress worlds."""
    params, variant = experiments.tuned_params(run), train.VARIANTS["V4"]
    seeds = {role: worlds.deploy_seeds(role) for role in (worlds.TRAIN, worlds.VALIDATION, worlds.STRESS)}
    train_arrays = data.training_arrays(data.assemble(root, worlds.TRAIN, seeds[worlds.TRAIN], _cap(DEPLOY_CAP)))
    validation = data.assemble(root, worlds.VALIDATION, seeds[worlds.VALIDATION], _cap(DEPLOY_CAP))
    valid_arrays = data.training_arrays(validation)
    frames = {role: {seed: data.frame_for(root, seed, role, _cap(DEPLOY_CAP)) for seed in seeds[role]}
              for role in (worlds.VALIDATION, worlds.STRESS)}
    datasets = {seed: worlds.load_world(root, seed, role) for role in frames for seed in frames[role]}
    results = {}
    for name, dropped in SEASON_VARIANTS.items():
        path = run / f"experiment-season-features-{name}.json"
        if path.exists():  # one file per feature set, so an interrupted run resumes
            results[name] = json.loads(path.read_text(encoding="utf-8"))
            continue
        columns = [index for index, feature in enumerate(schema.FEATURE_NAMES)
                   if feature not in STORE_CATEGORY_FEATURES and feature not in dropped]
        booster, _ = train.fit(variant, params, train_arrays, valid_arrays, rounds=experiments.ROUNDS,
                               early_stopping=experiments.PATIENCE, columns=columns)
        entry = {"best_iteration": booster.best_iteration, "worlds": {}}
        for role, by_seed in frames.items():
            tables = []
            for seed, frame in by_seed.items():
                rates = train.predict_rates(booster, variant, frame.X, frame.baseline, columns)
                _, rep = experiments.score_frame(frame, {seed: datasets[seed]}, {"model": rates})
                entry["worlds"][str(seed)] = experiments.summarize(rep, "model")
                tables.append(evaluate.window_table(frame, rates))
            pooled = {window: {key: np.concatenate([table[window][key] for table in tables]) for key in tables[0][window]}
                      for window in tables[0]}
            entry[f"season_{role}"] = season_report(pooled, datasets)
        results[name] = entry
        nominal = entry[f"season_{worlds.VALIDATION}"]["7"]
        print(f"{name}: 7-day bias strong_start {nominal['strong_start']['bias']:+.3f} end {nominal['end']['bias']:+.3f} "
              f"strong_end {nominal['strong_end']['bias']:+.3f} wape all {nominal['all']['wape']:.4f}", flush=True)
        experiments._write(path, entry)
    return results
