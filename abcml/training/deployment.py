"""Choices for the deployed model: visible history length, feature subset and unknown categories.

Only validation and stress worlds are used; the locked worlds stay closed.
"""

import json
from pathlib import Path

import numpy as np

from abcml.features import schema
from abcml.training import baselines, data, evaluate, experiments, train, worlds

DROPPED_FEATURES = ("category_id", "sector_id")
# The year-ago group is kept: with the full window it lowered the 28-day WAPE on validation and stress from 28.9% to 28.3%
# (2026-12-21). A shop with less than a year of history leaves it empty, as the model saw for young series in training.
DROPPED_GROUPS = ()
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
DEPLOY_VARIANT = "V4-deploy-yearly"


def train_deploy(root: Path, run: Path, out: Path) -> dict:
    """Train, calibrate and package the deployment model (visible history of DEPLOY_CAP days, reduced features)."""
    from abcml.model import artifact
    from abcml.model.calibration import WINDOWS, Calibration
    from abcml.model.predictor import Predictor
    from abcml.training import pipeline

    info = json.loads((run / "train.json").read_text(encoding="utf-8"))
    params = info["variants"]["V4"]["params"]
    variant, columns = train.VARIANTS["V4"], deploy_columns()
    train_arrays = data.training_arrays(data.assemble(root, worlds.TRAIN, history_cap=_cap(DEPLOY_CAP)))
    validation = data.assemble(root, worlds.VALIDATION, history_cap=_cap(DEPLOY_CAP))
    booster, _ = train.fit(variant, params, train_arrays, data.training_arrays(validation), rounds=DEPLOY_ROUNDS,
                           early_stopping=DEPLOY_PATIENCE, columns=columns)
    predictor = Predictor(booster, offset=True, columns=columns)

    calibration_frame = data.assemble(root, worlds.CALIBRATION, history_cap=_cap(DEPLOY_CAP))
    table = evaluate.window_table(calibration_frame, predictor.rates(calibration_frame.X, calibration_frame.baseline))
    usable = {window: table[window]["usable"] for window in WINDOWS}
    calibration = Calibration.fit({w: table[w]["model"][usable[w]] for w in WINDOWS},
                                  {w: table[w]["actual"][usable[w]] for w in WINDOWS},
                                  {w: table[w]["eventful"][usable[w]] for w in WINDOWS})
    rates = predictor.rates(validation.X, validation.baseline)
    coverage = pipeline.coverage_report(calibration, evaluate.window_table(validation, rates))
    datasets = {seed: worlds.load_world(root, seed, worlds.VALIDATION) for seed in worlds.ROLE_SEEDS[worlds.VALIDATION]}
    _, rep = experiments.score_frame(validation, datasets, {"model": rates})
    summary = experiments.summarize(rep, "model")
    extra = {"deployment": {"history_cap": DEPLOY_CAP, "dropped_features": list(DROPPED_FEATURES),
                            "dropped_groups": list(DROPPED_GROUPS)},
             "validation_summary": summary, "coverage_validation": coverage, "best_iteration": booster.best_iteration}
    artifact.save(out, booster, calibration, variant=DEPLOY_VARIANT, offset=True,
                  params=params | {"learning_rate": 0.03}, columns=columns, extra=extra)
    reloaded = artifact.load(out)
    rows = np.random.default_rng(0).choice(len(validation), size=5000, replace=False)
    if not np.array_equal(reloaded.rates(validation.X[rows], validation.baseline[rows]),
                          predictor.rates(validation.X[rows], validation.baseline[rows])):
        raise RuntimeError("reloaded artifact does not reproduce the predictions")
    return {"artifact": str(out), "gain_7_shifted": summary["actual"]["7"]["shifted"], "gain_7_stable": summary["actual"]["7"]["stable"]}
