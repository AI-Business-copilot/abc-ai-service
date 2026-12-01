"""Censoring-aware training (EM for right-censored Poisson demand) and its acceptance gate."""

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

from abcml.features import schema
from abcml.training import censoring, data, evaluate, explain, pipeline, train, worlds

ROUNDS = 3
LEARNING_RATE = 0.05
MAX_TREES = 1500
PATIENCE = 50
GATE_TET_ERROR = 0.10  # largest relative error of the Tet curve against the true expected demand
GATE_BIAS = 0.03  # |sum predicted / sum expected - 1| on all live rows
GATE_OBSERVED_WAPE = 0.03  # allowed worsening of observed-sales WAPE (7-day windows, all groups)
_TET = schema.FEATURE_NAMES.index("event_offset_tet")


def live_arrays(frame) -> tuple:
    """(X, observed sales, baseline, out-of-stock flag) of every day that was open and listed."""
    live = frame.meta["target_listed"] & frame.meta["target_open"]
    return frame.X[live], frame.y[live], frame.baseline[live], frame.meta["target_stockout"][live]


def diagnostics(variant, booster, frame) -> dict:
    """Observed-data score plus oracle checks (true expected demand) of one model on the validation worlds."""
    rates = train.predict_rates(booster, variant, frame.X, frame.baseline)
    live = frame.meta["target_listed"] & frame.meta["target_open"]
    truth = frame.eval_only["oracle_rate"]
    tet = frame.X[:, _TET]
    pre = live & (tet >= -10) & (tet <= -1)
    scores = pipeline.scores_from_rates(frame, rates)
    curves = explain.effect_curves(frame, rates)
    wape = scores["windows"]["7"]["all"]
    return {
        "censored_nll": censoring.censored_poisson_nll(frame.y[live], rates[live], frame.meta["target_stockout"][live]),
        "deviance_uncensored": scores["deviance"],
        "bias_vs_expected": float(rates[live].sum() / truth[live].sum() - 1),
        "tet_pre10_vs_expected": float(rates[pre].sum() / truth[pre].sum()),
        "wape7_observed": wape["actual"]["model"]["wape"], "wape7_expected": wape["expected"]["model"]["wape"],
        "gain_7_shifted_observed": scores["gain_7_shifted"],
        "gain_7_shifted_expected": evaluate.gain(scores["windows"], 7, "shifted", "expected"),
        "wape7_shifted_expected": scores["windows"]["7"]["shifted"]["expected"]["model"]["wape"],
        "curves": {name: {"correlation": curve["correlation"], "max_relative_error": curve["max_relative_error"]}
                   for name, curve in curves.items()},
    }


def passes_gate(entry: dict, reference: dict) -> dict:
    checks = {
        "tet_curve_error": entry["curves"]["event_tet"]["max_relative_error"] <= GATE_TET_ERROR,
        "bias_vs_expected": abs(entry["bias_vs_expected"]) <= GATE_BIAS,
        "observed_wape": entry["wape7_observed"] <= reference["wape7_observed"] * (1 + GATE_OBSERVED_WAPE),
    }
    return {"checks": checks, "passes": all(checks.values())}


GATE_INSAMPLE_GAIN = 0.03  # absolute improvement of the in-sample pre-Tet ratio over round 0


def in_sample_pre_tet(root: Path, variant, booster) -> dict:
    """Predicted over true expected demand 1-10 days before Tet on each training world.

    The training worlds are the data the model was fitted to, so a shortfall here is censoring and regularisation,
    not a difference between worlds (which is what the validation ratio mixes in).
    """
    ratios = {}
    for seed in worlds.ROLE_SEEDS[worlds.TRAIN]:
        frame = data.frame_for(root, seed, worlds.TRAIN)
        live = frame.meta["target_listed"] & frame.meta["target_open"]
        tet = frame.X[:, _TET]
        rows = live & (tet >= -10) & (tet <= -1)
        rates = train.predict_rates(booster, variant, frame.X[rows], frame.baseline[rows])
        ratios[str(seed)] = float(rates.sum() / frame.eval_only["oracle_rate"][rows].sum())
    return {"by_world": ratios, "mean": float(np.mean(list(ratios.values())))}


def finalize_gate(root: Path, run_dir: Path) -> dict:
    """Judge the best EM round with the registered gate and with the revised gate (see docs/roadmap.md, 4.3a)."""
    info = json.loads((run_dir / "censoring.json").read_text(encoding="utf-8"))
    variant = train.VARIANTS["V4"]
    best = info["best_round"]
    number = int(best.split("_")[1])
    reference = info["rounds"]["round_0"]
    entry = info["rounds"][best]
    first = in_sample_pre_tet(root, variant, lgb.Booster(model_file=str(run_dir / "final-V4" / "model.txt")))
    second = in_sample_pre_tet(root, variant, lgb.Booster(model_file=str(run_dir / f"censored-r{number}" / "model.txt")))
    checks = {
        "bias_vs_expected": abs(entry["bias_vs_expected"]) <= GATE_BIAS,
        "observed_wape": entry["wape7_observed"] <= reference["wape7_observed"] * (1 + GATE_OBSERVED_WAPE),
        "in_sample_pre_tet_improves": second["mean"] - first["mean"] >= GATE_INSAMPLE_GAIN,
        "validation_pre_tet_not_worse": entry["tet_pre10_vs_expected"] >= reference["tet_pre10_vs_expected"],
    }
    payload = {"best_round": best, "registered_gate": info["gate"], "in_sample_round_0": first, "in_sample_best": second,
               "revised_checks": checks, "revised_passes": all(checks.values())}
    pipeline._write(run_dir / "censoring-gate.json", payload)
    return payload


def package_best(root: Path, run_dir: Path, out: Path) -> dict:
    """Calibrate the best EM round on the calibration worlds and write it as a model artifact."""
    from abcml.model import artifact
    from abcml.model.calibration import WINDOWS, Calibration
    from abcml.model.predictor import Predictor

    info = json.loads((run_dir / "censoring.json").read_text(encoding="utf-8"))
    best = info["best_round"]
    booster = lgb.Booster(model_file=str(run_dir / f"censored-r{int(best.split('_')[1])}" / "model.txt"))
    predictor = Predictor(booster, offset=True)
    frame = data.assemble(root, worlds.CALIBRATION)
    table = evaluate.window_table(frame, predictor.rates(frame.X, frame.baseline))
    usable = {window: table[window]["usable"] for window in WINDOWS}
    calibration = Calibration.fit({w: table[w]["model"][usable[w]] for w in WINDOWS},
                                  {w: table[w]["actual"][usable[w]] for w in WINDOWS},
                                  {w: table[w]["eventful"][usable[w]] for w in WINDOWS})
    validation = data.assemble(root, worlds.VALIDATION)
    coverage = pipeline.coverage_report(calibration, evaluate.window_table(validation, predictor.rates(validation.X, validation.baseline)))
    params = json.loads((run_dir / "train.json").read_text(encoding="utf-8"))["variants"]["V4"]["params"] | {"learning_rate": LEARNING_RATE}
    extra = {"censoring_aware": True, "em_round": best, "em_diagnostics": info["rounds"][best],
             "reference_round_0": info["rounds"]["round_0"], "coverage_validation": coverage,
             "worlds": {role: list(seeds) for role, seeds in worlds.ROLE_SEEDS.items() if role != worlds.TEST}}
    artifact.save(out, booster, calibration, variant="V4-censored", offset=True, params=params, extra=extra)
    loaded = artifact.load(out)
    rows = np.random.default_rng(0).choice(len(validation), size=5000, replace=False)
    identical = bool(np.array_equal(loaded.rates(validation.X[rows], validation.baseline[rows]),
                                    predictor.rates(validation.X[rows], validation.baseline[rows])))
    if not identical:
        raise RuntimeError("reloaded artifact does not reproduce the predictions")
    return {"artifact": str(out), "round": best, "reload_identical": identical}


def run(root: Path, run_dir: Path, rounds: int = ROUNDS) -> dict:
    """Round 0 is the existing model; each later round refits on labels imputed from the previous one."""
    info = json.loads((run_dir / "train.json").read_text(encoding="utf-8"))
    variant = train.VARIANTS["V4"]
    params = info["variants"]["V4"]["params"] | {"learning_rate": LEARNING_RATE}
    train_frame = data.assemble(root, worlds.TRAIN)
    x, y, baseline, flag = live_arrays(train_frame)
    del train_frame
    validation_frame = data.assemble(root, worlds.VALIDATION)
    valid = live_arrays(validation_frame)
    booster = lgb.Booster(model_file=str(run_dir / "final-V4" / "model.txt"))
    results = {"round_0": diagnostics(variant, booster, validation_frame)}
    print("round 0", json.dumps({k: v for k, v in results["round_0"].items() if k != "curves"}), flush=True)
    for step in range(1, rounds + 1):
        started = time.time()
        mu = train.predict_rates(booster, variant, x, baseline)
        labels = censoring.imputed_labels(y, mu, flag)
        booster, _ = train.fit_censored(variant, params, (x, labels, baseline), valid, rounds=MAX_TREES, early_stopping=PATIENCE)
        folder = run_dir / f"censored-r{step}"
        folder.mkdir(parents=True)
        booster.save_model(str(folder / "model.txt"))
        entry = diagnostics(variant, booster, validation_frame)
        entry |= {"best_iteration": booster.best_iteration, "seconds": round(time.time() - started, 1),
                  "imputed_mean_ratio": float(labels[flag].sum() / max(y[flag].sum(), 1))}
        results[f"round_{step}"] = entry
        print(f"round {step}", json.dumps({k: v for k, v in entry.items() if k != "curves"}), flush=True)
    best = min((name for name in results if name != "round_0"), key=lambda name: results[name]["censored_nll"])
    gate = passes_gate(results[best], results["round_0"])
    payload = {"best_round": best, "gate": gate, "rounds": results,
               "thresholds": {"tet_error": GATE_TET_ERROR, "bias": GATE_BIAS, "observed_wape": GATE_OBSERVED_WAPE}}
    pipeline._write(run_dir / "censoring.json", payload)
    return payload
