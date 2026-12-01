"""Stages of the training pipeline. Each stage writes into a run directory and never overwrites files."""

import json
import time
from pathlib import Path

import numpy as np

from abcml.training import data, evaluate, train, worlds

COMPARE_ROUNDS = 1500


def _write(path: Path, payload: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")


def validation_scores(variant, booster, validation_frame) -> dict:
    """Daily deviance on usable rows and window metrics of one fitted model on the validation worlds."""
    rates = train.predict_rates(booster, variant, validation_frame.X, validation_frame.baseline)
    return scores_from_rates(validation_frame, rates)


def scores_from_rates(frame, rates: np.ndarray) -> dict:
    use = frame.valid
    table = evaluate.window_table(frame, rates)
    report = evaluate.window_report(table)
    return {
        "deviance": evaluate.poisson_deviance(frame.y[use], rates[use]),
        "windows": report,
        "gain_7_shifted": evaluate.gain(report, 7, "shifted"),
        "gain_7_stable": evaluate.gain(report, 7, "stable"),
    }


def compare(root: Path, run: Path, variants: tuple = tuple(train.VARIANTS)) -> dict:
    """Fit every variant with the same fixed parameters and rank by validation deviance."""
    train_frame = data.assemble(root, worlds.TRAIN)
    train_arrays = data.training_arrays(train_frame)
    del train_frame
    validation_frame = data.assemble(root, worlds.VALIDATION)
    valid_arrays = data.training_arrays(validation_frame)
    reference = {}
    results = {}
    for name in variants:
        variant = train.VARIANTS[name]
        started = time.time()
        booster, _ = train.fit(variant, None, train_arrays, valid_arrays, rounds=COMPARE_ROUNDS)
        scores = validation_scores(variant, booster, validation_frame)
        scores |= {"best_iteration": booster.best_iteration, "seconds": round(time.time() - started, 1),
                   "description": variant.description}
        results[name] = scores
        print(f"{name}: deviance {scores['deviance']:.5f} gain7 shifted {scores['gain_7_shifted']:.3f} "
              f"stable {scores['gain_7_stable']:.3f} rounds {booster.best_iteration} ({scores['seconds']}s)", flush=True)
    base_rates = validation_frame.baseline
    use = validation_frame.valid
    reference["baseline_only_deviance"] = evaluate.poisson_deviance(validation_frame.y[use], base_rates[use])
    ranking = sorted(results, key=lambda key: results[key]["deviance"])
    payload = {"ranking": ranking, "variants": results, "reference": reference,
               "train_rows": int(len(train_arrays[1])), "validation_rows": int(len(valid_arrays[1]))}
    _write(run / "compare.json", payload)
    return payload


def tune_variants(root: Path, run: Path, variants: tuple | None, trials: int) -> dict:
    """Tune the given variants, by default the two best of the comparison stage."""
    from abcml.training import tune

    if variants is None:
        variants = tuple(json.loads((run / "compare.json").read_text(encoding="utf-8"))["ranking"][:2])
    train_frame = data.assemble(root, worlds.TRAIN)
    train_arrays = data.training_arrays(train_frame)
    del train_frame
    valid_arrays = data.training_arrays(data.assemble(root, worlds.VALIDATION))
    results = {}
    for name in variants:
        results[name] = tune.tune(train.VARIANTS[name], train_arrays, valid_arrays, trials)
        _write(run / f"tune-{name}.json", results[name])
    return results


FINAL_LEARNING_RATE = 0.03
FINAL_ROUNDS = 3000
FINAL_PATIENCE = 100
TIE_TOLERANCE = 0.002  # relative deviance difference below which variants are treated as equivalent
LOW_VOLUME = 3.0  # predicted units per window below which intervals are dominated by zero counts
PREFERENCE = ("V4", "V1", "V2", "V3")  # tie-break: constrained, baseline-anchored variants first


def choose(results: dict) -> str:
    """Best validation deviance; variants within TIE_TOLERANCE of it are tied and resolved by PREFERENCE."""
    best = min(item["deviance"] for item in results.values())
    tied = [name for name, item in results.items() if item["deviance"] <= best * (1 + TIE_TOLERANCE)]
    return min(tied, key=PREFERENCE.index)


def train_final(root: Path, run: Path) -> dict:
    """Refit every tuned variant on all training worlds with a lower learning rate."""
    tuned = {path.stem[5:]: json.loads(path.read_text(encoding="utf-8")) for path in sorted(run.glob("tune-*.json"))}
    if not tuned:
        raise FileNotFoundError("run the tune stage first")
    train_frame = data.assemble(root, worlds.TRAIN)
    train_arrays = data.training_arrays(train_frame)
    del train_frame
    validation_frame = data.assemble(root, worlds.VALIDATION)
    valid_arrays = data.training_arrays(validation_frame)
    results = {}
    for name, record in tuned.items():
        variant = train.VARIANTS[name]
        params = record["best_params"] | {"learning_rate": FINAL_LEARNING_RATE}
        started = time.time()
        booster, evals = train.fit(variant, params, train_arrays, valid_arrays, rounds=FINAL_ROUNDS,
                                   early_stopping=FINAL_PATIENCE)
        folder = run / f"final-{name}"
        folder.mkdir(parents=True)
        booster.save_model(str(folder / "model.txt"))
        scores = validation_scores(variant, booster, validation_frame)
        scores |= {"params": params, "best_iteration": booster.best_iteration, "seconds": round(time.time() - started, 1)}
        results[name] = scores
        print(f"{name}: deviance {scores['deviance']:.5f} gain7 shifted {scores['gain_7_shifted']:.3f} "
              f"stable {scores['gain_7_stable']:.3f} rounds {booster.best_iteration} ({scores['seconds']}s)", flush=True)
    payload = {"chosen": choose(results), "tolerance": TIE_TOLERANCE, "variants": results}
    _write(run / "train.json", payload)
    return payload


def load_chosen(run: Path) -> tuple:
    """Return (variant, params, Predictor without calibration) of the chosen final model."""
    import lightgbm as lgb

    from abcml.model.predictor import Predictor

    info = json.loads((run / "train.json").read_text(encoding="utf-8"))
    variant = train.VARIANTS[info["chosen"]]
    booster = lgb.Booster(model_file=str(run / f"final-{variant.name}" / "model.txt"))
    return variant, info["variants"][variant.name]["params"], Predictor(booster, offset=variant.offset)


def coverage_report(calibration, table: dict) -> dict:
    """Share of usable windows inside the central intervals, overall and by group.

    Windows with a predicted total below LOW_VOLUME units are mostly zero, where a closed interval over-covers.
    """
    from abcml.model.calibration import LEVELS

    columns = {level: position for position, level in enumerate(LEVELS)}
    report = {"p10_p90": {}, "p05_p95": {}}
    for window, data_ in table.items():
        usable = data_["usable"]
        quantiles = calibration.quantiles(window, data_["model"], data_["eventful"])
        groups = {"all": np.ones_like(usable), "plain": ~data_["eventful"], "eventful": data_["eventful"],
                  "stable": data_["shift"] < 0.10, "shifted": data_["shift"] >= 0.25,
                  "low_volume": data_["model"] < LOW_VOLUME, "high_volume": data_["model"] >= LOW_VOLUME}
        for key, (low, high) in (("p10_p90", (0.10, 0.90)), ("p05_p95", (0.05, 0.95))):
            report[key][str(window)] = {}
            for name, mask in groups.items():
                use = usable & mask
                actual = data_["actual"][use]
                lower, upper = quantiles[use, columns[low]], quantiles[use, columns[high]]
                report[key][str(window)][name] = {
                    "windows": int(use.sum()),
                    "inside": float(np.mean((actual >= lower) & (actual <= upper))) if use.any() else None,
                    "below": float(np.mean(actual < lower)) if use.any() else None,
                    "above": float(np.mean(actual > upper)) if use.any() else None,
                }
    return report


def calibrate(root: Path, run: Path) -> dict:
    """Fit interval tables on the calibration worlds and check coverage on the (unused) validation worlds."""
    from abcml.model.calibration import Calibration, WINDOWS

    variant, _, predictor = load_chosen(run)
    calibration_frame = data.assemble(root, worlds.CALIBRATION)
    table = evaluate.window_table(calibration_frame, predictor.rates(calibration_frame.X, calibration_frame.baseline))
    usable = {window: table[window]["usable"] for window in WINDOWS}
    calibration = Calibration.fit(
        {window: table[window]["model"][usable[window]] for window in WINDOWS},
        {window: table[window]["actual"][usable[window]] for window in WINDOWS},
        {window: table[window]["eventful"][usable[window]] for window in WINDOWS})
    validation_frame = data.assemble(root, worlds.VALIDATION)
    validation_table = evaluate.window_table(validation_frame, predictor.rates(validation_frame.X, validation_frame.baseline))
    report = {"variant": variant.name, "calibration": coverage_report(calibration, table),
              "validation": coverage_report(calibration, validation_table)}
    _write(run / "calibration.json", calibration.to_json())
    _write(run / "coverage.json", report)
    return report


def explain_model(root: Path, run: Path) -> dict:
    """SHAP importance, learned-versus-true effect curves and figures on the validation worlds."""
    from abcml.training import explain

    variant, _, predictor = load_chosen(run)
    frame = data.assemble(root, worlds.VALIDATION)
    rates = predictor.rates(frame.X, frame.baseline)
    importance = explain.shap_importance(predictor.booster, frame)
    curves = explain.effect_curves(frame, rates)
    coverage_path = run / "coverage.json"
    coverage = json.loads(coverage_path.read_text(encoding="utf-8")) if coverage_path.exists() else None
    figures = explain.plot_all(run / "figures", importance, curves, coverage)
    payload = {"variant": variant.name, "importance": importance, "curves": curves,
               "figures": [str(path) for path in figures]}
    _write(run / "explain.json", payload)
    return payload


def package(root: Path, run: Path, out: Path) -> dict:
    """Write the artifact and prove that reloading it reproduces the in-memory predictions exactly."""
    import json as _json

    from abcml.model import artifact
    from abcml.model.calibration import Calibration

    variant, params, predictor = load_chosen(run)
    calibration = Calibration.from_json(_json.loads((run / "calibration.json").read_text(encoding="utf-8")))

    def read(name: str):
        path = run / name
        return _json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    train_info, compare_info, coverage, explained = read("train.json"), read("compare.json"), read("coverage.json"), read("explain.json")
    extra = {
        "worlds": {role: list(seeds) for role, seeds in worlds.ROLE_SEEDS.items() if role != worlds.TEST},
        "world_configs": {str(seed): worlds.world_config(seed).to_dict() for seed in worlds.ROLE_SEEDS[worlds.TRAIN]},
        "periods": {role: [str(value) for value in period] for role, period in worlds.PERIODS.items()},
        "validation_scores": train_info["variants"][variant.name] if train_info else None,
        "variant_comparison": {name: item["deviance"] for name, item in compare_info["variants"].items()} if compare_info else None,
        "tie_tolerance": train_info["tolerance"] if train_info else None,
        "coverage_validation": coverage["validation"] if coverage else None,
        "effect_curve_summary": {name: {"correlation": curve["correlation"], "max_relative_error": curve["max_relative_error"]}
                                 for name, curve in explained["curves"].items()} if explained else None,
        "shap_by_group": explained["importance"]["by_group"] if explained else None,
    }
    artifact.save(out, predictor.booster, calibration, variant=variant.name, offset=variant.offset, params=params, extra=extra)
    loaded = artifact.load(out)
    frame = data.assemble(root, worlds.VALIDATION)
    rows = np.random.default_rng(0).choice(len(frame), size=5000, replace=False)
    identical = bool(np.array_equal(loaded.rates(frame.X[rows], frame.baseline[rows]),
                                    predictor.rates(frame.X[rows], frame.baseline[rows])))
    if not identical:
        raise RuntimeError("reloaded artifact does not reproduce the predictions")
    return {"artifact": str(out), "variant": variant.name, "reload_identical": identical}
