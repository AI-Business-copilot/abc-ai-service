"""Validation and stress experiments: ablations, learning curve, world mixture, robustness and adaptation.

None of these use the locked test worlds.
"""

import json
import time
from datetime import date
from pathlib import Path

import lightgbm as lgb
import numpy as np

from abcml.features import schema
from abcml.model.calibration import LEVELS, WINDOWS, Calibration
from abcml.training import baselines, data, evaluate, evaluation, pipeline, train, worlds

EXPERIMENT_RATE = 0.1
ROUNDS = 800
PATIENCE = 30
FOLDER = "experiments"
HALF_YEAR_CUTOFF = (date(2025, 7, 1) - date(2023, 1, 1)).days  # index of 2025-07-01 in a simulated world
LOW_VOLUME = 3.0


def _write(path: Path, payload: dict) -> None:
    pipeline._write(path, payload)


def tuned_params(run: Path) -> dict:
    info = json.loads((run / "train.json").read_text(encoding="utf-8"))
    return info["variants"]["V4"]["params"] | {"learning_rate": EXPERIMENT_RATE}


def datasets_for(root: Path, purpose: str, seeds: tuple | None = None) -> dict:
    seeds = worlds.ROLE_SEEDS[purpose] if seeds is None else seeds
    return {seed: worlds.load_world(root, seed, purpose) for seed in seeds}


def fit_rule(root: Path, run: Path) -> baselines.CalendarRule:
    """The calendar-rule baseline, fitted once on the training worlds and cached."""
    path = run / "calendar-rule.json"
    if path.exists():
        return baselines.CalendarRule(json.loads(path.read_text(encoding="utf-8"))["factors"])
    x, y, baseline = data.training_arrays(data.assemble(root, worlds.TRAIN))
    rule = baselines.CalendarRule().fit(x, y, baseline)
    _write(path, {"factors": rule.factors})
    return rule


def score_frame(frame, datasets: dict, rates: dict, rule: baselines.CalendarRule | None = None,
                history: dict | None = None) -> tuple:
    """(table, report) of several rate sources and all history baselines on one frame."""
    history = history if history is not None else baselines.window_forecasts(frame, datasets)
    rates = dict(rates)
    if rule is not None:
        rates["calendar_rule"] = rule.rates(frame.X, frame.baseline)
    table = evaluation.build_table(frame, rates, history)
    methods = ("mean_28", "baseline_only", "ses", "croston_sba", "seasonal_naive_7", *rates)

    def groups(window):
        return {"all": np.ones(len(table[window]["usable"]), dtype=bool), **evaluation.shift_groups(table, window)}

    return table, evaluation.report(table, methods, groups)


def summarize(rep: dict, name: str, reference: str = "mean_28") -> dict:
    """Compact gains of one method against a reference, by window length and group."""
    out = {}
    for target in ("actual", "expected"):
        gains = evaluation.gain_table(rep, name, reference, target)
        out[target] = {window: {group: gains[window][group] for group in ("all", "stable", "shifted")} for window in gains}
        out[f"wape_{target}"] = {window: {group: rep[window][group][target][name]["wape"] for group in ("all", "stable", "shifted")}
                                 for window in rep}
        out[f"bias_{target}"] = {window: {group: rep[window][group][target][name]["bias"] for group in ("all", "stable", "shifted")}
                                 for window in rep}
    return out


def _brief(summary: dict) -> str:
    shifted, stable = summary["actual"]["7"]["shifted"], summary["actual"]["7"]["stable"]
    return f"gain7 shifted {shifted:.3f} stable {stable:.3f} | expected shifted {summary['expected']['7']['shifted']:.3f}"


# ----------------------------------------------------------------------------- ablation


def ablation(root: Path, run: Path, extra: bool = False) -> dict:
    """Retrain without one feature group at a time and measure the loss against the full model.

    With `extra`, drop combinations of groups instead (calendar and event features overlap).
    """
    params = tuned_params(run)
    variant = train.VARIANTS["V4"]
    train_arrays = data.training_arrays(data.assemble(root, worlds.TRAIN))
    frame = data.assemble(root, worlds.VALIDATION)
    valid_arrays = data.training_arrays(frame)
    datasets = datasets_for(root, worlds.VALIDATION)
    history = baselines.window_forecasts(frame, datasets)
    rule = fit_rule(root, run)
    names = schema.FEATURE_NAMES
    if extra:
        configs = {"all_features": None, "no_calendar_and_event": schema.without("calendar", "event"),
                   "no_calendar_event_closure": schema.without("calendar", "event", "closure"),
                   "no_event_and_yearly": schema.without("event", "yearly"),
                   "no_promo_hist_and_yearly": schema.without("promo_hist", "yearly")}
    else:
        configs = {"all_features": None, "no_future_covariates": schema.without(*schema.FUTURE_GROUPS)}
        configs |= {f"no_{group}": schema.without(group) for group in schema.FEATURE_GROUPS}
        configs["no_category_id"] = [index for index, name in enumerate(names) if name != "category_id"]
    results = {}
    folder = run / FOLDER
    folder.mkdir(exist_ok=True)
    for label, columns in configs.items():
        started = time.time()
        booster, _ = train.fit(variant, params, train_arrays, valid_arrays, rounds=ROUNDS, early_stopping=PATIENCE, columns=columns)
        rates = train.predict_rates(booster, variant, frame.X, frame.baseline, columns)
        table, rep = score_frame(frame, datasets, {"model": rates}, rule, history)
        entry = summarize(rep, "model") | {
            "deviance": evaluate.poisson_deviance(frame.y[frame.valid], rates[frame.valid]),
            "features": len(columns) if columns is not None else len(names),
            "best_iteration": booster.best_iteration, "seconds": round(time.time() - started, 1),
            "vs_calendar_rule": summarize(rep, "model", "calendar_rule")["actual"]}
        results[label] = entry
        if label == "all_features" and not extra:
            booster.save_model(str(folder / "mixture-all-features.txt"))
        print(f"{label}: {_brief(entry)} dev {entry['deviance']:.5f} ({entry['seconds']}s)", flush=True)
    reference = summarize(rep, "calendar_rule")
    payload = {"models": results, "calendar_rule": reference, "mean_28_wape7": {
        group: rep["7"][group]["actual"]["mean_28"]["wape"] for group in ("all", "stable", "shifted")}}
    _write(run / ("experiment-ablation-extra.json" if extra else "experiment-ablation.json"), payload)
    return payload


# ----------------------------------------------------------------------------- learning curve and mixture


def learning_curve(root: Path, run: Path) -> dict:
    """Validation quality as a function of the number of training worlds."""
    params, variant = tuned_params(run), train.VARIANTS["V4"]
    frame = data.assemble(root, worlds.VALIDATION)
    valid_arrays = data.training_arrays(frame)
    datasets = datasets_for(root, worlds.VALIDATION)
    history = baselines.window_forecasts(frame, datasets)
    results = {}
    for count in (1, 2, 4):
        seeds = worlds.ROLE_SEEDS[worlds.TRAIN][:count]
        arrays = data.training_arrays(data.assemble(root, worlds.TRAIN, seeds))
        booster, _ = train.fit(variant, params, arrays, valid_arrays, rounds=ROUNDS, early_stopping=PATIENCE)
        rates = train.predict_rates(booster, variant, frame.X, frame.baseline)
        _, rep = score_frame(frame, datasets, {"model": rates}, None, history)
        results[str(count)] = summarize(rep, "model") | {
            "deviance": evaluate.poisson_deviance(frame.y[frame.valid], rates[frame.valid]), "rows": int(len(arrays[1]))}
        print(f"worlds {count}: {_brief(results[str(count)])}", flush=True)
    ablation_path = run / "experiment-ablation.json"
    if ablation_path.exists():
        full = json.loads(ablation_path.read_text(encoding="utf-8"))["models"]["all_features"]
        results["8"] = {key: full[key] for key in ("actual", "expected", "deviance")}
    _write(run / "experiment-learning-curve.json", results)
    return results


def mixture(root: Path, run: Path) -> dict:
    """Training on nominal worlds only versus the mixture of effect strengths, on validation and stress worlds."""
    params, variant = tuned_params(run), train.VARIANTS["V4"]
    nominal_arrays = data.training_arrays(data.assemble(root, worlds.ABLATION))
    valid_frame = data.assemble(root, worlds.VALIDATION)
    valid_arrays = data.training_arrays(valid_frame)
    nominal, _ = train.fit(variant, params, nominal_arrays, valid_arrays, rounds=ROUNDS, early_stopping=PATIENCE)
    folder = run / FOLDER
    folder.mkdir(exist_ok=True)
    nominal.save_model(str(folder / "nominal-only.txt"))
    mixed_path = folder / "mixture-all-features.txt"
    if not mixed_path.exists():
        raise FileNotFoundError("run the ablation experiment first (it saves the mixture model)")
    mixed = lgb.Booster(model_file=str(mixed_path))
    results = {}
    targets = [("validation", worlds.VALIDATION, seed) for seed in worlds.ROLE_SEEDS[worlds.VALIDATION]]
    targets += [("stress", worlds.STRESS, seed) for seed in worlds.ROLE_SEEDS[worlds.STRESS]]
    for label, purpose, seed in targets:
        frame = data.frame_for(root, seed, purpose)
        datasets = {seed: worlds.load_world(root, seed, purpose)}
        rates = {"nominal_only": train.predict_rates(nominal, variant, frame.X, frame.baseline),
                 "mixture": train.predict_rates(mixed, variant, frame.X, frame.baseline)}
        _, rep = score_frame(frame, datasets, rates)
        results[f"{label}-{seed}"] = {name: summarize(rep, name) for name in rates} | {
            "config": worlds.world_config(seed).to_dict()}
        print(seed, {name: round(results[f"{label}-{seed}"][name]["actual"]["7"]["shifted"], 3) for name in rates}, flush=True)
    _write(run / "experiment-mixture.json", results)
    return results


# ----------------------------------------------------------------------------- robustness and adaptation


def _usable(table: dict, window: int, mask: np.ndarray | None = None) -> np.ndarray:
    use = table[window]["usable"]
    return use if mask is None else use & mask


def adaptation(table: dict, model: str, calibration: Calibration) -> dict:
    """Recalibrate on the first half of 2025 of one world and evaluate on the second half.

    Calibration windows must end before the cutoff; evaluation windows start after it.
    """
    columns = {level: position for position, level in enumerate(LEVELS)}
    out = {}
    fits = {}
    for window in WINDOWS:
        data_ = table[window]
        origin = data_["origin"]
        first = _usable(table, window, origin + window <= HALF_YEAR_CUTOFF)
        second = _usable(table, window, origin >= HALF_YEAR_CUTOFF)
        scale = data_["actual"][first].sum() / max(data_[model][first].sum(), 1e-9)
        fits[window] = (first, second, scale)
    plain = Calibration.fit({w: table[w][model][fits[w][0]] for w in WINDOWS}, {w: table[w]["actual"][fits[w][0]] for w in WINDOWS},
                            {w: table[w]["eventful"][fits[w][0]] for w in WINDOWS})
    scaled = Calibration.fit({w: table[w][model][fits[w][0]] * fits[w][2] for w in WINDOWS},
                             {w: table[w]["actual"][fits[w][0]] for w in WINDOWS}, {w: table[w]["eventful"][fits[w][0]] for w in WINDOWS})
    for window in WINDOWS:
        data_ = table[window]
        _, second, scale = fits[window]
        actual, predicted, flag = data_["actual"][second], data_[model][second], data_["eventful"][second]
        entry = {"scale": float(scale), "windows": int(second.sum()),
                 "bias_before": evaluate._bias(predicted, actual), "bias_after": evaluate._bias(predicted * scale, actual),
                 "wape_before": evaluate._wape(predicted, actual), "wape_after": evaluate._wape(predicted * scale, actual)}
        for label, cal, value in (("original", calibration, predicted), ("recalibrated", plain, predicted),
                                  ("scaled_and_recalibrated", scaled, predicted * scale)):
            quantiles = cal.quantiles(window, value, flag)
            inside = (actual >= quantiles[:, columns[0.1]]) & (actual <= quantiles[:, columns[0.9]])
            high = value >= LOW_VOLUME
            entry[f"coverage_{label}"] = float(inside.mean())
            entry[f"coverage_{label}_high_volume"] = float(inside[high].mean()) if high.any() else None
        out[str(window)] = entry
    return out


def robustness(root: Path, run: Path, candidates: dict) -> dict:
    """Candidates on the stress worlds: gains over the baselines, interval coverage and adaptation."""
    rule = fit_rule(root, run)
    results = {}
    for seed in worlds.ROLE_SEEDS[worlds.STRESS]:
        frame = data.frame_for(root, seed, worlds.STRESS)
        datasets = {seed: worlds.load_world(root, seed, worlds.STRESS)}
        rates = {name: predictor.rates(frame.X, frame.baseline) for name, predictor in candidates.items()}
        table, rep = score_frame(frame, datasets, rates, rule)
        entry = {"config": worlds.world_config(seed).to_dict()}
        for name, predictor in candidates.items():
            def groups(window, table=table):
                return {"all": np.ones(len(table[window]["usable"]), dtype=bool), "high_volume": table[window][name] >= LOW_VOLUME}

            entry[name] = {
                "vs_mean_28": summarize(rep, name), "vs_calendar_rule": summarize(rep, name, "calendar_rule")["actual"],
                "intervals": evaluation.interval_report(predictor.calibration, table, name, groups),
                "adaptation": adaptation(table, name, predictor.calibration)}
        entry["calendar_rule_vs_mean_28"] = summarize(rep, "calendar_rule")
        results[str(seed)] = entry
        print(seed, {name: round(entry[name]["vs_mean_28"]["actual"]["7"]["shifted"], 3) for name in candidates}, flush=True)
    _write(run / "experiment-robustness.json", results)
    return results
