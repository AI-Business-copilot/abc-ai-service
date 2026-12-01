"""Hyperparameter search with Optuna on the validation worlds."""

import time

import numpy as np
import optuna

from abcml.training import train

TUNE_FRACTION = 0.25
VALID_FRACTION = 0.5
TUNE_LEARNING_RATE = 0.1
TUNE_ROUNDS = 600
TUNE_PATIENCE = 30
METRIC = {"poisson": "poisson", "tweedie": "tweedie"}


def suggest(trial: optuna.Trial, variant: train.Variant) -> dict:
    params = {
        "num_leaves": trial.suggest_int("num_leaves", 15, 127, log=True),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 20, 400, log=True),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),
        "lambda_l1": trial.suggest_float("lambda_l1", 0.0, 10.0),
        "lambda_l2": trial.suggest_float("lambda_l2", 0.0, 10.0),
        "max_bin": trial.suggest_categorical("max_bin", [63, 255]),
        "min_gain_to_split": trial.suggest_float("min_gain_to_split", 0.0, 1.0),
        "cat_smooth": trial.suggest_float("cat_smooth", 1.0, 50.0),
        "min_data_per_group": trial.suggest_int("min_data_per_group", 20, 300),
    }
    if variant.objective == "tweedie":
        params["tweedie_variance_power"] = trial.suggest_float("tweedie_variance_power", 1.1, 1.6)
    return params


def tune(variant: train.Variant, train_arrays: tuple, valid_arrays: tuple, trials: int, seed: int = 0) -> dict:
    """Return the best parameters and a record of every trial."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    small_train = _sample(train_arrays, TUNE_FRACTION, seed)
    small_valid = _sample(valid_arrays, VALID_FRACTION, seed + 1)
    records = []

    def objective(trial: optuna.Trial) -> float:
        params = suggest(trial, variant)
        started = time.time()
        booster, evals = train.fit(variant, params | {"learning_rate": TUNE_LEARNING_RATE}, small_train, small_valid,
                                   rounds=TUNE_ROUNDS, early_stopping=TUNE_PATIENCE)
        value = float(evals["valid"][METRIC[variant.objective]][booster.best_iteration - 1])
        records.append({"number": trial.number, "value": value, "best_iteration": booster.best_iteration,
                        "seconds": round(time.time() - started, 1), "params": params})
        print(f"{variant.name} trial {trial.number}: {value:.5f} ({booster.best_iteration} rounds, "
              f"{records[-1]['seconds']}s)", flush=True)
        return value

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=trials)
    return {"variant": variant.name, "best_value": study.best_value, "best_params": study.best_params,
            "trials": records, "tune_fraction": TUNE_FRACTION, "learning_rate": TUNE_LEARNING_RATE}


def _sample(arrays: tuple, fraction: float, seed: int) -> tuple:
    keep = np.random.default_rng(seed).random(len(arrays[1])) < fraction
    return tuple(array[keep] for array in arrays)
