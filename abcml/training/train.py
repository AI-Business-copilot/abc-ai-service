"""LightGBM variants and fitting on daily rows."""

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np

from abcml.features import schema

THREADS = 14
DEFAULT_PARAMS = dict(
    learning_rate=0.05, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8,
    bagging_freq=1, lambda_l1=0.0, lambda_l2=1.0, max_bin=255, min_gain_to_split=0.0, cat_smooth=10.0,
    min_data_per_group=100,
)
RUNTIME_PARAMS = dict(verbose=-1, deterministic=True, force_row_wise=True, num_threads=THREADS, seed=0)


@dataclass(frozen=True)
class Variant:
    name: str
    objective: str  # log-link objective
    offset: bool  # use log(baseline) as init score
    monotone_discount: bool
    description: str


VARIANTS = {
    "V1": Variant("V1", "poisson", True, False, "Poisson with log-baseline offset"),
    "V2": Variant("V2", "tweedie", True, False, "Tweedie with log-baseline offset"),
    "V3": Variant("V3", "poisson", False, False, "Poisson without offset"),
    "V4": Variant("V4", "poisson", True, True, "Poisson with offset and monotone discount"),
}


def lgb_params(variant: Variant, params: dict | None = None) -> dict:
    merged = DEFAULT_PARAMS | (params or {})
    merged = merged | RUNTIME_PARAMS | {"objective": variant.objective}
    if variant.objective == "tweedie":
        merged.setdefault("tweedie_variance_power", 1.3)
    if variant.monotone_discount:
        merged["monotone_constraints"] = [1 if name == "discount" else 0 for name in schema.FEATURE_NAMES]
    return merged


def make_dataset(arrays: tuple, variant: Variant, reference: lgb.Dataset | None = None) -> lgb.Dataset:
    x, y, baseline = arrays
    return lgb.Dataset(
        x, label=y, init_score=np.log(baseline) if variant.offset else None, reference=reference,
        feature_name=list(schema.FEATURE_NAMES), categorical_feature=list(schema.CATEGORICAL_FEATURES),
        free_raw_data=False)


def fit(variant: Variant, params: dict | None, train: tuple, valid: tuple, *, rounds: int = 1000,
        early_stopping: int = 50) -> tuple:
    """Train on `train` and stop early on `valid`; both are (X, y, baseline). Returns (booster, evals)."""
    train_set = make_dataset(train, variant)
    valid_set = make_dataset(valid, variant, reference=train_set)
    evals = {}
    booster = lgb.train(
        lgb_params(variant, params), train_set, num_boost_round=rounds, valid_sets=[valid_set], valid_names=["valid"],
        callbacks=[lgb.early_stopping(early_stopping, verbose=False), lgb.record_evaluation(evals)])
    return booster, evals


def predict_rates(booster: lgb.Booster, variant: Variant, x: np.ndarray, baseline: np.ndarray) -> np.ndarray:
    raw = booster.predict(x, raw_score=True, num_threads=THREADS)
    return np.exp(raw + np.log(baseline)) if variant.offset else np.exp(raw)
