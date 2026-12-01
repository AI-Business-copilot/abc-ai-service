"""Phase 2 exit check: do the features carry signal? (untuned LightGBM, not a quality claim)

Run from abc-ml:  .\\.venv\\Scripts\\python.exe -m tools.signal_check --dataset data\\sim-v3-seed42
"""

import argparse
import json
from datetime import date
from pathlib import Path

import lightgbm as lgb
import numpy as np

from abcml import features as ft
from abcml import simulator
from abcml.features import schema
from abcml.simulator import diagnostics

PARAMS = dict(objective="poisson", learning_rate=0.05, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, seed=0, verbose=-1, num_threads=4)
ROUNDS = 400
EVENT_GAIN = 0.10  # full model must cut shifted-window WAPE by this much versus mean_28
STABLE_TOLERANCE = 1.02


def fit(frame, columns: list) -> lgb.Booster:
    use = frame.valid
    names = [schema.FEATURE_NAMES[index] for index in columns]
    dataset = lgb.Dataset(
        frame.X[use][:, columns], label=frame.y[use], init_score=np.log(frame.baseline[use]), feature_name=names,
        categorical_feature=[name for name in names if name in schema.CATEGORICAL_FEATURES], free_raw_data=False)
    return lgb.train(PARAMS, dataset, num_boost_round=ROUNDS)


def predict(model: lgb.Booster, frame, columns: list) -> np.ndarray:
    raw = model.predict(frame.X[:, columns], raw_score=True, num_threads=4)
    return np.exp(raw + np.log(frame.baseline))


def wape(forecast: np.ndarray, actual: np.ndarray) -> float | None:
    return float(np.abs(forecast - actual).sum() / actual.sum()) if actual.sum() > 0 else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("artifacts/features-v1/signal-check.json"))
    args = parser.parse_args()
    ds = simulator.load(args.dataset)
    train_frame = ft.build(ds, 0, stride=14, seed=0)
    val_frame = ft.build(ds, 0, stride=7, seed=1, first_origin_date=date(2025, 1, 1), last_origin_date=date(2025, 12, 4))
    train = train_frame.select(ft.split(train_frame)["train"])
    val = val_frame.select(ft.split(val_frame)["val"])
    everything = list(range(len(schema.FEATURE_NAMES)))
    variants = {"full": everything, "without_future_covariates": schema.without(*schema.FUTURE_GROUPS)}
    models = {name: fit(train, columns) for name, columns in variants.items()}
    predictions = {name: predict(models[name], val, columns) for name, columns in variants.items()}

    # One forecast window of 7 days per (series, origin); rows are contiguous with horizon steps 1..28.
    horizon = schema.HORIZON
    first = slice(0, 7)

    def windows(values: np.ndarray) -> np.ndarray:
        return values.reshape(-1, horizon)[:, first]

    sku = val.meta["sku_index"].reshape(-1, horizon)[:, 0]
    origin = val.meta["origin_index"].reshape(-1, horizon)[:, 0]
    is_open = windows(val.meta["target_open"])
    actual = windows(val.y).sum(axis=1)
    expected = windows(val.eval_only["oracle_rate"]).sum(axis=1)
    usable = windows(val.meta["target_listed"]).all(axis=1) & ~windows(val.meta["target_stockout"]).any(axis=1)
    mean_28 = val.X[:, schema.FEATURE_NAMES.index("mean_28")].reshape(-1, horizon)[:, 0] * 7
    usable &= ~np.isnan(mean_28)
    forecasts = {"mean_28": mean_28, "baseline_only": windows(val.baseline).sum(axis=1)}
    forecasts |= {name: (windows(values) * is_open).sum(axis=1) for name, values in predictions.items()}
    shift = diagnostics.window_shift(ds, sku, origin)
    groups = {"stable": shift < diagnostics.STABLE_SHIFT, "shifted": shift >= diagnostics.SHIFTED_SHIFT}

    report = {"train_rows": int(train.valid.sum()), "validation_windows": int(usable.sum()), "groups": {}}
    for group, mask in groups.items():
        use = usable & mask
        entry = {"windows": int(use.sum())}
        for target_name, target in (("observed", actual), ("expected", expected)):
            scores = {name: wape(values[use], target[use]) for name, values in forecasts.items()}
            scores["full_gain_vs_mean_28"] = 1 - scores["full"] / scores["mean_28"]
            entry[target_name] = scores
        report["groups"][group] = entry
    importance = models["full"].feature_importance("gain")
    ranking = sorted(zip(models["full"].feature_name(), importance), key=lambda pair: -pair[1])[:15]
    report["top_features_by_gain"] = [{"feature": name, "share": float(value / importance.sum())} for name, value in ranking]
    shifted, stable = report["groups"]["shifted"]["observed"], report["groups"]["stable"]["observed"]
    report["passes"] = bool(shifted["full_gain_vs_mean_28"] >= EVENT_GAIN and stable["full"] <= stable["mean_28"] * STABLE_TOLERANCE
                            and shifted["full"] < shifted["without_future_covariates"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
