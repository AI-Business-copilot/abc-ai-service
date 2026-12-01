"""SHAP importance and comparison of learned effects against the simulator's true expected demand."""

from pathlib import Path

import numpy as np

from abcml.features import schema
from abcml.features.builder import FeatureFrame

SHAP_SAMPLE = 20000
MIN_BUCKET_ROWS = 500
_INDEX = {name: position for position, name in enumerate(schema.FEATURE_NAMES)}
_GROUP_OF = {name: group for group, names in schema.FEATURE_GROUPS.items() for name in names}


def shap_importance(booster, frame: FeatureFrame, seed: int = 0) -> dict:
    """Mean |SHAP| per feature and per feature group on a random sample of usable rows."""
    rows = np.flatnonzero(frame.valid)
    rows = np.random.default_rng(seed).choice(rows, size=min(SHAP_SAMPLE, len(rows)), replace=False)
    contributions = booster.predict(frame.X[rows], pred_contrib=True)[:, :-1]  # last column is the expected value
    magnitude = np.abs(contributions).mean(axis=0)
    total = magnitude.sum()
    by_feature = {name: float(magnitude[_INDEX[name]] / total) for name in schema.FEATURE_NAMES}
    by_group = {group: float(sum(by_feature[name] for name in names)) for group, names in schema.FEATURE_GROUPS.items()}
    return {"sample_rows": int(len(rows)), "by_feature": dict(sorted(by_feature.items(), key=lambda p: -p[1])),
            "by_group": dict(sorted(by_group.items(), key=lambda p: -p[1]))}


def _buckets(values: np.ndarray, edges: list) -> tuple:
    """Bucket index per row (-1 outside) and labels; bucket i covers (edges[i], edges[i+1]]."""
    index = np.searchsorted(edges, values, side="left") - 1
    index = np.where(np.isnan(values) | (index < 0) | (index >= len(edges) - 1), -1, index)
    labels = [f"({edges[i]:g},{edges[i + 1]:g}]" for i in range(len(edges) - 1)]
    return index, labels


def _curve(name: str, bucket: np.ndarray, labels: list, rate: np.ndarray, truth: np.ndarray, base: np.ndarray) -> dict:
    rows = []
    for position, label in enumerate(labels):
        mask = bucket == position
        if mask.sum() == 0:
            continue
        denominator = base[mask].sum()
        rows.append({"bucket": label, "rows": int(mask.sum()), "model": float(rate[mask].sum() / denominator),
                     "truth": float(truth[mask].sum() / denominator)})
    usable = [row for row in rows if row["rows"] >= MIN_BUCKET_ROWS]
    model, truth_values = np.array([row["model"] for row in usable]), np.array([row["truth"] for row in usable])
    correlation = float(np.corrcoef(model, truth_values)[0, 1]) if len(usable) > 2 else None
    deviation = float(np.max(np.abs(model / truth_values - 1))) if len(usable) else None
    return {"name": name, "buckets": rows, "correlation": correlation, "max_relative_error": deviation}


def effect_curves(frame: FeatureFrame, rates: np.ndarray) -> dict:
    """Ratio of predicted and true expected demand to the history baseline, by bucket of a known factor."""
    live = frame.meta["target_open"] & frame.meta["target_listed"]
    rate, truth, base = (array[live].astype(np.float64) for array in (rates, frame.eval_only["oracle_rate"], frame.baseline))
    x = frame.X[live]
    curves = {}
    index, labels = _buckets(x[:, _INDEX["discount"]].astype(float), [-1e-9, 1e-9, 0.1, 0.2, 0.3, 0.4, 0.55])
    curves["discount"] = _curve("discount", index, ["no promotion"] + labels[1:], rate, truth, base)
    weekday = x[:, _INDEX["weekday"]].astype(int)
    curves["weekday"] = _curve("weekday", weekday, [str(day) for day in range(7)], rate, truth, base)
    for event, edges in (("tet", list(range(-30, 26, 5))), ("christmas", list(range(-15, 16, 5)))):
        index, labels = _buckets(x[:, _INDEX[f"event_offset_{event}"]].astype(float), [edge - 0.5 for edge in edges])
        curves[f"event_{event}"] = _curve(f"event_{event}", index, labels, rate, truth, base)
    return curves


def plot_all(out: Path, importance: dict, curves: dict, coverage: dict | None = None) -> list:
    """Write PNG figures (needs matplotlib) and return their paths."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    paths = []
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    for axis, (name, curve) in zip(axes.ravel(), curves.items()):
        rows = [row for row in curve["buckets"] if row["rows"] >= MIN_BUCKET_ROWS]
        positions = range(len(rows))
        axis.plot(positions, [row["truth"] for row in rows], "o-", label="simulator truth")
        axis.plot(positions, [row["model"] for row in rows], "s--", label="model")
        axis.set_xticks(list(positions), [row["bucket"] for row in rows], rotation=60, fontsize=7)
        axis.set_title(f"{name} (corr {curve['correlation']:.3f})" if curve["correlation"] is not None else name)
        axis.legend()
    figure.suptitle("Expected demand relative to baseline: model versus simulator truth")
    figure.tight_layout()
    path = out / "effect_curves.png"
    figure.savefig(path, dpi=130)
    plt.close(figure)
    paths.append(path)
    top = list(importance["by_feature"].items())[:20][::-1]
    figure, axis = plt.subplots(figsize=(8, 6))
    axis.barh([name for name, _ in top], [value for _, value in top])
    axis.set_title("Mean |SHAP| share (top 20 features)")
    figure.tight_layout()
    path = out / "shap_importance.png"
    figure.savefig(path, dpi=130)
    plt.close(figure)
    paths.append(path)
    if coverage:
        figure, axis = plt.subplots(figsize=(7, 4))
        labels = [f"d{window}" for window in coverage["validation"]["p10_p90"]]
        axis.bar(labels, [coverage["validation"]["p10_p90"][window]["all"]["inside"] for window in coverage["validation"]["p10_p90"]])
        axis.axhline(0.8, color="red", linestyle="--")
        axis.set_ylim(0.6, 1.0)
        axis.set_title("P10-P90 coverage on validation worlds (target 0.80)")
        figure.tight_layout()
        path = out / "coverage.png"
        figure.savefig(path, dpi=130)
        plt.close(figure)
        paths.append(path)
    return paths
