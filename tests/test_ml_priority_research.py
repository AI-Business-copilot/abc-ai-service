import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np

from direct_transfer import extended_histories, make_windows
from hm_data import excluded_products, file_hash
from ml_priority_research import (ML_METHODS, HurdleSegment, build_extended_features, build_features,
                                  choose_ml, load_product_holdout, run, score, train_hurdle, training_arrays)
from research import HORIZONS, train_models


class ConstantModel:
    def __init__(self, value):
        self.value = value

    def predict(self, features, num_threads=1):
        return np.full(len(features), self.value)


class MlPriorityResearchTests(unittest.TestCase):
    def test_zero_history_is_trained_and_predicted_by_ml_not_a_baseline(self):
        start = date(2025, 1, 1)
        key = ("test", "sku")
        series = {key: [(start + timedelta(days=i), 0 if i < 28 else 1, False) for i in range(56)]}
        windows, counts = make_windows(series, date.min, date.max, 28, True, True, True, allow_zero_training=True)
        self.assertEqual(counts["accepted"], 1)
        self.assertEqual(counts["zero_history"], 1)
        x, y = training_arrays(windows)
        self.assertEqual(x.shape[0], 1)
        self.assertEqual(y[0][0], 7)
        models = {name: [ConstantModel(1)] * 3 for name in ML_METHODS}
        prior = [{"units_sold": 1, "stockout": False}] * 56
        rows = score(windows, date.max, models, {key: "steady"}, True, [prior + windows[0][2]])
        def result(method):
            return next(row for row in rows if row["method"] == method and row["horizon"] == 7
                        and row["group"] == "history:zero")
        self.assertEqual(result("mean_28")["mae"], 7)
        self.assertAlmostEqual(result("mean_extended")["mae"], 7 / 3)
        self.assertEqual(result("real_linear")["mae"], 6)
        self.assertAlmostEqual(result("real_log")["mae"], 7 - np.expm1(1))
        self.assertEqual(result("real_hurdle84")["positive_target_series"], 1)
        self.assertEqual(result("real_hurdle84")["positive_target_origin_dates"], 1)

    def test_features_use_only_history_and_training_respects_cutoff(self):
        start = date(2025, 1, 1)
        key = ("test", "sku")
        rows = [(start + timedelta(days=i), 1, None) for i in range(84)]
        before, _ = make_windows({key: rows}, date.min, rows[55][0], 7, True, False, True, allow_zero_training=True)
        x, y = training_arrays(before)
        changed = rows[:56] + [(day, 999, status) for day, _, status in rows[56:]]
        after, _ = make_windows({key: changed}, date.min, rows[55][0], 7, True, False, True, allow_zero_training=True)
        np.testing.assert_array_equal(x, training_arrays(after)[0])
        np.testing.assert_array_equal(y[0], training_arrays(after)[1][0])
        self.assertEqual(build_features(before[0][2]), build_features(after[0][2]))

    def test_selection_uses_only_ml_and_rejects_unmatched_support(self):
        rows = []
        for horizon in HORIZONS:
            for i, method in enumerate(ML_METHODS):
                rows.append({"method": method, "horizon": horizon, "group": "all",
                             "count": 10, "series": 5, "origin_dates": 3, "wape": 1 + i})
            rows.append({"method": "mean_28", "horizon": horizon, "group": "all",
                         "count": 10, "series": 5, "origin_dates": 3, "wape": 0.01})
        validation = {"real": rows, "simulated": [dict(row) for row in rows]}
        self.assertEqual(choose_ml(validation)["method"], ML_METHODS[0])
        validation["simulated"][0]["count"] = 9
        with self.assertRaisesRegex(ValueError, "comparable"):
            choose_ml(validation)

    def test_poisson_rejects_invalid_or_all_zero_training_labels(self):
        x = np.zeros((20, 1))
        with self.assertRaisesRegex(ValueError, "Poisson targets"):
            train_models(x, [np.zeros(20)], 42, ("feature",), objective="poisson")
        with self.assertRaisesRegex(ValueError, "Poisson targets"):
            train_models(x, [np.asarray([-1] + [1] * 19)], 42, ("feature",), objective="poisson")

    def test_hurdle_uses_prior_history_and_probability_weighted_magnitude(self):
        zero = [{"units_sold": 0, "stockout": False}] * 28
        prior = [{"units_sold": 1, "stockout": False}] * 56
        self.assertNotEqual(build_extended_features(prior + zero), build_extended_features(zero))
        segment = HurdleSegment(ConstantModel(0.25), ConstantModel(8))
        np.testing.assert_array_equal(segment.predict(np.zeros((2, 13))), [2, 2])
        with self.assertRaisesRegex(ValueError, "at least 20"):
            train_hurdle(np.zeros((30, 13)), [np.zeros(30)], 42)

    def test_extended_history_stops_at_unknown_and_never_uses_future(self):
        start = date(2025, 1, 1)
        key = ("test", "sku")
        rows = [(start + timedelta(days=i), 1, None if i == 30 else False) for i in range(112)]
        windows, _ = make_windows({key: rows}, rows[84][0], rows[84][0], 28, False, True, True)
        histories = extended_histories(windows, {key: rows}, True)
        self.assertEqual(len(histories[0]), 53)
        before = build_extended_features(histories[0])
        rows[-1] = (rows[-1][0], 999, False)
        self.assertEqual(before, build_extended_features(extended_histories(windows, {key: rows}, True)[0]))

    def test_product_holdout_requires_matching_provenance_and_disjoint_products(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, holdout = root / "source", root / "holdout"
            source.mkdir()
            holdout.mkdir()
            manifest = {"target": "recorded_transaction_lines", "train_end": "2020-03-01",
                        "validation_end": "2020-04-01", "test_end": "2020-05-01",
                        "source_transaction_sha256": "transactions", "source_articles_sha256": "articles"}
            (source / "daily.csv").write_text("channel,article_id,date,transaction_lines\n1,a,2020-01-01,1\n")
            source_manifest = {**manifest, "normalized_sha256": file_hash(source / "daily.csv")}
            (source / "manifest.json").write_text(json.dumps(source_manifest), encoding="utf-8")
            _, provenance = excluded_products((source,), manifest["target"])
            (holdout / "daily.csv").write_text("channel,article_id,date,transaction_lines\n2,b,2020-01-01,1\n")
            (holdout / "strata.csv").write_text("channel,series_id,stratum\n2,b,low\n")
            holdout_manifest = {**manifest, "normalized_sha256": file_hash(holdout / "daily.csv"),
                                "strata_sha256": file_hash(holdout / "strata.csv"),
                                "excluded_products": 1, "exclusion_sources": provenance}
            (holdout / "manifest.json").write_text(json.dumps(holdout_manifest), encoding="utf-8")
            self.assertEqual(set(load_product_holdout(source, source_manifest, holdout, (source,))[2]), {("2", "b")})
            (holdout / "daily.csv").write_text("channel,article_id,date,transaction_lines\n2,a,2020-01-01,1\n")
            holdout_manifest["normalized_sha256"] = file_hash(holdout / "daily.csv")
            (holdout / "manifest.json").write_text(json.dumps(holdout_manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "overlaps"):
                load_product_holdout(source, source_manifest, holdout, (source,))
            holdout_manifest["source_transaction_sha256"] = "different"
            (holdout / "manifest.json").write_text(json.dumps(holdout_manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "source or chronological"):
                load_product_holdout(source, source_manifest, holdout, (source,))

    def test_test_products_cannot_change_training_or_validation_selection(self):
        start = date(2020, 1, 1)
        manifest = {"target": "recorded_transaction_lines", "normalized_sha256": "fixture",
                    "train_end": (start + timedelta(days=69)).isoformat(),
                    "validation_end": (start + timedelta(days=114)).isoformat(),
                    "test_end": (start + timedelta(days=159)).isoformat(),
                    "limitations": [], "missing_and_zero_policy": "fixture"}
        def inputs(test_value):
            splits = {}
            strata = {}
            for split in ("train", "validation", "test"):
                key = ("1", split)
                value = test_value if split == "test" else 1
                splits[split] = {key: [(start + timedelta(days=i), value, None) for i in range(160)]}
                strata[key] = "high"
            return manifest, {"limitations": []}, strata, splits, {}

        def simulated(*args, **kwargs):
            return {"variants": [{"variant_id": str(i), "scenario": "steady", "days": [
                {"date": (date(2025, 1, 1) + timedelta(days=j)).isoformat(), "units_sold": 1, "stockout": False}
                for j in range(168)]} for i in range(5)]}

        models = {name: [ConstantModel(1)] * 3 for name in ML_METHODS}
        training = []
        def fit(real, simulated_windows, seed, real_extended, simulated_extended):
            training.append((training_arrays(real), training_arrays(simulated_windows)))
            return models, {}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "manifest.json").write_text("fixture", encoding="utf-8")
            profile = root / "profiles.json"
            profile.write_text("fixture", encoding="utf-8")
            with patch("ml_priority_research.load_transfer_inputs", side_effect=[inputs(1), inputs(20)]), \
                 patch("ml_priority_research.generate_proxy", side_effect=simulated), \
                 patch("ml_priority_research.generate_sparse_stress", side_effect=simulated), \
                 patch("ml_priority_research.fit_candidates", side_effect=fit):
                before = run(root, profile, root / "before", 42, 5, 5, 168)
                after = run(root, profile, root / "after", 42, 5, 5, 168)
        for before_arrays, after_arrays in zip(training[0], training[1]):
            np.testing.assert_array_equal(before_arrays[0], after_arrays[0])
            for first, second in zip(before_arrays[1], after_arrays[1]):
                np.testing.assert_array_equal(first, second)
        self.assertEqual(before["validation"], after["validation"])
        self.assertEqual(before["validation_selection"], after["validation_selection"])
        self.assertNotEqual(before["test"]["real"], after["test"]["real"])


if __name__ == "__main__":
    unittest.main()
