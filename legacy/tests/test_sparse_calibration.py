import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ml_priority_research import HurdleSegment
from sparse_calibration import OffsetProbability, calibrate, fit_offset, probability_scores, run, split_windows


class ConstantModel:
    def __init__(self, value):
        self.value = value

    def predict(self, features, num_threads=1):
        return np.full(len(features), self.value)


class SparseCalibrationTests(unittest.TestCase):
    def test_intercept_matches_weighted_prevalence_and_rejects_bad_inputs(self):
        probability = np.array([0.2, 0.2, 0.2, 0.2])
        offset = fit_offset(probability, [0, 1, 1, 1], [1, 1, 1, 1])
        adjusted = OffsetProbability(ConstantModel(0.2), offset).predict(np.zeros((4, 1)))
        np.testing.assert_allclose(adjusted, 0.75)
        with self.assertRaisesRegex(ValueError, "both outcome classes"):
            fit_offset([0.1, 0.2], [0, 0], [1, 1])
        with self.assertRaisesRegex(ValueError, "both outcome classes"):
            fit_offset([float("nan"), 0.2], [0, 1], [1, 1])

    def test_split_keeps_product_across_channels_and_all_origins_together(self):
        history = [{"units_sold": 0, "stockout": False}] * 28
        windows = [(("1", str(i)), date(2025, 1, 1), history, []) for i in range(100)]
        windows += [(("2", str(i)), date(2025, 2, 1), history, []) for i in range(100)]
        partitions = split_windows(windows, [history] * len(windows))
        products = [{window[0][1] for window in group[0]} for group in partitions.values()]
        self.assertTrue(all(products))
        self.assertFalse(products[0] & products[1])

    def test_calibration_excludes_censored_and_out_of_cutoff_labels(self):
        start = date(2025, 1, 1)
        history = [{"units_sold": 0, "stockout": False}] * 28
        windows = []
        for i in range(50):
            origin = start + timedelta(days=i % 5)
            future = [(origin + timedelta(days=j), int(i % 2 == 0), False) for j in range(28)]
            windows.append((("simulated", str(i)), origin, history, future))
        windows.append((("simulated", "censored"), start, history,
                        [(start + timedelta(days=j), 1, True) for j in range(28)]))
        windows.append((("simulated", "late"), start + timedelta(days=100), history,
                        [(start + timedelta(days=100 + j), 1, False) for j in range(28)]))
        source = (windows, [history] * len(windows), start + timedelta(days=32), True)
        models = [HurdleSegment(ConstantModel(0.2), ConstantModel(4))] * 3
        fitted, diagnostics = calibrate(models, {"real": source, "simulated": source})
        self.assertIsNotNone(fitted)
        self.assertEqual(diagnostics[0]["support"]["simulated"]["windows"], 50)
        self.assertAlmostEqual(fitted[0].predict(np.zeros((1, 13)))[0], 2)
        scores = probability_scores(windows, [history] * len(windows), source[2], True,
                                    {"real_hurdle84": models}, {"real_hurdle84": fitted})
        first = [row for row in scores if row["segment"] == [1, 7] and row["group"] == "history:zero"]
        self.assertEqual({row["count"] for row in first}, {50})
        self.assertAlmostEqual(first[0]["brier"], 0.34)
        self.assertAlmostEqual(first[1]["brier"], 0.25)
        unsupported, diagnostics = calibrate(models, {"real": (windows[:4], [history] * 4,
                                                                start + timedelta(days=32), True)})
        self.assertIsNone(unsupported)
        self.assertTrue(all(row["status"] == "insufficient_support" for row in diagnostics))
        with self.assertRaisesRegex(ValueError, "histories must match"):
            calibrate(models, {"real": (windows, [], source[2], True)})

    def test_test_labels_cannot_change_calibration_or_selection(self):
        start = date(2020, 1, 1)
        manifest = {"target": "recorded_transaction_lines", "normalized_sha256": "fixture",
                    "train_end": (start + timedelta(days=69)).isoformat(),
                    "validation_end": (start + timedelta(days=114)).isoformat(),
                    "test_end": (start + timedelta(days=159)).isoformat(), "limitations": []}

        def inputs(test_value):
            splits, strata = {}, {}
            for name in ("train", "validation", "test"):
                splits[name] = {}
                for i in range(80):
                    key = ("1", f"{name}-{i}")
                    value = test_value if name == "test" else i % 2
                    splits[name][key] = [(start + timedelta(days=j), value, None) for j in range(160)]
                    strata[key] = "fixture"
            return manifest, {"limitations": []}, strata, splits, {}

        def simulated(profiles, split, seed, skus, days, sim_start):
            return {"variants": [{"variant_id": f"{split}-{i}", "scenario": "fixture", "days": [
                {"date": (sim_start + timedelta(days=j)).isoformat(), "units_sold": i % 2, "stockout": False}
                for j in range(days)]} for i in range(80)]}

        def stress(target, seed, skus, days, sim_start, partition):
            return simulated({}, partition, seed, skus, days, sim_start)

        segments = [HurdleSegment(ConstantModel(0.2), ConstantModel(4))] * 3
        models = {f"{domain}_hurdle84": segments for domain in ("real", "synthetic", "mixed")}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "manifest.json").write_text("fixture", encoding="utf-8")
            profile = root / "profiles.json"
            profile.write_text("fixture", encoding="utf-8")
            with patch("sparse_calibration.load_transfer_inputs", side_effect=[inputs(1), inputs(10)]), \
                 patch("sparse_calibration.generate_proxy", side_effect=simulated), \
                 patch("sparse_calibration.generate_sparse_stress", side_effect=stress), \
                 patch("sparse_calibration.fit_candidates", return_value=(models, {})):
                before = run(root, profile, root / "before", 42, 80, 80, 168)
                after = run(root, profile, root / "after", 42, 80, 80, 168)
        self.assertTrue(all(row["status"] == "fitted" for row in before["calibration"]["real_hurdle84"]))
        for field in ("calibration", "validation", "validation_selection", "probability_validation"):
            self.assertEqual(before[field], after[field])
        self.assertNotEqual(before["test"]["real"], after["test"]["real"])


if __name__ == "__main__":
    unittest.main()
