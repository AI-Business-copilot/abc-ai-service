import csv
import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np

from direct_transfer import (METHODS, SPARSE_METHODS, choose_validation, extended_histories,
                             fit_candidates, history_pattern, make_windows, run, score, shape_features, simulated_series,
                             sparse_validation_selections, training_arrays)
from hm_data import file_hash
from proxy_synthetic import generate_sparse_stress
from source_profiles import extract, source_split


class ConstantModel:
    def predict(self, features, num_threads=1):
        return np.ones(len(features))


class LogModel:
    def predict(self, features, num_threads=1):
        return np.full(len(features), np.log1p(2))


def series(values, stockout=None):
    start = date(2020, 1, 1)
    return {("channel", "product"): [
        (start + timedelta(days=index), value, stockout)
        for index, value in enumerate(values)
    ]}


class DirectTransferTests(unittest.TestCase):
    def test_sparse_stress_requires_sufficient_evaluation_and_sparse_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for skus, days, sparse in ((20, 180, False), (4, 180, True), (20, 167, True)):
                with self.assertRaisesRegex(ValueError, "sparse stress requires"):
                    run(root, root, root, root / "out", 42, 30, skus, days, sparse, True)
            for stress, skus in ((False, 150), (True, 4)):
                with self.assertRaisesRegex(ValueError, "sparse validation requires"):
                    run(root, root, root, root / "out", 42, 30, 20, 180, True, stress, True, skus)

    def test_sparse_validation_selection_requires_both_outcomes(self):
        scores = []
        for group in ("all", "history:zero"):
            for method in SPARSE_METHODS:
                scores.append({"method": method, "horizon": 7, "group": group,
                               "count": 60, "positive_target_windows": 19,
                               "positive_target_series": 5, "zero_target_series": 6,
                               "positive_target_origin_dates": 3, "zero_target_origin_dates": 4,
                               "wape": 0.1 if method == "mean_28" else 0.5})
        selection = sparse_validation_selections(scores)
        self.assertEqual(selection["overall"]["method"], "mean_28")
        self.assertEqual(selection["zero_history"]["status"], "insufficient_support")
        self.assertIsNone(selection["zero_history"]["method"])
        for row in scores:
            row["positive_target_windows"] = 20
            row["positive_target_series"] = 4
        self.assertEqual(sparse_validation_selections(scores)["zero_history"]["status"], "insufficient_support")
        for row in scores:
            row["positive_target_series"] = 5
        selection = sparse_validation_selections(scores)
        self.assertEqual(selection["zero_history"]["status"], "selected")
        self.assertEqual(selection["zero_history"]["method"], "mean_28")
        for row in scores:
            if row["method"] == "seasonal_naive_7":
                row["wape"] = 0.1
        selection = sparse_validation_selections(scores)
        self.assertEqual(selection["zero_history"]["tied_methods"], ["mean_28", "seasonal_naive_7"])
        scores[-1]["zero_target_series"] = 1
        with self.assertRaisesRegex(ValueError, "same|share"):
            sparse_validation_selections(scores)

    def test_history_patterns_do_not_infer_future_product_state(self):
        def history(values):
            return [{"units_sold": value, "stockout": None} for value in values]
        self.assertEqual(history_pattern(history([0] * 28)), "recent_zero_no_prior_history")
        self.assertEqual(history_pattern(history([0] * 56)), "recent_zero_no_prior_positive")
        self.assertEqual(history_pattern(history([1] + [0] * 55)), "recent_zero_prior_positive")
        self.assertEqual(history_pattern(history([1] * 7 + [0] * 21)), "recent_sparse")
        self.assertEqual(history_pattern(history([1] * 8 + [0] * 20)), "recent_active")

    def test_sparse_stress_has_distinct_outcomes_and_consistent_inventory(self):
        start = date(2025, 1, 1)
        data = generate_sparse_stress("recorded_transaction_lines", 42, 100, 180, start)
        self.assertEqual(data, generate_sparse_stress("recorded_transaction_lines", 42, 100, 180, start))
        validation = generate_sparse_stress("recorded_transaction_lines", 43, 100, 180, start,
                                            partition="validation")
        self.assertFalse({row["variant_id"] for row in data["variants"]}
                         & {row["variant_id"] for row in validation["variants"]})
        for variant in data["variants"]:
            stock = variant["opening_stock"]
            for row in variant["days"]:
                stock += row["received_qty"] - row["units_sold"]
                self.assertEqual(stock, row["stock_end_of_day"])
                self.assertEqual(row["stockout"], stock == 0)
                self.assertEqual(row["units_sold"] + row["lost_demand"], row["latent_demand"])
        source, scenarios = simulated_series(data)
        windows, _ = make_windows(source, date.min, date.max, 28, False, True, True)
        zero_outcomes = {}
        for key, _, history, future in windows:
            if not any(row["units_sold"] for row in history) and len(future) >= 7:
                zero_outcomes.setdefault(scenarios[key], set()).add(sum(row[1] for row in future[:7]) > 0)
        self.assertEqual(zero_outcomes["retired"], {False})
        self.assertEqual(zero_outcomes["never_active"], {False})
        self.assertEqual(zero_outcomes["paused_then_resumes"], {False, True})
        self.assertEqual(zero_outcomes["renewal"], {False, True})
        models = {name: [ConstantModel()] * 3 for name in
                  ("synthetic_normalized", "real_normalized", "mixed_normalized",
                   "synthetic_log", "real_log", "mixed_log")}
        scores = score(windows, date.max, models, [ConstantModel()] * 3, scenarios, True,
                       extended_histories(windows, source, True), True, True)
        def result(scenario):
            return next(row for row in scores if row["method"] == "mean_28" and row["horizon"] == 7
                        and row["group"] == f"scenario-pattern:{scenario}:recent_zero_prior_positive")
        paused = result("paused_then_resumes")
        self.assertGreater(paused["positive_target_windows"], 0)
        self.assertLess(paused["positive_target_windows"], paused["count"])
        self.assertGreater(result("retired")["count"], 0)
        self.assertEqual(result("retired")["positive_target_windows"], 0)

    def test_features_use_history_only_and_preserve_unknown_stock(self):
        source = series([1] * 28 + [2] * 28)
        windows, _ = make_windows(source, date.min, date.max, 7, True, False)
        original = training_arrays(windows)
        history = windows[0][2]
        self.assertTrue(all(row["stockout"] is None for row in history))
        self.assertEqual(shape_features(history)[0], 1)
        source[("channel", "product")][28] = (date(2020, 1, 29), 100, None)
        modified, _ = make_windows(source, date.min, date.max, 7, True, False)
        np.testing.assert_array_equal(original[0], training_arrays(modified)[0])
        self.assertNotEqual(original[1][0][0], training_arrays(modified)[1][0][0])

    def test_zero_and_censored_histories_are_explicitly_excluded(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            shape_features([{"units_sold": 0, "stockout": None}] * 28)
        source = series([0] * 28 + [1] * 28)
        windows, counts = make_windows(source, date.min, date.max, 28, False, False)
        self.assertEqual(windows, [])
        self.assertEqual(counts["zero_history"], 1)
        simulated = series([1] * 56, False)
        simulated[("channel", "product")][0] = (date(2020, 1, 1), 1, True)
        windows, counts = make_windows(simulated, date.min, date.max, 28, True, True)
        self.assertEqual(windows, [])
        self.assertEqual(counts["censored_history"], 1)
        simulated[("channel", "product")][0] = (date(2020, 1, 1), 1, False)
        simulated[("channel", "product")][30] = (date(2020, 1, 31), 1, True)
        windows, counts = make_windows(simulated, date.min, date.max, 28, True, True)
        self.assertEqual(windows, [])
        self.assertEqual(counts["incomplete_or_censored_label"], 1)

    def test_training_labels_do_not_cross_cutoff(self):
        source = series([1] * 84)
        end = date(2020, 2, 25)
        before, _ = make_windows(source, date.min, end, 7, True, False)
        for index in range(56, 84):
            day, _, status = source[("channel", "product")][index]
            source[("channel", "product")][index] = (day, 999, status)
        after, _ = make_windows(source, date.min, end, 7, True, False)
        self.assertEqual(before, after)
        self.assertTrue(all(future[-1][0] <= end for _, _, _, future in before))

    def test_sparse_history_fallback_uses_only_previous_clean_days(self):
        source = series([1] * 56 + [0] * 28 + [1] * 28, False)
        key = ("channel", "product")
        origin = date(2020, 3, 25)
        windows, counts = make_windows(source, origin, origin, 28, False, True, True)
        self.assertEqual(counts["zero_history"], 1)
        self.assertEqual(counts["accepted"], 1)
        extended = extended_histories(windows, source, True)
        self.assertEqual(len(extended[0]), 84)
        models = {name: [ConstantModel()] * 3 for name in
                  ("synthetic_normalized", "real_normalized", "mixed_normalized",
                   "synthetic_log", "real_log", "mixed_log")}
        scores = score(windows, date.max, models, [ConstantModel()] * 3, {key: "steady"}, True, extended)
        def result(method):
            return next(row for row in scores if row["method"] == method
                        and row["horizon"] == 7 and row["group"] == "history:zero")
        self.assertEqual(result("mean_28")["bias"], -1)
        self.assertAlmostEqual(result("mean_extended")["bias"], -1 / 3)
        self.assertEqual(result("real_normalized")["bias"], result("mean_extended")["bias"])
        self.assertEqual(result("real_normalized_zero")["bias"], -1)
        self.assertEqual(result("real_log")["positive_target_windows"], 1)
        source[key][40] = (date(2020, 2, 10), 1, True)
        shortened = extended_histories(windows, source, True)
        self.assertEqual(len(shortened[0]), 43)
        source[key][40] = (date(2020, 2, 10), None, None)
        shortened_real = extended_histories(windows, source, False)
        self.assertEqual(len(shortened_real[0]), 43)
        source[key][-1] = (date(2020, 4, 21), 999, False)
        self.assertEqual(shortened_real, extended_histories(windows, source, False))
        with self.assertRaisesRegex(ValueError, "training cannot"):
            make_windows(source, origin, origin, 28, True, False, True)

    def test_log_and_linear_training_use_the_same_windows(self):
        windows, _ = make_windows(series([1] * 28 + [2] * 28), date.min, date.max, 28, True, False)
        with patch("direct_transfer.train_models", return_value=[ConstantModel()] * 3) as train:
            models, counts = fit_candidates(windows * 20, windows * 20, 42, include_log=True)
        self.assertEqual(len(models), 6)
        self.assertEqual(counts["windows_per_model"], 20)
        for linear, logarithmic in zip(train.call_args_list[:3], train.call_args_list[3:]):
            np.testing.assert_array_equal(linear.args[0], logarithmic.args[0])
            for raw, transformed in zip(linear.args[1], logarithmic.args[1]):
                np.testing.assert_allclose(np.log1p(raw), transformed)

    def test_log_labels_are_inverted_on_original_scale(self):
        future = [0] * 28
        for index in (0, 7, 14):
            future[index] = 2
        source = series([1] * 28 + future)
        windows, _ = make_windows(source, date.min, date.max, 28, False, False, True)
        extended = extended_histories(windows, source, False)
        models = {name: [ConstantModel()] * 3 for name in
                  ("synthetic_normalized", "real_normalized", "mixed_normalized")}
        models.update({name: [LogModel()] * 3 for name in ("synthetic_log", "real_log", "mixed_log")})
        scores = score(windows, date.max, models, [ConstantModel()] * 3,
                       {("channel", "product"): "high"}, False, extended)
        for horizon in (7, 14, 28):
            row = next(row for row in scores if row["method"] == "real_log"
                       and row["group"] == "all" and row["horizon"] == horizon)
            self.assertAlmostEqual(row["wape"], 0)
        self.assertEqual({row["method"] for row in scores}, set(SPARSE_METHODS))

    def test_latent_demand_is_never_read(self):
        start = date(2020, 1, 1)
        data = {"variants": [{"variant_id": "a", "scenario": "steady", "days": [
            {"date": (start + timedelta(days=i)).isoformat(), "units_sold": 1,
             "stockout": False, "latent_demand": 1} for i in range(56)
        ]}]}
        before, _ = simulated_series(data)
        for row in data["variants"][0]["days"]:
            row["latent_demand"] = 10000
        after, _ = simulated_series(data)
        self.assertEqual(before, after)

    def test_paired_metrics_and_validation_only_selection(self):
        source = series([1] * 56)
        windows, _ = make_windows(source, date.min, date.max, 28, False, False)
        models = {name: [ConstantModel()] * 3 for name in
                  ("synthetic_normalized", "real_normalized", "mixed_normalized")}
        groups = {("channel", "product"): "high"}
        validation = score(windows, date.max, models, [ConstantModel()] * 3, groups, False)
        selected = choose_validation(validation)
        source[("channel", "product")][-1] = (date(2020, 2, 25), 999, None)
        test, _ = make_windows(source, date.min, date.max, 28, False, False)
        modified_test = score(test, date.max, models, [ConstantModel()] * 3, groups, False)
        self.assertNotEqual(validation, modified_test)
        self.assertEqual(selected, choose_validation(validation))
        for horizon in (7, 14, 28):
            rows = [row for row in validation if row["horizon"] == horizon and row["group"] == "all"]
            self.assertEqual({row["method"] for row in rows}, set(METHODS))
            self.assertEqual({row["count"] for row in rows}, {1})
        all_7 = [row for row in validation if row["horizon"] == 7 and row["group"] == "all"]
        all_7[0]["count"] = 0
        with self.assertRaisesRegex(ValueError, "comparable"):
            choose_validation(validation)

    def test_end_to_end_test_product_does_not_change_training_or_selection(self):
        target = "recorded_transaction_lines"
        products = {split: [] for split in ("train", "validation", "test")}
        for index in range(1000):
            product = str(index)
            _, split = source_split(target, product)
            if len(products[split]) < 6:
                products[split].append(product)
            if all(len(items) == 6 for items in products.values()):
                break
        self.assertTrue(all(len(items) == 6 for items in products.values()))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            data.mkdir()
            start = date(2020, 1, 1)

            def write_input(test_value):
                with (data / "daily.csv").open("w", encoding="utf-8", newline="") as output:
                    writer = csv.writer(output)
                    writer.writerow(["channel", "article_id", "date", "transaction_lines"])
                    for split, ids in products.items():
                        for product in ids:
                            for index in range(182):
                                day = start + timedelta(days=index)
                                value = test_value if split == "test" else 1
                                writer.writerow(["1", product, day.isoformat(), value])
                with (data / "strata.csv").open("w", encoding="utf-8", newline="") as output:
                    writer = csv.writer(output)
                    writer.writerow(["channel", "series_id", "stratum"])
                    for ids in products.values():
                        writer.writerows([["1", product, "high"] for product in ids])
                manifest = {
                    "dataset": "fixture", "target": target,
                    "train_end": "2020-03-31", "validation_end": "2020-05-15",
                    "test_end": "2020-06-30", "limitations": [],
                    "missing_and_zero_policy": "fixture",
                    "normalized_sha256": file_hash(data / "daily.csv"),
                    "strata_sha256": file_hash(data / "strata.csv"),
                }
                (data / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                profile_path = root / "profiles.json"
                profile_path.write_text(json.dumps(extract(data)), encoding="utf-8")
                return profile_path

            metadata = {"model_version": "fixture", "checksums": {}}
            with patch("direct_transfer.load_model", return_value=(metadata, [ConstantModel()] * 3)):
                before = run(data, write_input(1), root, root / "before", 42, 30, 20, 112)
                after = run(data, write_input(20), root, root / "after", 42, 30, 20, 112)
                sparse_after = run(data, root / "profiles.json", root, root / "sparse-after",
                                   42, 30, 20, 112, True)
                sparse_before = run(data, write_input(1), root, root / "sparse-before",
                                    42, 30, 20, 112, True)
                stress_control = run(data, root / "profiles.json", root, root / "stress-control",
                                     42, 30, 20, 168, True)
                stress = run(data, root / "profiles.json", root, root / "stress",
                             42, 30, 20, 168, True, True)
                sparse_val = run(data, root / "profiles.json", root, root / "sparse-val",
                                 42, 30, 20, 168, True, True, True, 100)
                sparse_val_after = run(data, write_input(20), root, root / "sparse-val-after",
                                       42, 30, 20, 168, True, True, True, 100)
            self.assertEqual(before["training_windows"], after["training_windows"])
            self.assertEqual(before["simulated_validation"], after["simulated_validation"])
            self.assertEqual(before["real_validation"], after["real_validation"])
            self.assertEqual(before["validation_selection"], after["validation_selection"])
            self.assertNotEqual(before["real_test"], after["real_test"])
            self.assertEqual(before["training_windows"]["windows_per_model"],
                             2 * before["training_windows"]["mixed_windows_per_domain"])
            self.assertEqual(sparse_before["validation_selection"], sparse_after["validation_selection"])
            self.assertEqual(sparse_before["simulated_validation"], sparse_after["simulated_validation"])
            self.assertNotEqual(sparse_before["real_test"], sparse_after["real_test"])
            self.assertIn("Original baselines and the fixed model use 28 days; extended baselines use up to 84 days.",
                          sparse_before["limitations"])
            self.assertEqual(stress_control["validation_selection"], stress["validation_selection"])
            self.assertEqual(stress_control["training_windows"], stress["training_windows"])
            self.assertEqual(stress_control["simulated_validation"],
                             [row for row in stress["simulated_validation"] if not row["group"].startswith("pattern:")])
            self.assertTrue(any(row["group"].startswith("pattern:") and row["count"] > 0
                                for row in stress["simulated_sparse_stress"]))
            self.assertEqual(stress["validation_selection"], sparse_val["validation_selection"])
            self.assertEqual(stress["training_windows"], sparse_val["training_windows"])
            self.assertEqual(stress["simulated_sparse_stress"], sparse_val["simulated_sparse_stress"])
            self.assertNotEqual(sparse_val["sparse_validation"]["seed"], sparse_val["sparse_stress"]["seed"])
            self.assertEqual(sparse_val["sparse_validation"]["selections"],
                             sparse_val_after["sparse_validation"]["selections"])
            self.assertEqual(sparse_val["simulated_sparse_validation"],
                             sparse_val_after["simulated_sparse_validation"])
            self.assertNotEqual(sparse_val["real_test"], sparse_val_after["real_test"])
            self.assertTrue(any(row["group"] == "history:zero" and row["positive_target_windows"] > 0
                                and row["positive_target_series"] > 0
                                and row["zero_target_series"] > 0
                                for row in sparse_val["simulated_sparse_validation"]))


if __name__ == "__main__":
    unittest.main()
