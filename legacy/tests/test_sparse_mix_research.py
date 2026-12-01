import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np

from aligned_benchmark import score
from hm_data import file_hash
from proxy_synthetic import STRESS_SCENARIOS, generate_sparse_stress
from sparse_mix_research import (
    compare_selection, quarter_mixed_batch, robust_select, run, scenario_sensitivity, select, training_batches,
)


class ConstantModel:
    def __init__(self, value=1):
        self.value = value

    def predict(self, features, num_threads=1):
        return np.full(len(features), self.value)


class SparseMixResearchTests(unittest.TestCase):
    def test_matched_sampling_is_reproducible_without_replacement(self):
        regular = [(("regular", str(i)), i, [], []) for i in range(25)]
        sparse = [(("sparse", str(i)), i, [], []) for i in range(20)]
        first, mixed, info = training_batches(regular, sparse, 42)
        self.assertEqual((first, mixed, info), training_batches(regular, sparse, 42))
        self.assertEqual(len(first), 24)
        self.assertEqual(len(mixed), 24)
        self.assertEqual(mixed[:12], first[:12])
        self.assertEqual(len({item[0] for item in mixed[12:]}), 12)
        self.assertEqual(info["augmented_sparse_windows"], 12)
        with self.assertRaisesRegex(ValueError, "not enough"):
            training_batches(regular, [], 42)

    def test_quarter_mix_has_equal_budget_and_nested_samples(self):
        regular = [(("regular", str(i)), i, [], []) for i in range(27)]
        sparse = [(("sparse", str(i)), i, [], []) for i in range(20)]
        base, half, _ = training_batches(regular, sparse, 42)
        quarter, info = quarter_mixed_batch(base, half)
        self.assertEqual(len(quarter), 26)
        self.assertEqual(info["sparse_windows"], 6)
        self.assertEqual(info["regular_windows"], 20)
        self.assertEqual(quarter[:20], base[:20])
        self.assertEqual(quarter[20:], half[13:19])
        with self.assertRaisesRegex(ValueError, "matched"):
            quarter_mixed_batch(base, half[:-1])

    def test_outcome_groups_are_diagnostic_and_keep_zero_total_undefined_wape(self):
        history = [{"units_sold": 0, "stockout": False} for _ in range(28)]
        start = date(2025, 1, 1)
        positive = [(start + timedelta(days=i), 1 if i == 2 else 0, False) for i in range(29)]
        zero = [(day, 0, False) for day, _, _ in positive]
        candidates = [(("s", "a"), start, history, positive), (("s", "b"), start, history, zero)]
        rows = score(candidates, positive[-1][0], {}, {("s", "a"): "x", ("s", "b"): "x"}, True,
                     outcome_groups=True)
        def find(group):
            return next(row for row in rows if row["policy"] == "next_day" and row["horizon"] == 7
                        and row["method"] == "mean_28" and row["group"] == group)
        self.assertEqual(find("history:zero/target:positive")["actual_total"], 1)
        self.assertEqual(find("history:zero/target:zero")["count"], 1)
        self.assertIsNone(find("history:zero/target:zero")["wape"])

    def test_error_breakdown_separates_over_and_under_without_cancelling(self):
        history = [{"units_sold": 0, "stockout": False} for _ in range(28)]
        start = date(2025, 1, 1)
        positive = [(start + timedelta(days=i), 4 if i == 2 else 0, False) for i in range(29)]
        zero = [(day, 0, False) for day, _, _ in positive]
        candidates = [(("s", "a"), start, history, positive), (("s", "b"), start, history, zero)]
        models = {"linear": {policy: [ConstantModel()] * 3 for policy in ("operational", "next_day")}}
        rows = score(candidates, positive[-1][0], models, {("s", "a"): "x", ("s", "b"): "x"}, True,
                     error_breakdown=True)
        row = next(row for row in rows if row["policy"] == "next_day" and row["horizon"] == 7
                   and row["method"] == "linear" and row["group"] == "all")
        self.assertEqual(row["mean_overprediction"], 0.5)
        self.assertEqual(row["mean_underprediction"], 1.5)
        self.assertEqual(row["mae"], 2)

    def test_adaptive_gate_uses_observed_active_days_and_transforms_experts(self):
        start = date(2025, 1, 1)
        future = [(start + timedelta(days=i), 0, False) for i in range(29)]
        histories = [[{"units_sold": int(i < active), "stockout": False} for i in range(28)]
                     for active in (0, 1, 2)]
        candidates = [(("s", str(i)), start, history, future) for i, history in enumerate(histories)]
        regular = {policy: [ConstantModel(2)] * 3 for policy in ("operational", "next_day")}
        sparse = {policy: [ConstantModel(np.log1p(5))] * 3 for policy in ("operational", "next_day")}
        gates = {"gate": ("linear", regular, "log", sparse, 1)}
        rows = score(candidates, future[-1][0], {}, {("s", str(i)): "x" for i in range(3)}, True,
                     error_breakdown=True, adaptive_models=gates)
        row = next(row for row in rows if row["policy"] == "next_day" and row["horizon"] == 7
                   and row["group"] == "all" and row["method"] == "gate")
        self.assertAlmostEqual(row["mae"], 4)
        self.assertEqual(row["expert_routes"], {"sparse": 2, "regular": 1})
        self.assertAlmostEqual(row["mean_overprediction"], 4)
        with self.assertRaisesRegex(ValueError, "threshold"):
            score(candidates, future[-1][0], {}, {}, True,
                  adaptive_models={"gate": ("linear", regular, "log", sparse, 29)})

    def test_validation_balances_both_outcomes_and_rejects_missing_support(self):
        normal, sparse = [], []
        methods = ("regular:linear", "augmented:linear")
        for policy in ("operational", "next_day"):
            for horizon in (7, 14, 28):
                for method, ordinary, positive, zero in (
                        (methods[0], 0.3, 0.9, 5.0), (methods[1], 0.4, 0.5, 1.0)):
                    base = {"policy": policy, "horizon": horizon, "method": method,
                            "count": 30, "series": 6, "origin_dates": 3}
                    normal.append({**base, "group": "all", "wape": ordinary, "actual_total": 150})
                    sparse.append({**base, "group": "history:zero/target:positive", "wape": positive,
                                   "mae": positive * 5, "actual_total": 150})
                    sparse.append({**base, "group": "history:zero/target:zero", "wape": None,
                                   "mae": zero, "actual_total": 0})
        self.assertEqual(select(normal, sparse, methods)["method"], "augmented:linear")
        self.assertEqual(select(normal, sparse[:-1], methods)["status"], "insufficient_support")
        sparse[-1]["count"] = 29
        with self.assertRaisesRegex(ValueError, "support differs"):
            select(normal, sparse, methods)
        for row in sparse:
            if row["policy"] == "next_day" and row["horizon"] == 28 and row["group"].endswith("target:zero"):
                row["count"] = 19
        self.assertEqual(select(normal, sparse, methods)["status"], "insufficient_support")

    def test_balanced_validation_includes_sparse_history_and_requires_support(self):
        normal, sparse = [], []
        methods = ("old", "new")
        for policy in ("operational", "next_day"):
            for horizon in (7, 14, 28):
                for method, original, extra in (("old", 0.1, 5.0), ("new", 0.3, 0.2)):
                    base = {"policy": policy, "horizon": horizon, "method": method,
                            "count": 30, "series": 6, "origin_dates": 3, "actual_total": 150}
                    normal.append({**base, "group": "all", "wape": original})
                    sparse.extend((
                        {**base, "group": "history:zero/target:positive", "wape": original},
                        {**base, "group": "history:zero/target:zero", "mae": original * 5, "actual_total": 0},
                        {**base, "group": "all", "wape": extra},
                        {**base, "group": "history:positive", "wape": extra},
                    ))
        self.assertEqual(select(normal, sparse, methods)["method"], "old")
        result = select(normal, sparse, methods, balanced=True)
        self.assertEqual(result["method"], "new")
        self.assertAlmostEqual(result["validation_objective"]["old"], 2.06)
        weighted = select(normal, sparse, methods, balanced=True,
                          component_weights=(0.99, 0.0025, 0.0025, 0.0025, 0.0025))
        self.assertEqual(weighted["method"], "old")
        self.assertAlmostEqual(weighted["validation_objective"]["old"], 0.1245)
        with self.assertRaisesRegex(ValueError, "component weights"):
            select(normal, sparse, methods, balanced=True, component_weights=(0.5,) * 5)
        self.assertEqual(len(result["support"]), 6)
        self.assertEqual(select(normal, sparse[:-1], methods, balanced=True)["status"], "insufficient_support")
        for row in sparse:
            if row["policy"] == "next_day" and row["horizon"] == 28 and row["group"] == "history:positive":
                row["series"] = 4
        self.assertEqual(select(normal, sparse, methods, balanced=True)["status"], "insufficient_support")
        sparse[-1]["series"] = 6
        with self.assertRaisesRegex(ValueError, "support differs"):
            select(normal, sparse, methods, balanced=True)
        for row in sparse:
            if row["policy"] == "next_day" and row["horizon"] == 28 and row["group"] == "history:positive":
                row["series"] = 6
                row["actual_total"] = 0
                row["wape"] = None
        self.assertEqual(select(normal, sparse, methods, balanced=True)["status"], "insufficient_support")

    def test_scenario_reweighting_uses_mean_errors_and_checks_support(self):
        rows = []
        for i, scenario in enumerate(STRESS_SCENARIOS):
            for method, over, under in (("a", 1, 2 if i == 0 else 0), ("b", 2, 0)):
                rows.append({"policy": "next_day", "horizon": 7, "group": f"group:{scenario}",
                             "method": method, "count": 20, "series": 5, "origin_dates": 3,
                             "actual_total": 40 if i == 0 else 0,
                             "mean_overprediction": over, "mean_underprediction": under})
        mixtures = {"uniform": dict.fromkeys(STRESS_SCENARIOS, 0.2)}
        def result(data):
            return next(row for row in scenario_sensitivity(data, ("a", "b"), mixtures)
                        if row["policy"] == "next_day" and row["horizon"] == 7 and row["method"] == "a")
        row = result(rows)
        self.assertEqual(row["status"], "ok")
        self.assertAlmostEqual(row["mean_actual"], 0.4)
        self.assertAlmostEqual(row["mean_overprediction"], 1)
        self.assertAlmostEqual(row["mean_underprediction"], 0.4)
        self.assertAlmostEqual(row["wape"], 3.5)
        self.assertEqual(result(rows[:-1])["status"], "insufficient_support")
        rows[-1]["series"] = 4
        with self.assertRaisesRegex(ValueError, "support differs"):
            result(rows)
        rows[-1]["series"] = 5
        for item in rows:
            item["actual_total"] = 0
        self.assertEqual(result(rows)["status"], "zero_actual")
        self.assertIsNone(result(rows)["wape"])
        with self.assertRaisesRegex(ValueError, "scenario weights"):
            scenario_sensitivity(rows, ("a", "b"), {"bad": {STRESS_SCENARIOS[0]: 1}})

    def test_balanced_mode_requires_adaptive_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "requires adaptive"):
                run(root, root / "profiles.json", root / "models", root / "out.json", 42,
                    balanced_validation=True)

    def test_robust_selection_minimizes_worst_validation_regret_and_requires_scenario_support(self):
        normal, sparse = [], []
        methods = ("a", "b", "c")
        for policy in ("operational", "next_day"):
            for horizon in (7, 14, 28):
                for method, ordinary, error in (("a", 0.0, 0.4), ("b", 1.0, 0.1), ("c", 0.5, 0.25)):
                    base = {"policy": policy, "horizon": horizon, "method": method,
                            "count": 30, "series": 6, "origin_dates": 3, "actual_total": 30}
                    normal.append({**base, "group": "all", "wape": ordinary})
                    sparse.extend((
                        {**base, "group": "history:zero/target:positive", "wape": error},
                        {**base, "group": "history:zero/target:zero", "mae": error, "actual_total": 0},
                        {**base, "group": "all", "wape": error},
                        {**base, "group": "history:positive", "wape": error},
                    ))
                    for scenario in STRESS_SCENARIOS:
                        sparse.append({**base, "group": f"group:{scenario}",
                                       "mean_overprediction": error, "mean_underprediction": 0})

        result = robust_select(normal, sparse, methods)
        self.assertEqual(result["method"], "c")
        self.assertAlmostEqual(result["max_regret"]["c"], 0.11)
        self.assertEqual(len(result["validation_objective"]["c"]), 9)
        scenario_row = next(row for row in sparse if row["method"] == "b"
                            and row["policy"] == "next_day" and row["horizon"] == 7
                            and row["group"] == f"group:{STRESS_SCENARIOS[0]}")
        scenario_row["mean_overprediction"] = 1.0
        changed = robust_select(normal, sparse, methods)
        self.assertNotEqual(changed["validation_objective"]["b"]["balanced/uniform"],
                            result["validation_objective"]["b"]["balanced/uniform"])
        scenario_row["mean_overprediction"] = float("nan")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            robust_select(normal, sparse, methods)
        scenario_row["mean_overprediction"] = 0.1
        scenario_rows = [row for row in sparse if row["group"].startswith("group:")]
        for row in scenario_rows:
            row["actual_total"] = 0
        zero_actual = robust_select(normal, sparse, methods)
        self.assertEqual(zero_actual["status"], "insufficient_support")
        self.assertIn("zero_actual", zero_actual["reason"])
        for row in scenario_rows:
            row["actual_total"] = 30
        sparse.remove(scenario_row)
        unsupported = robust_select(normal, sparse, methods)
        self.assertEqual(unsupported["status"], "insufficient_support")
        self.assertIsNone(unsupported["method"])

    def test_robust_mode_requires_sensitivity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "requires sensitivity"):
                run(root, root / "profiles.json", root / "models", root / "out.json", 42,
                    robust_selection=True)

    def test_matched_family_and_batch_choices_use_validation_only(self):
        normal, sparse = [], []
        models = {"regular": {"linear": None, "log": None}, "augmented": {"linear": None, "log": None}}
        objective = {"regular:linear": 0.1, "regular:log": 0.5,
                     "augmented:linear": 0.8, "augmented:log": 0.2}
        for policy in ("operational", "next_day"):
            for horizon in (7, 14, 28):
                for method, value in objective.items():
                    base = {"policy": policy, "horizon": horizon, "method": method,
                            "count": 30, "series": 6, "origin_dates": 3}
                    normal.append({**base, "group": "all", "wape": value, "actual_total": 150})
                    sparse.append({**base, "group": "history:zero/target:positive", "wape": value,
                                   "actual_total": 150})
                    sparse.append({**base, "group": "history:zero/target:zero", "mae": value * 5,
                                   "actual_total": 0})
        result = compare_selection(normal, sparse, models)
        self.assertEqual(result["by_batch"]["regular"]["method"], "regular:linear")
        self.assertEqual(result["by_batch"]["augmented"]["method"], "augmented:log")
        self.assertEqual(result["matched_family"], "log")
        self.assertEqual(compare_selection(normal, sparse[:-1], models)["status"], "insufficient_support")

    def test_common_family_accounts_for_quarter_batch(self):
        normal, sparse = [], []
        models = {batch: {"linear": None, "log": None} for batch in ("regular", "augmented", "quarter")}
        objective = {"regular:linear": 0.1, "regular:log": 0.4,
                     "augmented:linear": 0.1, "augmented:log": 0.4,
                     "quarter:linear": 1.0, "quarter:log": 0.2}
        for policy in ("operational", "next_day"):
            for horizon in (7, 14, 28):
                for method, value in objective.items():
                    base = {"policy": policy, "horizon": horizon, "method": method,
                            "count": 30, "series": 6, "origin_dates": 3}
                    normal.append({**base, "group": "all", "wape": value, "actual_total": 150})
                    sparse.append({**base, "group": "history:zero/target:positive", "wape": value,
                                   "actual_total": 150})
                    sparse.append({**base, "group": "history:zero/target:zero", "mae": value * 5,
                                   "actual_total": 0})
        result = compare_selection(normal, sparse, models)
        self.assertEqual(result["matched_family"], "log")
        self.assertEqual(result["by_batch"]["quarter"]["method"], "quarter:log")

    def test_sparse_partitions_keep_existing_ids_and_distinct_training_ids(self):
        args = ("recorded_purchase_events", 1, 5, 168, date(2025, 1, 1))
        train = generate_sparse_stress(*args, partition="training")
        validation = generate_sparse_stress(*args, partition="validation")
        stress = generate_sparse_stress(*args, partition="stress")
        self.assertTrue(train["variants"][0]["variant_id"].startswith("sparse-training-"))
        self.assertTrue(validation["variants"][0]["variant_id"].startswith("sparse-validation-"))
        self.assertTrue(stress["variants"][0]["variant_id"].startswith("stress-"))

    def test_test_outcomes_do_not_change_model_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models = root / "model"
            models.mkdir()
            for name in ("manifest.json", "daily.csv", "strata.csv", "profiles.json"):
                (root / name).write_text(name, encoding="utf-8")
            model_names = [f"{prefix}{i}.txt" for prefix in ("segment-", "next-day-segment-") for i in range(3)]
            for name in model_names:
                (models / name).write_text(name, encoding="utf-8")
            metadata = {"model_version": "fixture", "impute_censored_history": True,
                        "checksums": {name: file_hash(models / name) for name in model_names}}
            (models / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
            manifest = {"target": "recorded_purchase_events",
                        "normalized_sha256": file_hash(root / "daily.csv"),
                        "strata_sha256": file_hash(root / "strata.csv")}

            def regular(*args, **kwargs):
                start = date(2025, 1, 1)
                return {"variants": [{"variant_id": f"regular-{i}", "scenario": "x", "days": [
                    {"date": (start + timedelta(days=j)).isoformat(), "units_sold": 1 + j % 3, "stockout": False}
                    for j in range(180)]} for i in range(50)]}

            def sparse_factory(multiplier):
                def sparse(target, seed, count, days, start, partition):
                    return {"variants": [{"variant_id": f"{partition}-{i}",
                                          "scenario": STRESS_SCENARIOS[i % len(STRESS_SCENARIOS)], "days": [
                        {"date": (start + timedelta(days=j)).isoformat(),
                         "units_sold": (multiplier if partition == "stress" else 1)
                         if i % 2 == 0 and j in ((31, 87, 143) if i % 4 == 0
                                                  else (31, 59, 87, 115, 143)) else 0,
                         "stockout": False} for j in range(days)]} for i in range(count)]}
                return sparse

            def execute(multiplier, name):
                with patch("sparse_mix_research.load_transfer_inputs", return_value=(manifest, {}, {}, {}, {})), \
                     patch("sparse_mix_research.load_model", return_value=(metadata, [ConstantModel()] * 3)), \
                     patch("sparse_mix_research.load_next_day_model", return_value=[ConstantModel()] * 3), \
                     patch("sparse_mix_research.generate", side_effect=regular), \
                     patch("sparse_mix_research.generate_sparse_stress", side_effect=sparse_factory(multiplier)):
                    return run(root, root / "profiles.json", models, root / name, 42, 50, 50, 180,
                               adaptive_history=True, balanced_validation=True, sensitivity=True,
                               robust_selection=True)

            before, after = execute(1, "one.json"), execute(5, "two.json")
            self.assertEqual(before["selection"]["status"], "selected")
            self.assertEqual(before["training"], after["training"])
            self.assertEqual(before["validation"], after["validation"])
            self.assertEqual(before["selection"], after["selection"])
            self.assertEqual(before["paired_comparison"]["by_batch"], after["paired_comparison"]["by_batch"])
            self.assertEqual(before["paired_comparison"]["matched_family"],
                             after["paired_comparison"]["matched_family"])
            self.assertEqual(before["adaptive_history"]["validation"], after["adaptive_history"]["validation"])
            self.assertEqual(before["adaptive_history"]["gate_selection"],
                             after["adaptive_history"]["gate_selection"])
            self.assertEqual(before["adaptive_history"]["combined_selection"],
                             after["adaptive_history"]["combined_selection"])
            self.assertEqual(before["adaptive_history"]["balanced_validation"],
                             after["adaptive_history"]["balanced_validation"])
            self.assertEqual(before["adaptive_history"]["sensitivity"]["weight_schemes"],
                             after["adaptive_history"]["sensitivity"]["weight_schemes"])
            self.assertEqual(before["adaptive_history"]["robust_selection"],
                             after["adaptive_history"]["robust_selection"])
            self.assertEqual(before["adaptive_history"]["robust_selection"]["status"], "selected")
            self.assertTrue(all(row["status"] == "ok"
                                for row in before["adaptive_history"]["sensitivity"]["scenario_test"]))
            balanced = before["adaptive_history"]["balanced_validation"]
            for kind in ("single", "gate", "combined"):
                self.assertEqual(balanced[kind]["status"], "selected")
            self.assertEqual(before["adaptive_history"]["gate_selection"]["status"], "selected")
            for domain in ("regular", "sparse"):
                name = before["adaptive_history"]["gate_selection"]["method"]
                rows = before["adaptive_history"]["test"][domain]
                self.assertTrue(any(row["method"] == name for row in rows))
                for kind in ("single", "gate", "combined"):
                    self.assertTrue(any(row["method"] == balanced[kind]["method"] for row in rows))
                for scheme in before["adaptive_history"]["sensitivity"]["weight_schemes"].values():
                    self.assertTrue(any(row["method"] == scheme["selection"]["method"] for row in rows))
                robust_method = before["adaptive_history"]["robust_selection"]["method"]
                self.assertTrue(any(row["method"] == robust_method for row in rows))
            self.assertNotEqual(before["adaptive_history"]["test"]["sparse"],
                                after["adaptive_history"]["test"]["sparse"])
            for domain in ("regular", "sparse"):
                rows = before["paired_comparison"]["test"][domain]
                family = before["paired_comparison"]["matched_family"]
                for batch in ("regular", "quarter", "augmented"):
                    self.assertTrue(any(row["method"] == f"{batch}:{family}" for row in rows))
            self.assertNotEqual(before["test"]["sparse"], after["test"]["sparse"])


if __name__ == "__main__":
    unittest.main()
