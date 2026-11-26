import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

from hybrid_experiment import METHODS, fit_candidates, run, score, select_validation, verify_disjoint
from proxy_synthetic import generate as generate_proxy
from synthetic import generate as generate_original


def fixture_profiles():
    return {
        "source_target": "recorded_purchase_events",
        "profiles": {split: [{"product_hash": split, "weekday_factors": [1] * 7}]
                     for split in ("train", "validation", "test")},
    }


class HybridExperimentTests(unittest.TestCase):
    def test_rejects_source_product_leakage(self):
        profiles = fixture_profiles()
        profiles["profiles"]["test"][0]["product_hash"] = "train"
        with self.assertRaisesRegex(ValueError, "overlap"):
            verify_disjoint(profiles)

    def test_equal_training_windows_and_no_latent_training_labels(self):
        start = date(2025, 1, 1)
        original = generate_original(1, 20, 84, start)
        proxy = generate_proxy(fixture_profiles(), "train", 2, 20, 84, start)
        models, counts = fit_candidates(original, proxy, 3)
        self.assertEqual(set(models), set(METHODS[3:]))
        self.assertEqual(counts["windows_per_model"], counts["mixed_windows_per_source"] * 2)
        before = score(proxy, models)
        for variant in proxy["variants"]:
            for row in variant["days"]:
                row["latent_demand"] += 5000
        retrained, _ = fit_candidates(original, proxy, 3)
        after = score(proxy, retrained)
        self.assertEqual([x for x in before if x["target"] == "observed_uncensored"],
                         [x for x in after if x["target"] == "observed_uncensored"])
        self.assertNotEqual([x for x in before if x["target"] == "latent"],
                            [x for x in after if x["target"] == "latent"])

    def test_validation_selection_fails_for_incomplete_or_unmatched_candidates(self):
        rows = [{"method": method, "horizon": 7, "scenario": "all",
                 "target": "observed_uncensored", "wape": 0.1 if method == "ses" else 0.5,
                 "count": 10} for method in METHODS]
        self.assertEqual(select_validation(rows)["method"], "ses")
        rows[-1]["count"] = 9
        with self.assertRaisesRegex(ValueError, "same windows"):
            select_validation(rows)
        rows.pop()
        with self.assertRaisesRegex(ValueError, "every method"):
            select_validation(rows)

    def test_test_profiles_cannot_affect_training_or_validation_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "profiles.json"
            profiles = fixture_profiles()
            profiles["source_train_end"] = "2020-01-01"
            profiles["limitations"] = []
            path.write_text(json.dumps(profiles), encoding="utf-8")
            before = run(path, root / "before", 42, 30, 20, 112)
            profiles["profiles"]["test"][0]["weekday_factors"] = [7, 0, 0, 0, 0, 0, 0]
            path.write_text(json.dumps(profiles), encoding="utf-8")
            after = run(path, root / "after", 42, 30, 20, 112)
            self.assertEqual(before["training_windows"], after["training_windows"])
            self.assertEqual(before["source_validation"], after["source_validation"])
            self.assertEqual(before["validation_selection"], after["validation_selection"])
            self.assertNotEqual(before["source_test"], after["source_test"])


if __name__ == "__main__":
    unittest.main()
