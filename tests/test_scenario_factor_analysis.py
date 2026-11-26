import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

from scenario_factor_analysis import analyze, run


def source_profiles():
    profile = {
        "product_hash": "hashed-product",
        "weekday_factors": [1.0] * 7,
        "active_day_rate": 1.0,
        "positive_day_coefficient_of_variation": 0.0,
        "active_to_zero_probability": 0.0,
        "zero_to_active_probability": None,
        "second_half_to_first_half_ratio": 1.0,
    }
    return {
        "version": 3,
        "source_target": "recorded_transaction_lines",
        "source_daily_sha256": "source-daily-hash",
        "profiles": {split: [profile] for split in ("train", "validation", "test")},
    }


def scenario_policy():
    return {
        "policy_version": 2,
        "policy_status": "illustrative_assumptions_not_calibrated",
        "events": [{
            "event_id": "promotion",
            "event_type": "promotion",
            "event_date": "2025-01-02",
            "date_basis": "test fixture",
            "pre_days": 1,
            "event_days": 1,
            "post_days": 1,
            "store_closed_offsets": [],
            "category_effects": {
                "clothing": {
                    "low": {"pre": 1.0, "during": 1.1, "post": 0.9},
                    "base": {"pre": 1.0, "during": 1.2, "post": 0.8},
                    "high": {"pre": 1.0, "during": 1.3, "post": 0.7},
                },
            },
        }],
        "lifecycle": {
            "initial_age_days": {"min": 0, "max": 0},
            "phases": [
                {
                    "phase_id": "launch",
                    "duration_days": 2,
                    "category_effects": {
                        "clothing": {
                            "low": {"launch": 0.9},
                            "base": {"launch": 1.0},
                            "high": {"launch": 1.1},
                        },
                    },
                },
                {
                    "phase_id": "mature",
                    "duration_days": None,
                    "category_effects": {
                        "clothing": {
                            "low": {"mature": 0.9},
                            "base": {"mature": 1.0},
                            "high": {"mature": 1.1},
                        },
                    },
                },
            ],
        },
    }


class ScenarioFactorAnalysisTests(unittest.TestCase):
    def test_paired_effects_and_report_provenance(self):
        profiles, policy = source_profiles(), scenario_policy()
        report = analyze(
            profiles, policy, [42, 43], "test", 2, 2, 4, date(2025, 1, 1)
        )
        self.assertEqual(
            report["experiment_design"], "paired_one_factor_and_pairwise_interaction"
        )
        self.assertEqual(report["category_mapping"], "clothing")
        self.assertEqual(report["seeds"], [42, 43])
        self.assertEqual(report["driver_ids"], ["promotion", "lifecycle"])
        self.assertEqual(len(report["per_seed"]), 2)
        self.assertEqual(len(report["driver_effects"]), 6)
        self.assertEqual(report["interaction_level"], "high")
        self.assertEqual(len(report["pairwise_interactions"]), 1)
        self.assertEqual(
            {effect["seed_count"] for effect in report["driver_effects"]}, {2}
        )
        for seed_result in report["per_seed"]:
            self.assertEqual(len(seed_result["comparisons"]), 6)
            self.assertEqual(len(seed_result["pairwise_interactions"]), 1)
            for comparison in seed_result["comparisons"]:
                self.assertEqual(
                    comparison["metrics"]["units_sold"]
                    + comparison["metrics"]["lost_stockout_units"]
                    + comparison["metrics"]["lost_closed_store_units"],
                    comparison["metrics"]["latent_demand_units"],
                )
            interaction = seed_result["pairwise_interactions"][0]
            promotion = next(
                item for item in seed_result["comparisons"]
                if item["driver"] == "promotion" and item["level"] == "high"
            )
            lifecycle = next(
                item for item in seed_result["comparisons"]
                if item["driver"] == "lifecycle" and item["level"] == "high"
            )
            for metric in ("latent_demand_units", "units_sold"):
                expected = (
                    interaction["combined_delta_vs_baseline"][metric]["absolute"]
                    - promotion["delta_vs_baseline"][metric]["absolute"]
                    - lifecycle["delta_vs_baseline"][metric]["absolute"]
                )
                self.assertEqual(
                    interaction["interaction_contrast_from_additive"][metric]["absolute"],
                    expected,
                )

    def test_run_writes_report_and_refuses_to_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profiles_path = root / "profiles.json"
            policy_path = root / "policy.json"
            output = root / "factor-report.json"
            profiles_path.write_text(json.dumps(source_profiles()), encoding="utf-8")
            policy_path.write_text(json.dumps(scenario_policy()), encoding="utf-8")
            report = run(
                profiles_path, policy_path, output, [42], "test", 1, 1, 4,
                date(2025, 1, 1),
            )
            saved = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(saved, report)
            self.assertTrue(report["profiles_sha256"])
            self.assertTrue(report["scenario_policy_sha256"])
            with self.assertRaises(FileExistsError):
                run(
                    profiles_path, policy_path, output, [42], "test", 1, 1, 4,
                    date(2025, 1, 1),
                )


if __name__ == "__main__":
    unittest.main()
