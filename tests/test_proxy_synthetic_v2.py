import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

from proxy_synthetic_v2 import generate, run


def source_profiles():
    profile = {
        "product_hash": "hashed-product",
        "weekday_factors": [1.0] * 7,
        "active_day_rate": 1.0,
        "coefficient_of_variation": 0.0,
        "positive_day_coefficient_of_variation": 0.0,
        "active_to_zero_probability": 0.0,
        "zero_to_active_probability": None,
        "max_zero_run_days": 0,
        "second_half_to_first_half_ratio": 1.0,
    }
    return {
        "version": 3,
        "source_target": "recorded_transaction_lines",
        "source_daily_sha256": "source-daily-hash",
        "profiles": {
            split: [profile]
            for split in ("train", "validation", "test")
        },
    }


def calendar_policy():
    return {
        "policy_version": 1,
        "policy_status": "illustrative_assumptions_not_calibrated",
        "event_id": "tet",
        "event_date": "2025-02-10",
        "pre_days": 3,
        "event_days": 2,
        "post_days": 2,
        "store_closed_offsets": [0],
        "category_effects": {
            "clothing": {
                "low": {"pre": 1.0, "during": 1.0, "post": 1.0},
                "base": {"pre": 1.25, "during": 1.0, "post": 0.75},
                "high": {"pre": 1.5, "during": 1.0, "post": 0.5},
            },
            "cosmetics": {
                scenario: {"pre": 1.0, "during": 1.0, "post": 1.0}
                for scenario in ("low", "base", "high")
            },
        },
    }


def multi_factor_policy():
    event_effects = {
        "low": {"pre": 1.0, "during": 1.0, "post": 0.9},
        "base": {"pre": 1.2, "during": 1.0, "post": 0.8},
        "high": {"pre": 1.4, "during": 1.0, "post": 0.7},
    }
    promo_effects = {
        "low": {"pre": 1.0, "during": 1.1, "post": 0.95},
        "base": {"pre": 1.0, "during": 1.25, "post": 0.8},
        "high": {"pre": 1.0, "during": 1.4, "post": 0.65},
    }
    return {
        "policy_version": 2,
        "policy_status": "illustrative_assumptions_not_calibrated",
        "events": [
            {
                "event_id": "tet",
                "event_type": "holiday",
                "event_date": "2025-02-10",
                "date_basis": "test fixture",
                "pre_days": 2,
                "event_days": 2,
                "post_days": 2,
                "store_closed_offsets": [0],
                "category_effects": {
                    "clothing": {
                        scenario: effects
                        for scenario, effects in event_effects.items()
                    },
                },
            },
            {
                "event_id": "promotion",
                "event_type": "promotion",
                "event_date": "2025-02-10",
                "date_basis": "test fixture",
                "pre_days": 1,
                "event_days": 3,
                "post_days": 1,
                "store_closed_offsets": [],
                "category_effects": {
                    "clothing": {
                        scenario: effects
                        for scenario, effects in promo_effects.items()
                    },
                },
            },
        ],
        "lifecycle": {
            "initial_age_days": {"min": 0, "max": 3},
            "phases": [
                {
                    "phase_id": "launch",
                    "duration_days": 2,
                    "category_effects": {
                        "clothing": {
                            "low": {"launch": 0.8},
                            "base": {"launch": 1.0},
                            "high": {"launch": 1.2},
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


class ProxySyntheticV2Tests(unittest.TestCase):
    def test_calendar_scenarios_share_product_demand_but_change_tet_window(self):
        profiles, policy = source_profiles(), calendar_policy()
        start = date(2025, 2, 7)
        low = generate(profiles, "train", policy, "low", 7, 2, 3, 7, start)
        high = generate(profiles, "train", policy, "high", 7, 2, 3, 7, start)
        self.assertEqual(low, generate(profiles, "train", policy, "low", 7, 2, 3, 7, start))
        high_by_id = {variant["variant_id"]: variant for variant in high["variants"]}

        for product in low["products"]:
            product_id = product["product_id"]
            siblings = [
                variant for variant in low["variants"] if variant["product_id"] == product_id
            ]
            for day_index in range(7):
                rows = [variant["days"][day_index] for variant in siblings]
                self.assertEqual(
                    sum(row["latent_demand"] for row in rows),
                    rows[0]["product_latent_demand"],
                )
                self.assertTrue(all(
                    row["product_latent_demand"] == rows[0]["product_latent_demand"]
                    for row in rows
                ))
                other = high_by_id[siblings[0]["variant_id"]]["days"][day_index]
                if rows[0]["event_phase"] == "pre":
                    self.assertGreaterEqual(
                        other["product_latent_demand"], rows[0]["product_latent_demand"]
                    )
                elif rows[0]["event_phase"] == "post":
                    self.assertLessEqual(
                        other["product_latent_demand"], rows[0]["product_latent_demand"]
                    )
                else:
                    self.assertEqual(
                        other["product_latent_demand"], rows[0]["product_latent_demand"]
                    )
                if rows[0]["event_phase"] == "during" and not rows[0]["store_open"]:
                    self.assertTrue(all(row["units_sold"] == 0 for row in rows))
                    self.assertTrue(all(not row["stockout"] for row in rows))
                    self.assertTrue(all(row["lost_demand"] == row["latent_demand"] for row in rows))

        for variant in low["variants"]:
            stock = variant["opening_stock"]
            for row in variant["days"]:
                stock += row["received_qty"] - row["units_sold"]
                self.assertEqual(stock, row["stock_end_of_day"])
                self.assertGreaterEqual(stock, 0)
                self.assertEqual(row["units_sold"] + row["lost_demand"], row["latent_demand"])
                self.assertEqual(
                    row["lost_demand_due_to_closed_store"]
                    + row["lost_demand_due_to_stockout"],
                    row["lost_demand"],
                )

    def test_rejects_profile_or_policy_that_mislabels_assumptions(self):
        profiles, policy = source_profiles(), calendar_policy()
        profiles["version"] = 2
        with self.assertRaisesRegex(ValueError, "schema v3"):
            generate(profiles, "train", policy, "base", 7, 1, 2, 7, date(2025, 2, 7))

        profiles["version"] = 3
        policy["policy_status"] = "measured"
        with self.assertRaisesRegex(ValueError, "uncalibrated assumptions"):
            generate(profiles, "train", policy, "base", 7, 1, 2, 7, date(2025, 2, 7))

    def test_multi_event_and_lifecycle_effects_are_explicit_and_reproducible(self):
        profiles, policy = source_profiles(), multi_factor_policy()
        start = date(2025, 2, 8)
        low = generate(profiles, "train", policy, "low", 21, 2, 3, 5, start)
        high = generate(profiles, "train", policy, "high", 21, 2, 3, 5, start)
        self.assertEqual(low["generator_version"], "vietnam-localized-source-informed-v3")
        self.assertEqual(low["output_schema_version"], 3)
        self.assertEqual(
            low, generate(profiles, "train", policy, "low", 21, 2, 3, 5, start)
        )

        low_by_id = {variant["variant_id"]: variant for variant in low["variants"]}
        high_by_id = {variant["variant_id"]: variant for variant in high["variants"]}
        for variant_id, variant in low_by_id.items():
            other = high_by_id[variant_id]
            overlap = next(row for row in variant["days"] if row["date"] == "2025-02-10")
            other_overlap = next(
                row for row in other["days"] if row["date"] == "2025-02-10"
            )
            self.assertEqual(overlap["event_ids"], ["tet", "promotion"])
            self.assertEqual(overlap["event_phase"], "overlap")
            self.assertEqual(
                overlap["event_date_basis"],
                {"tet": "test fixture", "promotion": "test fixture"},
            )
            self.assertEqual(overlap["event_multiplier"], 1.1)
            self.assertEqual(
                overlap["demand_multiplier"],
                overlap["event_multiplier"] * overlap["lifecycle_multiplier"],
            )
            self.assertEqual(overlap["lifecycle_age_days"], variant["days"].index(overlap)
                             + variant["days"][0]["lifecycle_age_days"])
            self.assertIn(overlap["lifecycle_phase"], ("launch", "mature"))
            self.assertGreaterEqual(
                other_overlap["demand_multiplier"], overlap["demand_multiplier"]
            )
            self.assertFalse(overlap["store_open"])
            self.assertEqual(overlap["units_sold"], 0)
            self.assertEqual(overlap["lost_demand_due_to_closed_store"], overlap["latent_demand"])

        for variant in low["variants"]:
            stock = variant["opening_stock"]
            for row in variant["days"]:
                stock += row["received_qty"] - row["units_sold"]
                self.assertEqual(stock, row["stock_end_of_day"])
                self.assertEqual(row["units_sold"] + row["lost_demand"], row["latent_demand"])

    def test_rejects_combined_effects_above_safety_limit(self):
        profiles, policy = source_profiles(), multi_factor_policy()
        for event in policy["events"]:
            for effects in event["category_effects"]["clothing"].values():
                effects["during"] = 10.0
        with self.assertRaisesRegex(ValueError, "combined demand multiplier"):
            generate(profiles, "train", policy, "base", 21, 1, 2, 3, date(2025, 2, 10))

    def test_driver_overrides_support_baseline_and_factor_at_a_time_runs(self):
        profiles, policy = source_profiles(), multi_factor_policy()
        policy["lifecycle"]["initial_age_days"] = {"min": 0, "max": 0}
        start = date(2025, 2, 8)
        common = (profiles, "train", policy, "high", 21, 1, 2, 5, start)
        baseline = generate(
            *common,
            {"tet": "off", "promotion": "off", "lifecycle": "off"},
        )
        tet_only = generate(
            *common,
            {"tet": "high", "promotion": "off", "lifecycle": "off"},
        )
        promotion_only = generate(
            *common,
            {"tet": "off", "promotion": "high", "lifecycle": "off"},
        )
        lifecycle_only = generate(
            *common,
            {"tet": "off", "promotion": "off", "lifecycle": "high"},
        )

        def row_for(result, day):
            return next(
                row for row in result["variants"][0]["days"] if row["date"] == day
            )

        baseline_overlap = row_for(baseline, "2025-02-10")
        self.assertEqual(baseline_overlap["event_multiplier"], 1.0)
        self.assertEqual(baseline_overlap["lifecycle_multiplier"], 1.0)
        self.assertTrue(baseline_overlap["store_open"])
        self.assertEqual(baseline["driver_scenarios"], {
            "lifecycle": "off", "promotion": "off", "tet": "off",
        })

        tet_pre = row_for(tet_only, "2025-02-08")
        self.assertEqual(tet_pre["event_multiplier"], 1.4)
        self.assertEqual(tet_pre["lifecycle_multiplier"], 1.0)
        self.assertEqual(tet_pre["event_scenarios"], {"tet": "high"})

        promotion_during = row_for(promotion_only, "2025-02-10")
        self.assertEqual(promotion_during["event_multiplier"], 1.4)
        self.assertEqual(
            promotion_during["event_scenarios"],
            {"tet": "off", "promotion": "high"},
        )
        self.assertTrue(promotion_during["store_open"])

        lifecycle_start = row_for(lifecycle_only, "2025-02-08")
        self.assertEqual(lifecycle_start["event_multiplier"], 1.0)
        self.assertEqual(lifecycle_start["lifecycle_phase"], "launch")
        self.assertEqual(lifecycle_start["lifecycle_multiplier"], 1.2)

        with self.assertRaisesRegex(ValueError, "unknown scenario driver"):
            generate(*common, {"unknown": "high"})
        with self.assertRaisesRegex(ValueError, "must be low, base, high or off"):
            generate(*common, {"tet": "disabled"})

    def test_run_writes_provenance_and_does_not_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profiles_path, policy_path = root / "profiles.json", root / "policy.json"
            profiles_path.write_text(json.dumps(source_profiles()), encoding="utf-8")
            policy_path.write_text(json.dumps(calendar_policy()), encoding="utf-8")
            output = root / "generated.json"
            report = run(
                profiles_path, policy_path, output, "validation", "base", 9,
                2, 2, 7, date(2025, 2, 7),
            )
            saved = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(saved, report)
            self.assertEqual(report["source_split"], "validation")
            self.assertTrue(report["profiles_sha256"])
            self.assertTrue(report["calendar_policy_sha256"])
            with self.assertRaises(FileExistsError):
                run(
                    profiles_path, policy_path, output, "validation", "base", 9,
                    2, 2, 7, date(2025, 2, 7),
                )


if __name__ == "__main__":
    unittest.main()
