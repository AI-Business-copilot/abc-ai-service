import unittest
from datetime import date, timedelta
from unittest.mock import patch

from selector_research import conservative_method, evaluate


class SelectorResearchTests(unittest.TestCase):
    def test_selection_only_sees_past_and_next_day_targets_are_shifted(self):
        days = [
            {"date": (date(2025, 1, 1) + timedelta(days=i)).isoformat(),
             "units_sold": i, "latent_demand": i, "stockout": False}
            for i in range(89)
        ]
        dataset = {"variants": [{"variant_id": "v", "scenario": "test", "days": days}]}
        seen = []

        def scores(history, _models, _impute):
            seen.append(history)
            return {"mean_28": {"count": 3, "wape": 1.0}, "ses": {"count": 3, "wape": 0.5}}

        forecasts = {"mean_28": [0, 0, 0], "ses": [1, 1, 1],
                     "croston_sba": [0, 0, 0], "lightgbm": [0, 0, 0]}
        with patch("selector_research.rolling_backtest", side_effect=scores), \
             patch("selector_research.select_method", return_value="ses"), \
             patch("selector_research.compare_methods", return_value=forecasts):
            report = evaluate(dataset, [], [], False, 60)
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0][-1]["units_sold"], 59)
        self.assertTrue(all("latent_demand" not in row for row in seen[0]))
        row = next(row for row in report["scores"] if row["forecast"] == "next_day"
                   and row["horizon"] == 7 and row["group"] == "all" and row["outcome"] == "latent")
        self.assertEqual(row["methods"]["mean_28"]["mae"], sum(range(61, 68)))
        self.assertEqual(row["methods"]["selected"]["mae"], sum(range(61, 68)) - 1)
        self.assertEqual(row["policy_vs_mean_windows"]["selected"], {"better": 1, "worse": 0, "equal": 0})
        self.assertEqual(row["methods"]["conservative"]["mae"], sum(range(61, 68)) - 1)

    def test_conservative_policy_requires_support_and_material_improvement(self):
        scores = {"mean_28": {"count": 2, "wape": 1.0}, "ses": {"count": 2, "wape": 0.4}}
        self.assertEqual(conservative_method(scores, "ses"), "mean_28")
        scores["mean_28"]["count"] = 3
        scores["ses"]["wape"] = 0.8
        self.assertEqual(conservative_method(scores, "ses"), "mean_28")
        scores["ses"]["wape"] = 0.79
        self.assertEqual(conservative_method(scores, "ses"), "ses")

    def test_unknown_recent_stock_skips_evaluation(self):
        days = [
            {"date": (date(2025, 1, 1) + timedelta(days=i)).isoformat(),
             "units_sold": 1, "latent_demand": 1, "stockout": None if i == 59 else False}
            for i in range(89)
        ]
        report = evaluate({"variants": [{"variant_id": "v", "scenario": "test", "days": days}]}, [], [], False, 60)
        self.assertEqual(report["eligibility"]["censored_history"], 1)
        self.assertEqual(report["scores"], [])

    def test_old_unknown_is_cut_and_censored_future_is_not_an_observed_label(self):
        days = [
            {"date": (date(2025, 1, 1) + timedelta(days=i)).isoformat(),
             "units_sold": 0, "latent_demand": 0,
             "stockout": None if i == 5 else i == 67}
            for i in range(89)
        ]
        dataset = {"variants": [{"variant_id": "v", "scenario": "test", "days": days}]}
        forecasts = {method: [0, 0, 0] for method in ("mean_28", "ses", "croston_sba", "lightgbm")}
        with patch("selector_research.rolling_backtest") as backtest, \
             patch("selector_research.select_method", return_value="mean_28"), \
             patch("selector_research.compare_methods", return_value=forecasts):
            backtest.return_value = {"mean_28": {"count": 0, "wape": None}}
            report = evaluate(dataset, [], [], False, 60)
        self.assertEqual(len(backtest.call_args.args[0]), 54)
        rows = [row for row in report["scores"] if row["group"] == "all" and row["forecast"] == "operational"]
        seven = next(row for row in rows if row["horizon"] == 7 and row["outcome"] == "observed_uncensored")
        self.assertIsNone(seven["methods"]["mean_28"]["wape"])
        self.assertFalse(any(row["horizon"] == 14 and row["outcome"] == "observed_uncensored" for row in rows))
        self.assertTrue(any(row["horizon"] == 14 and row["outcome"] == "latent" for row in rows))


if __name__ == "__main__":
    unittest.main()
