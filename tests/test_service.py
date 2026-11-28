import os
import hashlib
import subprocess
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException
from pydantic import ValidationError

from service import ForecastRequest, forecasts, load_next_day_model
from synthetic import generate


class ServiceTests(unittest.TestCase):
    def setUp(self):
        days = generate(4, 1, 28, date(2025, 1, 1))["variants"][0]["days"]
        self.history = [
            {"date": row["date"], "units_sold": row["units_sold"], "stockout": False}
            for row in days
        ]
        self.metadata = {
            "model_version": "test", "dataset_kind": "synthetic",
            "impute_censored_history": True,
        }
        self.request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(model=(self.metadata, [], None))))

    def test_authentication_and_consistent_totals(self):
        body = ForecastRequest(
            request_id="test", as_of="2025-01-28",
            variants=[{"variant_id": "sku", "history": self.history}],
        )
        with patch.dict(os.environ, {"FORECAST_API_TOKEN": "local-test"}):
            with self.assertRaises(HTTPException) as error:
                forecasts(body, self.request, "wrong")
            self.assertEqual(error.exception.status_code, 401)
            with patch("forecast_core.predict", return_value=[7.0, 15.0, 31.0]):
                result = forecasts(body, self.request, "local-test")["results"][0]
        self.assertEqual(result["model"], "MEAN_28")
        self.assertEqual(sum(result["segments"].values()), result["totals"]["d28"])
        self.assertIsNone(result["confidence"])
        self.assertEqual(len(result["comparison"]), 4)
        self.assertEqual(next(row for row in result["comparison"] if row["model"] == "LIGHTGBM")["totals"]["d28"], 31)
        self.assertEqual(result["next_day_forecast"], {"status": "UNAVAILABLE", "reason": "MODEL_NOT_CONFIGURED"})

    def test_next_day_forecast_is_separate_and_uses_selected_method(self):
        body = ForecastRequest(request_id="test", as_of="2025-01-28",
                               variants=[{"variant_id": "sku", "history": self.history}])
        self.request.app.state.model = (self.metadata, [], ["shifted"])
        with patch.dict(os.environ, {"FORECAST_API_TOKEN": "local-test"}), \
             patch("forecast_core.predict", return_value=[7, 14, 28]), \
             patch("service.predict_method", return_value=[8, 17, 35]) as predict:
            result = forecasts(body, self.request, "local-test")["results"][0]
        self.assertEqual(result["next_day_forecast"], {
            "status": "OK", "policy": "next-day-v1", "model": result["model"],
            "totals": {"d7": 8, "d14": 17, "d28": 35},
        })
        self.assertEqual(predict.call_args.args[0:2], ("mean_28", ["shifted"]))

    def test_next_day_lightgbm_uses_shifted_models(self):
        body = ForecastRequest(request_id="test", as_of="2025-01-28",
                               variants=[{"variant_id": "sku", "history": self.history}])
        self.request.app.state.model = (self.metadata, [], ["shifted"])
        with patch.dict(os.environ, {"FORECAST_API_TOKEN": "local-test"}), \
             patch("forecast_core.predict", return_value=[7, 14, 28]), \
             patch("service.select_method", return_value="lightgbm"), \
             patch("service.predict_method", return_value=[8, 17, 35]) as predict:
            result = forecasts(body, self.request, "local-test")["results"][0]
        self.assertEqual(result["next_day_forecast"]["model"], "LIGHTGBM")
        self.assertEqual(predict.call_args.args[0:2], ("lightgbm", ["shifted"]))

    def test_next_day_model_requires_supported_policy_and_matching_checksums(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            metadata = {"evaluation_forecast_policy": "next-day-v1", "checksums": {}}
            for index in range(3):
                name = f"next-day-segment-{index}.txt"
                (directory / name).write_bytes(f"model-{index}".encode())
                metadata["checksums"][name] = hashlib.sha256((directory / name).read_bytes()).hexdigest()
            with patch("service.lgb.Booster", side_effect=lambda model_file: model_file):
                self.assertEqual(len(load_next_day_model(directory, metadata)), 3)
                (directory / "next-day-segment-1.txt").write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    load_next_day_model(directory, metadata)
            self.assertIsNone(load_next_day_model(directory, {}))
            with self.assertRaisesRegex(ValueError, "unsupported"):
                load_next_day_model(directory, {"evaluation_forecast_policy": "unknown"})

    def test_short_and_invalid_history_are_not_predicted(self):
        short = self.history[-10:]
        invalid = self.history[:]
        del invalid[5]
        body = ForecastRequest(
            request_id="test", as_of="2025-01-28",
            variants=[
                {"variant_id": "short", "history": short},
                {"variant_id": "invalid", "history": invalid},
            ],
        )
        with patch.dict(os.environ, {"FORECAST_API_TOKEN": "local-test"}), patch("service.compare_methods") as predict:
            result = forecasts(body, self.request, "local-test")["results"]
        self.assertEqual([row["status"] for row in result], ["INSUFFICIENT_DATA", "INVALID_HISTORY"])
        predict.assert_not_called()

    def test_empty_or_heavily_censored_history_is_insufficient(self):
        body = ForecastRequest(
            request_id="test", as_of="2025-01-28",
            variants=[
                {"variant_id": "new", "history": []},
                {"variant_id": "out", "history": [{**row, "stockout": True} for row in self.history]},
            ],
        )
        with patch.dict(os.environ, {"FORECAST_API_TOKEN": "local-test"}):
            results = forecasts(body, self.request, "local-test")["results"]
        self.assertEqual([row["reason"] for row in results], ["SHORT_HISTORY", "CENSORED_HISTORY"])

    def test_rejects_latent_demand_in_api(self):
        with self.assertRaises(ValidationError):
            ForecastRequest(
                request_id="test", as_of="2025-01-28",
                variants=[{"variant_id": "sku", "history": [{**self.history[-1], "latent_demand": 5}]}],
            )

    def test_unknown_stock_history_is_not_treated_as_known_availability(self):
        history = [{**row, "stockout": None if index == 0 else False} for index, row in enumerate(self.history)]
        body = ForecastRequest(request_id="test", as_of="2025-01-28", variants=[{"variant_id": "sku", "history": history}])
        with patch.dict(os.environ, {"FORECAST_API_TOKEN": "local-test"}), patch("service.compare_methods") as predict:
            result = forecasts(body, self.request, "local-test")["results"][0]
        self.assertEqual(result["reason"], "CENSORED_HISTORY")
        predict.assert_not_called()

    def test_old_unknown_stock_history_is_excluded_from_all_methods(self):
        days = generate(4, 1, 56, date(2025, 1, 1))["variants"][0]["days"]
        history = [{"date": row["date"], "units_sold": row["units_sold"], "stockout": None if index == 10 else False}
                   for index, row in enumerate(days)]
        body = ForecastRequest(request_id="test", as_of="2025-02-25", variants=[{"variant_id": "sku", "history": history}])
        seen = []

        def fake_predict(_models, rows, _impute):
            seen.append(rows)
            return [7, 14, 28]

        with patch.dict(os.environ, {"FORECAST_API_TOKEN": "local-test"}), patch("forecast_core.predict", side_effect=fake_predict):
            result = forecasts(body, self.request, "local-test")["results"][0]
        self.assertEqual(result["status"], "OK")
        self.assertEqual(len(seen[-1]), 45)
        self.assertTrue(all(row["stockout"] is False for rows in seen for row in rows))

    def test_service_import_does_not_load_training_module(self):
        subprocess.run(
            [sys.executable, "-c", "import service, sys; assert 'research' not in sys.modules"],
            cwd=Path(__file__).resolve().parent.parent,
            check=True,
        )


if __name__ == "__main__":
    unittest.main()
