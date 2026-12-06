import os
import unittest
from dataclasses import replace
from datetime import date, timedelta
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from fastapi import HTTPException

from abcml import features as ft
from abcml import model as runtime
from abcml.features import builder, schema, series
from abcml.model.calibration import WINDOWS, Calibration
from abcml.serving import app as v2_api
from abcml.serving.engine import Engine, EngineConfig, events_in_window
from abcml.serving.schemas import PriceResponseRequest, RequestV2
from abcml.simulator import SimConfig, generate
from abcml.training import data, evaluate, train

H = schema.HORIZON


def build_engine(ds, frame, config=None):
    arrays = data.training_arrays(frame)
    variant = train.VARIANTS["V4"]
    booster, _ = train.fit(variant, {"num_leaves": 7, "min_data_in_leaf": 20, "min_data_per_group": 20}, arrays, arrays,
                           rounds=40, early_stopping=40)
    table = evaluate.window_table(frame, train.predict_rates(booster, variant, frame.X, frame.baseline))
    usable = {w: table[w]["usable"] for w in WINDOWS}
    calibration = Calibration.fit({w: table[w]["model"][usable[w]] for w in WINDOWS},
                                  {w: table[w]["actual"][usable[w]] for w in WINDOWS},
                                  {w: table[w]["eventful"][usable[w]] for w in WINDOWS})
    predictor = runtime.Predictor(booster, offset=True, calibration=calibration, metadata={"dataset_kind": "synthetic-v3"})
    return Engine(predictor, config or EngineConfig(), "test-model")


def payload(ds, sku, origin, *, category=None, age_days=None, mutate=None, history_days=None) -> dict:
    dates = [date.fromisoformat(str(value)) for value in ds["dates"]]
    first = int(np.argmax(ds["listed"][sku]))
    start = first if history_days is None else max(first, origin - history_days)
    history = [{"date": dates[t].isoformat(), "units_sold": int(ds["units_sold"][sku, t]),
                "stockout": bool(ds["stockout"][sku, t]), "discount": float(ds["discount"][sku, t]),
                "store_open": bool(ds["store_open"][t])} for t in range(start, origin)]
    plan = [{"date": dates[t].isoformat(), "discount": float(ds["discount"][sku, t]), "store_open": bool(ds["store_open"][t])}
            for t in range(origin, origin + H)]
    item = {"variant_id": f"v{sku}", "category": category, "age_days": age_days, "history": history, "plan": plan}
    if mutate:
        mutate(item)
    return item


def request_of(ds, items, as_of_index, **extra):
    as_of = date.fromisoformat(str(ds["dates"][as_of_index - 1])).isoformat()
    return RequestV2.model_validate({"request_id": "r1", "as_of": as_of, "variants": items, **extra})


def unknown_category(batch):
    """The payload carries no category, so the offline reference must see the same unknown ids."""
    category_id, sector_id = series.category_ids(None, None)
    return replace(batch, category_id=np.array([category_id]), sector_id=np.array([sector_id]))


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = generate(SimConfig(products=16, variants_per_product=2, days=640, seed=9))
        frame = ft.build(cls.ds, 0, stride=14, seed=3)
        cls.engine = build_engine(cls.ds, frame, EngineConfig(sparse_rate=None))
        cls.view = builder.DatasetView(cls.ds)
        cls.origin = 520
        cls.skus = [int(s) for s in np.flatnonzero(cls.view.listed_before(cls.origin) >= 90)[:8]]

    def run_engine(self, items, engine=None, **extra):
        return (engine or self.engine).run(request_of(self.ds, items, self.origin, **extra))

    def test_matches_the_offline_predictor(self):
        items = [payload(self.ds, sku, self.origin) for sku in self.skus]
        out = self.run_engine(items)
        self.assertEqual((out["api_version"], out["dataset_kind"], out["model_version"]), ("v2", "synthetic-v3", "test-model"))
        for sku, result in zip(self.skus, out["results"]):
            batch = unknown_category(self.view.batch(np.array([sku]), self.origin))
            expected = self.engine.predictor.forecast(batch)[0]
            self.assertEqual(result["status"], "OK")
            self.assertEqual(result["model"], "LIGHTGBM_V2")
            np.testing.assert_allclose(result["daily"], expected["daily"], rtol=1e-9)
            self.assertAlmostEqual(result["totals"]["d14"], expected["totals"]["d14"])
            self.assertEqual(result["quantiles"]["d7"], expected["quantiles"]["d7"])
            self.assertTrue(result["totals"]["d7"] <= result["totals"]["d14"] <= result["totals"]["d28"])
            self.assertIn(result["confidence"], ("HIGH", "MEDIUM", "LOW"))

    def test_history_shorter_than_the_training_window_still_uses_the_true_age(self):
        sku = self.skus[0]
        full = self.run_engine([payload(self.ds, sku, self.origin)])["results"][0]
        age = self.origin - int(np.argmax(self.ds["listed"][sku]))
        capped = self.run_engine([payload(self.ds, sku, self.origin, history_days=60, age_days=age)])["results"][0]
        reference = self.engine.predictor.forecast(
            unknown_category(builder.DatasetView(self.ds, 60).batch(np.array([sku]), self.origin)))[0]
        np.testing.assert_allclose(capped["daily"], reference["daily"], rtol=1e-9)
        self.assertEqual(capped["series_days"], 60)
        self.assertEqual(full["status"], "OK")

    def test_invalid_and_insufficient_histories(self):
        sku = self.skus[0]

        def gap(item):
            del item["history"][10]

        def short(item):
            item["history"] = item["history"][-10:]

        def censored(item):
            for day in item["history"][-28:]:
                day["stockout"] = True

        def shifted_plan(item):
            item["plan"] = item["plan"][1:] + [dict(item["plan"][-1], date=(date.fromisoformat(item["plan"][-1]["date"]) + timedelta(days=1)).isoformat())]

        def empty(item):
            item["history"] = []

        statuses = {}
        for name, mutate in (("gap", gap), ("short", short), ("censored", censored), ("plan", shifted_plan), ("empty", empty)):
            item = payload(self.ds, sku, self.origin, mutate=mutate)
            statuses[name] = self.run_engine([item])["results"][0]
        self.assertEqual(statuses["gap"]["status"], "INVALID_HISTORY")
        self.assertEqual(statuses["plan"]["status"], "INVALID_HISTORY")
        self.assertEqual((statuses["short"]["status"], statuses["short"]["reason"]), ("INSUFFICIENT_DATA", "SHORT_HISTORY"))
        self.assertEqual((statuses["censored"]["status"], statuses["censored"]["reason"]), ("INSUFFICIENT_DATA", "CENSORED_HISTORY"))
        self.assertEqual(statuses["empty"]["reason"], "SHORT_HISTORY")

    def test_fallback_when_calendar_is_unsupported_or_clean_days_are_few(self):
        sku = self.skus[0]
        late = RequestV2.model_validate({
            "request_id": "late", "as_of": "2028-12-30", "variants": [{
                "variant_id": "x", "history": [{"date": (date(2028, 12, 30) - timedelta(days=59 - i)).isoformat(), "units_sold": 2, "stockout": False} for i in range(60)],
                "plan": [{"date": (date(2028, 12, 31) + timedelta(days=i)).isoformat()} for i in range(H)]}]})
        result = self.engine.run(late)["results"][0]
        self.assertEqual((result["model"], result["selection_reason"]), ("MEAN_28", "CALENDAR_UNSUPPORTED"))
        self.assertAlmostEqual(result["totals"]["d7"], 14.0)
        self.assertEqual(result["drivers"], [])

        def mostly_out_of_stock(item):
            for day in item["history"][:-8]:
                day["stockout"] = True

        few = self.run_engine([payload(self.ds, sku, self.origin, mutate=mostly_out_of_stock)])["results"][0]
        self.assertEqual((few["model"], few["selection_reason"]), ("MEAN_28", "FEW_CLEAN_DAYS"))

    def test_very_sparse_series_use_the_baseline_unless_the_threshold_is_off(self):
        history = [{"date": (date(2026, 3, 1) - timedelta(days=59 - i)).isoformat(), "units_sold": 1 if i % 12 == 0 else 0, "stockout": False}
                   for i in range(60)]
        body = {"request_id": "s", "as_of": "2026-03-01", "variants": [{
            "variant_id": "s", "history": history, "plan": [{"date": (date(2026, 3, 2) + timedelta(days=i)).isoformat()} for i in range(H)]}]}
        result = Engine(self.engine.predictor, EngineConfig(), "on").run(RequestV2.model_validate(body))["results"][0]
        self.assertEqual((result["model"], result["selection_reason"], result["confidence"]), ("MEAN_28", "LOW_VOLUME", "LOW"))
        self.assertEqual(self.engine.run(RequestV2.model_validate(body))["results"][0]["selection_reason"], "MODEL")

    def test_fallback_comparison_counts_the_closed_days_like_the_forecast(self):
        history = [{"date": (date(2026, 3, 1) - timedelta(days=59 - i)).isoformat(), "units_sold": 1 if i % 12 == 0 else 0, "stockout": False}
                   for i in range(60)]
        plan = [{"date": (date(2026, 3, 2) + timedelta(days=i)).isoformat(), "store_open": not 9 <= i <= 12} for i in range(H)]
        body = {"request_id": "c", "as_of": "2026-03-01", "variants": [{"variant_id": "c", "history": history, "plan": plan}]}
        result = Engine(self.engine.predictor, EngineConfig(), "on").run(RequestV2.model_validate(body))["results"][0]
        self.assertEqual(result["model"], "MEAN_28")
        same = next(entry for entry in result["comparison"] if entry["model"] == "MEAN_28")["totals"]
        for window in ("d7", "d14", "d28"):
            self.assertAlmostEqual(same[window], result["totals"][window])
        self.assertLess(result["totals"]["d14"], result["totals"]["d28"] / 2)

    def test_price_response_is_monotone_clipped_and_falls_back_for_thin_series(self):
        sku = self.skus[0]

        def request(item, discounts, days=14):
            as_of = date.fromisoformat(str(self.ds["dates"][self.origin - 1])).isoformat()
            return PriceResponseRequest.model_validate({"request_id": "p", "as_of": as_of, "days": days, "discounts": discounts, "variant": item})

        item = payload(self.ds, sku, self.origin, mutate=lambda row: [day.update(discount=0.0) for day in row["plan"]])
        out = self.engine.price_response(request(item, [0.1, 0.2, 0.3, 0.6]))
        self.assertEqual((out["status"], out["model"], out["selection_reason"]), ("OK", "LIGHTGBM_V2", "MODEL"))
        levels = {entry["discount"]: entry for entry in out["levels"]}
        self.assertEqual(sorted(levels), [0.0, 0.1, 0.2, 0.3, 0.6])
        self.assertAlmostEqual(levels[0.0]["uplift"], 0.0)
        units = [levels[key]["units"] for key in sorted(levels)]
        self.assertEqual(units, sorted(units))  # the discount constraint keeps sales non-decreasing in the discount
        self.assertGreater(levels[0.3]["units"], levels[0.0]["units"])
        at_limit = {entry["discount"]: entry for entry in self.engine.price_response(request(item, [0.5]))["levels"]}
        self.assertAlmostEqual(levels[0.6]["units"], at_limit[0.5]["units"])  # depth beyond the trained range is clipped
        self.assertTrue(out["clipped"])
        for entry in out["levels"]:
            self.assertLessEqual(entry["low"], entry["units"] + 1e-9)
            self.assertGreaterEqual(entry["high"], entry["units"] - 1e-9)
        # a 28-day period reuses the last plan day for the 29th
        self.assertEqual(self.engine.price_response(request(item, [0.2], 28))["status"], "OK")

        thin = Engine(self.engine.predictor, EngineConfig(sparse_rate=1e6), "thin")
        out = thin.price_response(request(item, [0.2]))
        self.assertEqual((out["model"], out["selection_reason"]), ("MEAN_28", "LOW_VOLUME"))
        levels = {entry["discount"]: entry for entry in out["levels"]}
        self.assertGreater(levels[0.2]["units"], levels[0.0]["units"])
        short = payload(self.ds, sku, self.origin, mutate=lambda row: row.update(history=row["history"][-10:]))
        self.assertEqual(self.engine.price_response(request(short, [0.2]))["status"], "UNAVAILABLE")

    def test_price_response_request_validation(self):
        base = {"request_id": "p", "as_of": "2026-03-01", "days": 7, "discounts": [0.1], "variant": {"variant_id": "v", "history": [], "plan": []}}
        for change in ({"days": 10}, {"discounts": []}, {"discounts": [0.1, 0.1]}, {"discounts": [1.0]}, {"discounts": [-0.1]}):
            with self.assertRaises(Exception):
                PriceResponseRequest.model_validate({**base, **change})

    def test_backtest_gate_switches_to_the_baseline(self):
        items = [payload(self.ds, sku, self.origin) for sku in self.skus]
        ungated = self.run_engine(items)["results"]
        gated = self.run_engine(items, Engine(self.engine.predictor, EngineConfig(gate_ratio=0.0), "gate"))["results"]
        self.assertTrue(all(result["model"] == "LIGHTGBM_V2" for result in ungated))
        switched = [result for result in gated if result["selection_reason"] == "BACKTEST_WORSE"]
        self.assertGreater(len(switched), 0)
        for result in switched:
            self.assertEqual(result["model"], "MEAN_28")
            self.assertGreaterEqual(result["backtest"]["count"], 3)

    def test_backtest_of_a_constant_series_is_exact_for_the_baseline(self):
        history = [{"date": (date(2026, 3, 1) - timedelta(days=59 - i)).isoformat(), "units_sold": 2, "stockout": False} for i in range(60)]
        request = RequestV2.model_validate({
            "request_id": "c", "as_of": "2026-03-01", "variants": [{
                "variant_id": "c", "history": history, "plan": [{"date": (date(2026, 3, 2) + timedelta(days=i)).isoformat()} for i in range(H)]}]})
        result = self.engine.run(request)["results"][0]
        self.assertEqual(result["backtest"]["count"], 4)
        self.assertAlmostEqual(result["backtest"]["mean_28"]["wape"], 0.0)
        self.assertEqual({entry["model"] for entry in result["comparison"]}, {"MEAN_28", "LIGHTGBM_V2"})

    def test_promotion_driver_scale_and_clipping(self):
        sku = self.skus[0]

        def promo(item):
            for day in item["plan"][2:8]:
                day["discount"] = 0.3

        def deep(item):
            item["plan"][0]["discount"] = 0.8

        plain = self.run_engine([payload(self.ds, sku, self.origin, mutate=lambda item: [d.update(discount=0.0) for d in item["plan"]])])["results"][0]
        promoted = self.run_engine([payload(self.ds, sku, self.origin, mutate=lambda item: (
            [d.update(discount=0.0) for d in item["plan"]], promo(item)))])["results"][0]
        keys = {driver["key"]: driver for driver in promoted["drivers"]}
        self.assertIn("promotion", keys)
        self.assertGreaterEqual(keys["promotion"]["effect"], 0)  # the discount constraint keeps the effect non-negative
        self.assertGreaterEqual(promoted["totals"]["d14"], plain["totals"]["d14"] - 1e-9)
        self.assertNotIn("promotion", {driver["key"] for driver in plain["drivers"]})
        scaled = self.run_engine([payload(self.ds, sku, self.origin)], calibration={"scale": 1.2})["results"][0]
        base = self.run_engine([payload(self.ds, sku, self.origin)])["results"][0]
        self.assertAlmostEqual(scaled["totals"]["d14"], base["totals"]["d14"] * 1.2)
        self.assertAlmostEqual(scaled["calibration_scale"], 1.2)
        clipped = self.run_engine([payload(self.ds, sku, self.origin, mutate=deep)])["results"][0]
        self.assertIn("PROMOTION_DEPTH_CLIPPED", clipped["warnings"])

    def test_a_products_own_correction_applies_to_its_forecast_whichever_model_made_it(self):
        sku = self.skus[0]

        def own(factor):
            return lambda item: item.update(calibration_scale=factor)

        results = self.run_engine([
            payload(self.ds, sku, self.origin),
            payload(self.ds, sku, self.origin, mutate=lambda item: (own(1.3)(item), item.update(variant_id="up"))),
            payload(self.ds, sku, self.origin, mutate=lambda item: (own(0.6)(item), item.update(variant_id="down"))),
        ])["results"]
        base, up, down = results
        self.assertAlmostEqual(up["totals"]["d14"], base["totals"]["d14"] * 1.3)
        self.assertAlmostEqual(down["totals"]["d28"], base["totals"]["d28"] * 0.6)
        self.assertAlmostEqual(up["calibration_scale"], 1.3)
        self.assertAlmostEqual(base["calibration_scale"], 1.0)
        # The shop-level correction is only the default of the products that have none of their own.
        mixed = self.run_engine([payload(self.ds, sku, self.origin), payload(self.ds, sku, self.origin, mutate=lambda item: (own(1.3)(item), item.update(variant_id="own")))],
                                calibration={"scale": 1.1})["results"]
        self.assertAlmostEqual(mixed[0]["calibration_scale"], 1.1)
        self.assertAlmostEqual(mixed[1]["calibration_scale"], 1.3)
        # The chosen model's line in the comparison always equals the final totals, which the backend checks.
        for row in (up, down, *mixed):
            chosen = next(entry for entry in row["comparison"] if entry["model"] == row["model"])
            for window in ("d7", "d14", "d28"):
                self.assertAlmostEqual(chosen["totals"][window], row["totals"][window])
        # A product on the average-sales fallback is corrected too, and its line still matches.
        history = [{"date": (date(2026, 3, 1) - timedelta(days=59 - i)).isoformat(), "units_sold": 1 if i % 12 == 0 else 0, "stockout": False}
                   for i in range(60)]
        plan = [{"date": (date(2026, 3, 2) + timedelta(days=i)).isoformat()} for i in range(H)]
        body = {"request_id": "f", "as_of": "2026-03-01", "variants": [
            {"variant_id": "plain", "history": history, "plan": plan},
            {"variant_id": "fixed", "history": history, "plan": plan, "calibration_scale": 1.4}]}
        plain, fixed = Engine(self.engine.predictor, EngineConfig(), "on").run(RequestV2.model_validate(body))["results"]
        self.assertEqual(fixed["model"], "MEAN_28")
        self.assertAlmostEqual(fixed["totals"]["d28"], plain["totals"]["d28"] * 1.4)
        self.assertAlmostEqual(fixed["calibration_scale"], 1.4)
        line = next(entry for entry in fixed["comparison"] if entry["model"] == "MEAN_28")
        self.assertAlmostEqual(line["totals"]["d28"], fixed["totals"]["d28"])

    def test_next_day_forecast_and_events(self):
        result = self.run_engine([payload(self.ds, self.skus[0], self.origin)])["results"][0]
        daily = result["daily"]
        totals = result["next_day_forecast"]["totals"]
        self.assertAlmostEqual(totals["d7"], sum(daily[1:8]))
        self.assertAlmostEqual(totals["d28"], sum(daily[1:28]) + daily[27])
        events = {item["id"] for item in events_in_window(date(2026, 1, 20))}
        self.assertIn("tet", events)  # Tet 2026 is on 17 February
        self.assertEqual([item["days_from_origin"] for item in events_in_window(date(2026, 1, 20)) if item["id"] == "tet"], [28])
        self.assertNotIn("tet_eve", events)


class HttpLayerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = generate(SimConfig(products=8, variants_per_product=2, days=640, seed=9))
        frame = ft.build(cls.ds, 0, stride=14, seed=3)
        cls.engine = build_engine(cls.ds, frame)
        cls.body = request_of(cls.ds, [payload(cls.ds, 0, 520)], 520)

    def request(self, engine):
        return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(engine_v2=engine)))

    def test_authentication_availability_and_duplicates(self):
        with patch.dict(os.environ, {"FORECAST_API_TOKEN": "t"}):
            with self.assertRaises(HTTPException) as error:
                v2_api.predict(self.body, self.request(self.engine), "wrong")
            self.assertEqual(error.exception.status_code, 401)
            with self.assertRaises(HTTPException) as error:
                v2_api.predict(self.body, self.request(None), "t")
            self.assertEqual(error.exception.status_code, 503)
            duplicate = RequestV2.model_validate({**self.body.model_dump(mode="json"),
                                                  "variants": [self.body.model_dump(mode="json")["variants"][0]] * 2})
            with self.assertRaises(HTTPException) as error:
                v2_api.predict(duplicate, self.request(self.engine), "t")
            self.assertEqual(error.exception.status_code, 422)
            self.assertEqual(v2_api.predict(self.body, self.request(self.engine), "t")["results"][0]["status"], "OK")
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(HTTPException) as error:
                v2_api.predict(self.body, self.request(self.engine), "t")
            self.assertEqual(error.exception.status_code, 503)

    def test_schema_limits(self):
        data_ = self.body.model_dump(mode="json")
        bad_plan = {**data_, "variants": [{**data_["variants"][0], "plan": data_["variants"][0]["plan"][:-1]}]}
        with self.assertRaises(Exception):
            RequestV2.model_validate(bad_plan)
        bad_discount = {**data_, "variants": [{**data_["variants"][0], "plan": [dict(d, discount=0.95) for d in data_["variants"][0]["plan"]]}]}
        with self.assertRaises(Exception):
            RequestV2.model_validate(bad_discount)
        with self.assertRaises(Exception):
            RequestV2.model_validate({**data_, "unexpected": 1})


if __name__ == "__main__":
    unittest.main()
