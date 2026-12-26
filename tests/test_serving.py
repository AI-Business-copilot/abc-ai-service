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
from abcml.serving.engine import Engine, EngineConfig, events_in_window, group_lookup, last_price_change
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
    item = {"variant_id": f"v{sku}", "category": category, "group_id": str(ds["category"][sku]), "age_days": age_days,
            "history": history, "plan": plan}
    if mutate:
        mutate(item)
    return item


def groups_of(ds, origin, history=schema.HISTORY_DAYS):
    """Every group's totals of the shop, as the backend sends them with any request (over the days it keeps)."""
    return [{"group_id": group, "history": builder.group_totals(ds, group, origin, history)}
            for group in sorted(set(ds["category"].tolist()))]


def request_of(ds, items, as_of_index, **extra):
    as_of = date.fromisoformat(str(ds["dates"][as_of_index - 1])).isoformat()
    return RequestV2.model_validate({"request_id": "r1", "as_of": as_of, "variants": items, "groups": groups_of(ds, as_of_index), **extra})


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

    def test_group_totals_reach_the_features_and_match_training(self):
        request = request_of(self.ds, [payload(self.ds, sku, self.origin) for sku in self.skus], self.origin)
        lookup = group_lookup(request.groups)
        ratio = schema.FEATURE_NAMES.index("group_lag364_ratio")
        for sku, variant in zip(self.skus, request.variants):
            batch = self.engine._prepare(variant, request.as_of, 28, lookup)["batch"]
            expected = self.view.batch(np.array([sku]), self.origin)
            np.testing.assert_allclose(batch.group_units, expected.group_units)
            features, _ = ft.compute_features(batch)
            self.assertTrue(np.isfinite(features[0, :, ratio]).any())
        bare = RequestV2.model_validate({**request.model_dump(mode="json"), "groups": []})
        batch = self.engine._prepare(bare.variants[0], bare.as_of, 28, group_lookup(bare.groups))["batch"]
        self.assertTrue(np.isnan(ft.compute_features(batch)[0][0, :, ratio]).all())
        self.assertEqual(len(self.engine.run(bare)["results"]), len(self.skus))

    def test_group_totals_are_validated(self):
        request = request_of(self.ds, [payload(self.ds, self.skus[0], self.origin)], self.origin)
        body = request.model_dump(mode="json")
        group = body["groups"][0]
        for change in (
            {"groups": [group, group]},
            {"groups": [{**group, "history": [{"date": "2026-01-01", "units": 3.0, "products": 0}]}]},
            {"groups": [{**group, "history": [group["history"][0], group["history"][0]]}]},
        ):
            with self.assertRaises(ValueError):
                RequestV2.model_validate({**body, **change})

    def test_a_known_product_group_brings_its_sector_like_in_training(self):
        """Told only the group, the service must see the same group and sector ids as the training data had."""
        items = [payload(self.ds, sku, self.origin, category=str(self.ds["category"][sku])) for sku in self.skus]
        for sku, result in zip(self.skus, self.run_engine(items)["results"]):
            expected = self.engine.predictor.forecast(self.view.batch(np.array([sku]), self.origin))[0]
            np.testing.assert_allclose(result["daily"], expected["daily"], rtol=1e-9)

    def test_group_sectors_match_the_simulated_worlds(self):
        from abcml.simulator.config import CATEGORIES
        self.assertEqual(schema.CATEGORY_SECTORS, {category.name: category.sector for category in CATEGORIES})
        self.assertEqual(set(schema.CATEGORY_SECTORS), set(schema.CATEGORY_NAMES))

    def test_history_shorter_than_the_training_window_still_uses_the_true_age(self):
        sku = self.skus[0]
        full = self.run_engine([payload(self.ds, sku, self.origin)])["results"][0]
        age = self.origin - int(np.argmax(self.ds["listed"][sku]))
        capped = self.run_engine([payload(self.ds, sku, self.origin, history_days=60, age_days=age)],
                                 groups=groups_of(self.ds, self.origin, 60))["results"][0]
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

    def test_list_prices_are_accepted_and_an_unchanged_one_changes_nothing(self):
        def priced(item):
            for day in item["history"] + item["plan"]:
                day["regular_price"] = 199_000.0
        plain = self.run_engine([payload(self.ds, sku, self.origin) for sku in self.skus[:3]])
        with_price = self.run_engine([payload(self.ds, sku, self.origin, mutate=priced) for sku in self.skus[:3]])
        for a, b in zip(plain["results"], with_price["results"]):
            np.testing.assert_allclose(a["daily"], b["daily"], rtol=1e-9)
        for bad in (0, -5, 2e9):
            def broken(item, bad=bad):
                item["plan"][0]["regular_price"] = bad
            with self.assertRaises(Exception):
                request_of(self.ds, [payload(self.ds, self.skus[0], self.origin, mutate=broken)], self.origin)

    def test_list_price_response_validation_and_unknown_price(self):
        base = {"request_id": "p", "as_of": "2026-03-01", "days": 7, "variant": {"variant_id": "v", "history": [], "plan": []}}
        for change in ({}, {"discounts": [0.1], "list_prices": [100.0]}, {"list_prices": [0.0]}, {"list_prices": [5.0, 5.0]},
                       {"list_prices": [2e9]}):
            with self.assertRaises(Exception):
                PriceResponseRequest.model_validate({**base, **change})
        item = payload(self.ds, self.skus[0], self.origin)
        as_of = date.fromisoformat(str(self.ds["dates"][self.origin - 1])).isoformat()
        out = self.engine.price_response(PriceResponseRequest.model_validate(
            {"request_id": "p", "as_of": as_of, "days": 14, "list_prices": [100.0], "variant": item}))
        self.assertEqual((out["status"], out["reason"]), ("UNAVAILABLE", "PRICE_UNKNOWN"))

    def test_an_unchanged_list_price_gives_no_price_driver(self):
        def priced(item):
            for day in item["history"] + item["plan"]:
                day["regular_price"] = 199_000.0
        results = self.run_engine([payload(self.ds, sku, self.origin, mutate=priced) for sku in self.skus])["results"]
        self.assertFalse(any(driver["key"] == "price" for result in results for driver in result["drivers"]))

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

    def test_backtest_leaves_out_only_the_days_out_of_stock(self):
        # Sixty days of 2 a day; the newest week ran out on two days, the third newest on four.
        history = [{"date": (date(2026, 3, 1) - timedelta(days=59 - i)).isoformat(), "units_sold": 2, "stockout": False} for i in range(60)]
        for index in (54, 55, 40, 41, 42, 43):
            history[index].update(units_sold=0, stockout=True)
        history[33]["stockout"] = None  # unknown stock is left out like a stockout
        request = RequestV2.model_validate({
            "request_id": "s", "as_of": "2026-03-01", "variants": [{
                "variant_id": "s", "history": history, "plan": [{"date": (date(2026, 3, 2) + timedelta(days=i)).isoformat()} for i in range(H)]}]})
        backtest = self.engine.run(request)["results"][0]["backtest"]
        # The week with five days in stock is scored on those five; the one with three is too short and left out.
        self.assertEqual([week["days"] for week in backtest["weeks"]], [5, 7, 6])
        self.assertEqual(backtest["count"], 3)
        self.assertAlmostEqual(backtest["actual"], (5 + 7 + 6) * 2)
        newest = backtest["weeks"][0]
        self.assertAlmostEqual(newest["actual"], 10)
        # Every method is summed over the same five days, so the 28-day mean stays exact.
        self.assertAlmostEqual(newest["mean_28"], 10)
        self.assertAlmostEqual(backtest["mean_28"]["wape"], 0.0)
        for name in ("weekday", "ses"):
            self.assertAlmostEqual(backtest[name]["wape"], 0.0, places=6)
        self.assertLess(newest["model"], 6 * 2, "the model is summed over five days, not seven")

    def test_backtest_of_a_constant_series_is_exact_for_the_baseline(self):
        history = [{"date": (date(2026, 3, 1) - timedelta(days=59 - i)).isoformat(), "units_sold": 2, "stockout": False} for i in range(60)]
        request = RequestV2.model_validate({
            "request_id": "c", "as_of": "2026-03-01", "variants": [{
                "variant_id": "c", "history": history, "plan": [{"date": (date(2026, 3, 2) + timedelta(days=i)).isoformat()} for i in range(H)]}]})
        result = self.engine.run(request)["results"][0]
        self.assertEqual(result["backtest"]["count"], 4)
        self.assertAlmostEqual(result["backtest"]["mean_28"]["wape"], 0.0)
        self.assertEqual({entry["model"] for entry in result["comparison"]}, {"MEAN_28", "LIGHTGBM_V2"})
        # The simple methods are scored on the same weeks; on a flat series they are exact, Croston-SBA 5% low by design.
        self.assertAlmostEqual(result["backtest"]["actual"], 4 * 7 * 2)
        for name in ("weekday", "ses"):
            self.assertAlmostEqual(result["backtest"][name]["wape"], 0.0, places=6)
        self.assertAlmostEqual(result["backtest"]["croston"]["bias"], -0.05, places=6)
        # A longer history is scored on six weeks, as many as the shop keeps of its published forecasts.
        long = [{"date": (date(2026, 3, 1) - timedelta(days=89 - i)).isoformat(), "units_sold": 2, "stockout": False} for i in range(90)]
        longer = self.engine.run(RequestV2.model_validate({
            "request_id": "l", "as_of": "2026-03-01", "variants": [{
                "variant_id": "l", "history": long, "plan": [{"date": (date(2026, 3, 2) + timedelta(days=i)).isoformat()} for i in range(H)]}]}))["results"][0]
        self.assertEqual(longer["backtest"]["count"], 6)
        self.assertEqual(len(longer["backtest"]["weeks"]), 6)
        self.assertEqual({week["days"] for week in longer["backtest"]["weeks"]}, {7})
        reference = result["reference"]
        self.assertEqual(reference["method"], "WEEKDAY_MEAN")
        self.assertEqual(len(reference["daily"]), H)
        self.assertAlmostEqual(reference["totals"]["d14"], 28.0)

    def _served_run(self, units_of, corrections, engine=None):
        history = [{"date": (date(2026, 3, 1) - timedelta(days=59 - i)).isoformat(), "units_sold": units_of(i), "stockout": False}
                   for i in range(60)]
        variant = {"variant_id": "s", "history": history, "plan": [{"date": (date(2026, 3, 2) + timedelta(days=i)).isoformat()} for i in range(H)]}
        if corrections is not None:
            variant["backtest_corrections"] = corrections
        return (engine or self.engine).run(RequestV2.model_validate({"request_id": "s", "as_of": "2026-03-01", "variants": [variant]}))["results"][0]

    def test_served_backtest_applies_each_windows_own_corrections(self):
        cuts = [(date(2026, 3, 1) - timedelta(days=7 * step)).isoformat() for step in range(1, 5)]
        plain = self._served_run(lambda i: 2, None)
        self.assertNotIn("served", plain["backtest"])  # an older backend sends no past corrections
        none = self._served_run(lambda i: 2, [])
        self.assertAlmostEqual(none["backtest"]["served"]["wape"], none["backtest"]["model"]["wape"], places=9)
        # Every window had a level correction of 1.5 and month factors of 1.2: the served forecast is the model's x 1.8.
        corrected = self._served_run(lambda i: 2, [{"as_of": cut, "calibration_scale": 1.5, "adjustments": {"month_cycle": [1.2] * 3}} for cut in cuts])
        model_bias = corrected["backtest"]["model"]["bias"]
        self.assertAlmostEqual(corrected["backtest"]["served"]["bias"], (1 + model_bias) * 1.8 - 1, places=6)
        # Weekday factors only share out each week, in the past weeks too: alike on every day, they change nothing.
        shared = self._served_run(lambda i: 2, [{"as_of": cut, "calibration_scale": 1.5, "adjustments": {"weekday": [1.2] * 7}} for cut in cuts])
        self.assertAlmostEqual(shared["backtest"]["served"]["bias"], (1 + model_bias) * 1.5 - 1, places=6)
        # Week by week, newest first, every method on the same weeks; the served forecast only when it was scored.
        weeks = corrected["backtest"]["weeks"]
        self.assertEqual([week["as_of"] for week in weeks], cuts)
        for week in weeks:
            self.assertEqual(week["actual"], 14.0)
            self.assertAlmostEqual(week["served"], week["model"] * 1.8, places=6)
            self.assertAlmostEqual(week["weekday"], 14.0, places=6)
        self.assertNotIn("served", plain["backtest"]["weeks"][0])
        self.assertEqual(len(plain["backtest"]["weeks"]), 4)
        # Only one window had a correction: the others are scored as the model alone.
        one = self._served_run(lambda i: 2, [{"as_of": cuts[0], "calibration_scale": 1.5}])
        self.assertGreater(one["backtest"]["served"]["bias"], model_bias)
        self.assertLess(one["backtest"]["served"]["bias"], (1 + model_bias) * 1.5 - 1)

    def test_served_backtest_of_a_sparse_product_is_its_28_day_mean_with_its_level_correction(self):
        cuts = [(date(2026, 3, 1) - timedelta(days=7 * step)).isoformat() for step in range(1, 5)]
        result = self._served_run(lambda i: 1 if i % 7 == 3 else 0, [{"as_of": cut, "calibration_scale": 1.5} for cut in cuts],
                                  Engine(self.engine.predictor, EngineConfig(), "sparse"))
        self.assertEqual(result["selection_reason"], "LOW_VOLUME")
        self.assertAlmostEqual(result["backtest"]["served"]["bias"], (1 + result["backtest"]["mean_28"]["bias"]) * 1.5 - 1, places=6)

    def test_reference_follows_the_weekday_and_skips_promotion_and_closed_days(self):
        start = date(2026, 3, 1) - timedelta(days=59)
        history = []
        for i in range(60):
            day = start + timedelta(days=i)
            promoted = 20 <= i < 27
            units = 9 if promoted else (4 if day.weekday() == 5 else 1)
            history.append({"date": day.isoformat(), "units_sold": units, "stockout": False, "discount": 0.3 if promoted else 0.0})
        plan = [{"date": (date(2026, 3, 2) + timedelta(days=i)).isoformat(), "store_open": i != 5} for i in range(H)]
        result = self.engine.run(RequestV2.model_validate({"request_id": "w", "as_of": "2026-03-01", "variants": [
            {"variant_id": "w", "history": history, "plan": plan}]}))["results"][0]
        daily = result["reference"]["daily"]
        saturdays = [step for step in range(H) if (date(2026, 3, 2) + timedelta(days=step)).weekday() == 5]
        self.assertEqual(daily[5], 0.0)  # closed
        self.assertGreater(daily[saturdays[1]], 3.0)
        self.assertLess(daily[0], 1.5)  # the promotion week's 9 a day is left out

    def test_no_reference_when_the_product_is_mostly_on_promotion(self):
        start = date(2026, 3, 1) - timedelta(days=59)
        # Only the last 10 of 60 days are at full price: too few to say what the product usually sells.
        history = [{"date": (start + timedelta(days=i)).isoformat(), "units_sold": 3, "stockout": False,
                    "discount": 0.0 if i >= 50 else 0.2} for i in range(60)]
        plan = [{"date": (date(2026, 3, 2) + timedelta(days=i)).isoformat()} for i in range(H)]
        result = self.engine.run(RequestV2.model_validate({"request_id": "p", "as_of": "2026-03-01", "variants": [
            {"variant_id": "p", "history": history, "plan": plan}]}))["results"][0]
        self.assertEqual(result["status"], "OK")
        self.assertIsNone(result["reference"])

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

    def test_the_shops_own_factors_move_the_model_forecast_day_by_day_and_everything_built_on_it(self):
        sku = self.skus[0]
        base_item = payload(self.ds, sku, self.origin)
        weekday = [1.0, 1.0, 1.0, 1.0, 1.0, 1.3, 1.2]
        adjusted = payload(self.ds, sku, self.origin, mutate=lambda item: item.update(variant_id="adj", adjustments={"weekday": weekday}))
        base, adj = self.run_engine([base_item, adjusted])["results"]
        origin = date.fromisoformat(str(self.ds["dates"][self.origin]))
        shop = np.array([weekday[(origin + timedelta(days=step)).weekday()] for step in range(H)])
        expected = np.array(adj["weekday_multipliers"])
        # The shop's pattern, rescaled for this product: the same days up and down, each week keeping the model's total.
        for week in range(H // 7):
            span = slice(week * 7, week * 7 + 7)
            np.testing.assert_allclose(expected[span] / expected[span][0], shop[span] / shop[span][0])
        np.testing.assert_allclose(adj["factor_multipliers"], expected)
        np.testing.assert_allclose(np.array(adj["daily"]), np.array(base["daily"]) * expected)
        for week in range(H // 7):
            span = slice(week * 7, week * 7 + 7)
            self.assertAlmostEqual(sum(adj["daily"][span]), sum(base["daily"][span]), places=6)
        self.assertEqual(base["factor_multipliers"], [1.0] * H)
        self.assertIsNone(base["weekday_multipliers"])
        self.assertAlmostEqual(adj["totals"]["d7"], sum(adj["daily"][:7]))
        # The weekday factor only shares out each week: the 28 days' total and its band stay the model's.
        self.assertAlmostEqual(adj["totals"]["d28"], base["totals"]["d28"], places=6)
        line = next(entry for entry in adj["comparison"] if entry["model"] == adj["model"])
        for window in ("d7", "d14", "d28"):
            self.assertAlmostEqual(line["totals"][window], adj["totals"][window])
        # With the level correction on top, both apply.
        both = payload(self.ds, sku, self.origin, mutate=lambda item: item.update(variant_id="both", adjustments={"weekday": weekday}, calibration_scale=1.2))
        np.testing.assert_allclose(self.run_engine([both])["results"][0]["daily"], np.array(base["daily"]) * expected * 1.2)

    def test_factors_follow_the_promotion_days_and_the_event_windows_and_skip_the_fallback(self):
        from abcml.serving.adjustments import FactorAdjustments, day_multipliers, event_phases
        # 20/10: five days of build-up and the day itself, then two days after.
        self.assertIn(("gift", "buildup"), event_phases(date(2026, 10, 15)))
        self.assertIn(("gift", "buildup"), event_phases(date(2026, 10, 20)))
        self.assertIn(("gift", "after"), event_phases(date(2026, 10, 22)))
        self.assertEqual(event_phases(date(2026, 10, 23)), set())
        discounts = np.zeros(H)
        discounts[3:6] = 0.2
        discounts[6] = 0.03  # too shallow to count as a promotion
        adjustments = FactorAdjustments.model_validate({"promotion": 1.5, "events": {"gift": {"buildup": 1.4, "after": 0.8}}})
        values = day_multipliers(date(2026, 10, 1), discounts, adjustments)
        self.assertEqual(list(values[:3]), [1.0, 1.0, 1.0])
        self.assertEqual(list(values[3:6]), [1.5, 1.5, 1.5])
        self.assertEqual(values[6], 1.0)
        self.assertAlmostEqual(values[16], 1.4)  # 17/10
        self.assertAlmostEqual(values[20], 0.8)  # 21/10
        # A promotion inside an event's build-up takes both, within the limits.
        discounts[16] = 0.3
        self.assertAlmostEqual(day_multipliers(date(2026, 10, 1), discounts, adjustments)[16], 2.0)
        # The shop's own context for promotion days inside the build-up goes on top, only where both fall.
        overlapping = FactorAdjustments.model_validate({"promotion": 1.2, "events": {"gift": {"buildup": 1.3}}, "overlaps": {"gift": {"buildup": 0.8}}})
        values = day_multipliers(date(2026, 10, 1), discounts, overlapping)
        self.assertAlmostEqual(values[16], 1.2 * 1.3 * 0.8)  # 17/10, promoted
        self.assertAlmostEqual(values[15], 1.3)  # 16/10, no promotion: the context does not apply
        self.assertAlmostEqual(values[4], 1.2)  # 05/10, a promotion outside any event
        self.assertAlmostEqual(day_multipliers(date(2026, 10, 1), discounts, overlapping, with_events=False)[16], 1.2)
        with self.assertRaises(ValueError):
            FactorAdjustments.model_validate({"overlaps": {"gift": {"buildup": 2.5}}})
        with self.assertRaises(ValueError):
            FactorAdjustments.model_validate({"weekday": [1, 1, 1, 1, 1, 1, 3]})
        # With the forecast they go on, the weekday factors are rescaled week by week so each week keeps its total.
        from abcml.serving.adjustments import weekday_multipliers
        shop = FactorAdjustments.model_validate({"weekday": [0.9, 0.9, 1.0, 1.0, 1.0, 1.1, 1.1]})
        base = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 3.0, 3.0] * 4)  # 5/10/2026 is a Monday
        shared = weekday_multipliers(date(2026, 10, 5), H, shop, base)
        for week in range(H // 7):
            span = slice(week * 7, week * 7 + 7)
            self.assertAlmostEqual(float((base[span] * shared[span]).sum()), float(base[span].sum()))
        self.assertAlmostEqual(shared[5] / shared[0], 1.1 / 0.9)
        self.assertLess(shared[5], 1.1)  # the busy weekend would have lifted the week: its factor gives a little back
        np.testing.assert_allclose(weekday_multipliers(date(2026, 10, 5), H, shop), [0.9, 0.9, 1.0, 1.0, 1.0, 1.1, 1.1] * 4)
        self.assertEqual(list(weekday_multipliers(date(2026, 10, 5), H, None, base)), [1.0] * H)
        # The month's phases (days 1-10, 11-20, 21 to the end) go on top of the weekday, every day.
        monthly = FactorAdjustments.model_validate({"weekday": [1, 1, 1, 1, 1, 1.2, 1], "month_cycle": [1.1, 1.0, 0.9]})
        values = day_multipliers(date(2026, 10, 1), np.zeros(H), monthly)
        self.assertAlmostEqual(values[0], 1.1)  # Thursday 1/10
        self.assertAlmostEqual(values[2], 1.2 * 1.1)  # Saturday 3/10
        self.assertAlmostEqual(values[10], 1.0)  # Sunday 11/10
        self.assertAlmostEqual(values[20], 0.9)  # Wednesday 21/10
        self.assertAlmostEqual(values[23], 1.2 * 0.9)  # Saturday 24/10
        with self.assertRaises(ValueError):
            FactorAdjustments.model_validate({"month_cycle": [1.1, 1.0]})
        with self.assertRaises(ValueError):
            FactorAdjustments.model_validate({"month_cycle": [2.5, 1.0, 1.0]})
        # The baseline forecast was never measured against the factors, so it does not take them.
        history = [{"date": (date(2026, 3, 1) - timedelta(days=59 - i)).isoformat(), "units_sold": 1 if i % 12 == 0 else 0, "stockout": False}
                   for i in range(60)]
        plan = [{"date": (date(2026, 3, 2) + timedelta(days=i)).isoformat()} for i in range(H)]
        body = {"request_id": "f", "as_of": "2026-03-01", "variants": [
            {"variant_id": "plain", "history": history, "plan": plan},
            {"variant_id": "adj", "history": history, "plan": plan, "adjustments": {"weekday": [1.3] * 7}}]}
        plain, adj = Engine(self.engine.predictor, EngineConfig(), "on").run(RequestV2.model_validate(body))["results"]
        self.assertEqual(adj["model"], "MEAN_28")
        self.assertAlmostEqual(adj["totals"]["d28"], plain["totals"]["d28"])
        self.assertEqual(adj["factor_multipliers"], [1.0] * H)

    def test_promotion_and_event_share_what_they_did_together_fairly(self):
        from abcml.serving.adjustments import event_phases
        from abcml.serving.engine import shapley_pair
        promo, event = shapley_pair(np.array([18.0]), np.array([13.0]), np.array([15.0]), np.array([10.0]))
        self.assertEqual((promo[0], event[0]), (5.0, 3.0))
        rng = np.random.default_rng(1)
        both, a, b, none = rng.uniform(1, 9, size=(4, 28))
        share_a, share_b = shapley_pair(both, a, b, none)
        np.testing.assert_allclose(share_a + share_b, both - none)
        # A promotion inside a gift build-up, on days the shop's own context lowers: every such day is shared with the event.
        dates = [date.fromisoformat(str(value)) for value in self.ds["dates"]]
        origin = next(t for t in range(200, 600) if any(("gift", "buildup") in event_phases(dates[t + step]) for step in range(3, 10)))
        inside = [step for step in range(14) if ("gift", "buildup") in event_phases(dates[origin + step])]

        def promoted(item, overlaps=None):
            for step, day in enumerate(item["plan"]):
                day["discount"] = 0.3 if step in inside else 0.0
            if overlaps:
                item["adjustments"] = {"overlaps": {"gift": {"buildup": overlaps}}}

        sku = self.skus[0]
        results = self.engine.run(request_of(self.ds, [
            payload(self.ds, sku, origin, mutate=promoted),
            payload(self.ds, sku, origin, mutate=lambda item: (promoted(item, 0.6), item.update(variant_id="ctx")))], origin))["results"]
        plain, context = results
        self.assertEqual([context["factor_multipliers"][step] for step in inside], [0.6] * len(inside))
        drivers = {driver["key"]: driver for driver in context["drivers"]}
        self.assertEqual(drivers["promotion"]["days_in_14"], len(inside))
        self.assertEqual(drivers["promotion"]["overlap_days"], len(inside))  # the context moved every one of them
        self.assertLess(drivers["promotion"]["effect"], {d["key"]: d for d in plain["drivers"]}["promotion"]["effect"])

    def test_the_promotion_factor_moves_the_price_response_only_where_there_is_a_discount(self):
        sku = self.skus[0]
        as_of = date.fromisoformat(str(self.ds["dates"][self.origin - 1])).isoformat()

        def response(adjustments):
            item = payload(self.ds, sku, self.origin, mutate=lambda row: ([day.update(discount=0.0) for day in row["plan"]], row.update(adjustments=adjustments)))
            request = PriceResponseRequest.model_validate({"request_id": "p", "as_of": as_of, "days": 14, "discounts": [0.2], "variant": item})
            return {entry["discount"]: entry for entry in self.engine.price_response(request)["levels"]}

        plain, lifted = response(None), response({"promotion": 1.5})
        self.assertAlmostEqual(lifted[0.0]["units"], plain[0.0]["units"])
        self.assertAlmostEqual(lifted[0.2]["units"], plain[0.2]["units"] * 1.5)
        self.assertGreater(lifted[0.2]["uplift"], plain[0.2]["uplift"])

    def test_a_weak_promotion_factor_never_makes_a_deeper_discount_sell_less(self):
        sku = self.skus[0]
        as_of = date.fromisoformat(str(self.ds["dates"][self.origin - 1])).isoformat()

        def response(adjustments):
            item = payload(self.ds, sku, self.origin, mutate=lambda row: ([day.update(discount=0.0) for day in row["plan"]], row.update(adjustments=adjustments)))
            request = PriceResponseRequest.model_validate({"request_id": "p", "as_of": as_of, "days": 14, "discounts": [0.1, 0.2, 0.3, 0.5], "variant": item})
            return self.engine.price_response(request)["levels"]

        plain = response(None)
        for adjustments in ({"promotion": 0.6}, {"promotion": 0.8, "overlaps": {"gift": {"buildup": 0.6}}}):
            levels = response(adjustments)
            units = [entry["units"] for entry in levels]
            self.assertEqual(units, sorted(units))
            self.assertAlmostEqual(units[0], plain[0]["units"])  # keeping the price is untouched
            self.assertTrue(all(entry["uplift"] >= 0 and entry["low"] <= entry["units"] <= entry["high"] for entry in levels))
        # Where the factor leaves a discount above keeping the price it is still the factor that sets it.
        weak = response({"promotion": 0.6})
        self.assertEqual(weak[1]["units"], weak[0]["units"])  # 10% off reads as adding nothing
        self.assertAlmostEqual(weak[-1]["units"], max(weak[0]["units"], plain[-1]["units"] * 0.6))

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


class ListPriceEngineTests(unittest.TestCase):
    """A model trained on a world whose list prices change, so the price features carry weight."""

    @classmethod
    def setUpClass(cls):
        cls.ds = generate(SimConfig(products=24, variants_per_product=2, days=640, seed=11, price_change_rate=3.0))
        frame = ft.build(cls.ds, 0, stride=7, seed=3)
        cls.engine = build_engine(cls.ds, frame, EngineConfig(sparse_rate=None))
        view = builder.DatasetView(cls.ds)
        cls.origin = 520
        cls.skus = [int(s) for s in np.flatnonzero(view.listed_before(cls.origin) >= 90)[:8]]

    def priced(self, sku, plan_factor=1.0):
        prices = self.ds["regular_price"]

        def mutate(item):
            first = self.origin - len(item["history"])
            for offset, day in enumerate(item["history"]):
                day["regular_price"] = float(prices[sku, first + offset])
            for day in item["plan"]:
                day["regular_price"] = float(prices[sku, self.origin - 1]) * plan_factor
        return payload(self.ds, sku, self.origin, mutate=mutate)

    def test_list_price_response_is_monotone_holds_the_current_price_and_clips(self):
        sku = self.skus[0]
        item = self.priced(sku)
        current = float(self.ds["regular_price"][sku, self.origin - 1])
        as_of = date.fromisoformat(str(self.ds["dates"][self.origin - 1])).isoformat()

        def ask(prices):
            return self.engine.price_response(PriceResponseRequest.model_validate(
                {"request_id": "p", "as_of": as_of, "days": 14, "list_prices": prices, "variant": item}))
        out = ask([current * 0.9, current * 1.1, current * 1.5])
        self.assertEqual(out["status"], "OK")
        self.assertAlmostEqual(out["current_price"], current, places=2)
        levels = [entry["list_price"] for entry in out["levels"]]
        self.assertEqual(levels, sorted(levels))
        self.assertEqual(len(levels), 4)  # the current price is always one of them
        units = [entry["units"] for entry in out["levels"]]
        self.assertEqual(units, sorted(units, reverse=True))
        self.assertGreater(units[0], units[2])  # 10% cheaper sells more than 10% dearer
        reference = next(entry for entry in out["levels"] if abs(entry["list_price"] - current) < 1e-6)
        self.assertAlmostEqual(reference["uplift"], 0.0)
        self.assertTrue(out["clipped"])
        at_limit = ask([current * 1.2])["levels"][-1]
        self.assertAlmostEqual(out["levels"][-1]["units"], at_limit["units"])  # +50% is simulated as +20%

    def test_a_planned_price_change_is_explained(self):
        results = self.engine.run(request_of(self.ds, [self.priced(sku, 1.2) for sku in self.skus], self.origin))["results"]
        drivers = [driver for result in results for driver in result["drivers"] if driver["key"] == "price"]
        self.assertTrue(drivers)
        self.assertTrue(all(driver["effect"] < 0 for driver in drivers))  # dearer sells less
        first_plan_day = date.fromisoformat(str(self.ds["dates"][self.origin])).isoformat()
        for driver in drivers:
            self.assertEqual(driver["change_date"], first_plan_day)  # the planned change is the newest
            self.assertAlmostEqual(driver["to_price"] / driver["from_price"], 1.2, places=4)

    def test_last_price_change_finds_the_newest_step_across_unknown_days(self):
        origin = date(2026, 3, 1)
        history = np.array([100, np.nan, 100, 120, np.nan, 120], dtype=np.float32)
        self.assertEqual(last_price_change(history, np.full(3, np.nan, dtype=np.float32), origin),
                         {"change_date": "2026-02-26", "from_price": 100.0, "to_price": 120.0})
        self.assertEqual(last_price_change(history, np.array([np.nan, 108, 108], dtype=np.float32), origin)["change_date"], "2026-03-02")
        self.assertIsNone(last_price_change(np.full(6, 100, dtype=np.float32), np.full(3, np.nan, dtype=np.float32), origin))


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
