import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

import lightgbm as lgb
import numpy as np

from abcml import features as ft
from abcml import model as runtime
from abcml.features import builder, schema
from abcml.model import artifact
from abcml.model.calibration import Calibration, LEVELS, WINDOWS, is_eventful
from abcml.simulator import SimConfig, generate
from abcml.training import data, evaluate, pipeline, train, worlds

H = schema.HORIZON


class WorldRoleTests(unittest.TestCase):
    def test_roles_are_disjoint_and_complete(self):
        seeds = [seed for group in worlds.ROLE_SEEDS.values() for seed in group]
        self.assertEqual(len(seeds), len(set(seeds)))
        self.assertEqual(worlds.role_of(101), worlds.TRAIN)
        self.assertEqual(worlds.role_of(311), worlds.TEST)
        with self.assertRaises(worlds.WorldRoleError):
            worlds.role_of(1)

    def test_a_world_loads_only_for_its_own_purpose(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for seed, purpose in ((301, worlds.TRAIN), (201, worlds.TRAIN), (101, worlds.TEST), (211, worlds.VALIDATION)):
                with self.assertRaises(worlds.WorldRoleError):
                    worlds.load_world(root, seed, purpose)
                with self.assertRaises(worlds.WorldRoleError):
                    data.frame_for(root, seed, purpose)

    def test_test_worlds_are_locked_outside_the_one_shot_run(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaisesRegex(worlds.WorldRoleError, "locked"):
                worlds.load_world(root, 301, worlds.TEST)
            with self.assertRaisesRegex(worlds.WorldRoleError, "locked"):
                data.frame_for(root, 311, worlds.TEST)
            with worlds.test_access():
                with self.assertRaises(FileNotFoundError):  # unlocked: the role check passes, the data is absent
                    worlds.load_world(root, 301, worlds.TEST)
            with self.assertRaisesRegex(worlds.WorldRoleError, "locked"):
                worlds.load_world(root, 301, worlds.TEST)

    def test_integration_worlds_are_locked_and_misspecified_ones_are_configured(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(worlds.WorldRoleError, "locked"):
                worlds.load_world(Path(folder), 401, worlds.INTEGRATION)
            with worlds.integration_access():
                with self.assertRaises(FileNotFoundError):
                    worlds.load_world(Path(folder), 401, worlds.INTEGRATION)
                with self.assertRaisesRegex(worlds.WorldRoleError, "locked"):  # the test worlds stay locked
                    worlds.load_world(Path(folder), 301, worlds.TEST)
        self.assertEqual(worlds.world_config(411).effect_scale, 0.7)
        self.assertEqual(worlds.world_config(401).effect_scale, 1.0)

    def test_world_configs_are_deterministic_and_diverse(self):
        self.assertEqual(worlds.world_config(104), worlds.world_config(104))
        scales = {worlds.world_config(seed).effect_scale for seed in worlds.ROLE_SEEDS[worlds.TRAIN]}
        self.assertGreater(len(scales), 3)
        self.assertEqual(worlds.world_config(311).effect_scale, 0.7)
        self.assertEqual(worlds.world_config(201).effect_scale, 1.0)


class CalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)

        def sample(count):
            rate = np.exp(rng.uniform(np.log(0.5), np.log(60), count))
            flag = rng.random(count) < 0.4
            return rate, np.where(flag, rng.poisson(rate * 1.3), rng.poisson(rate)).astype(float), flag

        fit_rate, fit_y, fit_flag = sample(40000)
        cls.test = sample(40000)
        cls.calibration = Calibration.fit({w: fit_rate for w in WINDOWS}, {w: fit_y for w in WINDOWS},
                                          {w: fit_flag for w in WINDOWS})

    def test_central_interval_coverage_on_fresh_data(self):
        rate, y, flag = self.test
        quantiles = self.calibration.quantiles(7, rate, flag)
        inside = (y >= quantiles[:, LEVELS.index(0.1)]) & (y <= quantiles[:, LEVELS.index(0.9)])
        self.assertTrue(0.78 <= inside.mean() <= 0.88, inside.mean())
        # Where counts are large the interval is not inflated by zero counts and matches the nominal level.
        self.assertTrue(0.77 <= inside[rate >= 8].mean() <= 0.84, inside[rate >= 8].mean())
        for mask in (flag, ~flag):
            self.assertTrue(0.76 <= inside[mask].mean() <= 0.90, inside[mask].mean())

    def test_quantiles_are_ordered_and_monotone_in_the_prediction(self):
        grid = np.exp(np.linspace(np.log(0.01), np.log(500), 400))
        for flag in (False, True):
            quantiles = self.calibration.quantiles(14, grid, np.full(len(grid), flag))
            self.assertTrue((np.diff(quantiles, axis=1) >= 0).all())
            self.assertTrue((np.diff(quantiles, axis=0) >= -1e-9).all())
            self.assertTrue((quantiles >= 0).all())

    def test_json_round_trip_and_eventful_helper(self):
        again = Calibration.from_json(json.loads(json.dumps(self.calibration.to_json())))
        grid = np.linspace(0.1, 80, 50)
        np.testing.assert_array_equal(again.quantiles(28, grid, grid > 40), self.calibration.quantiles(28, grid, grid > 40))
        discount = np.zeros((3, 7))
        discount[1, 4] = 0.2
        store_open = np.ones((3, 7), dtype=bool)
        store_open[2, 0] = False
        self.assertEqual(is_eventful(discount, store_open).tolist(), [False, True, True])


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = generate(SimConfig(products=12, variants_per_product=2, days=520, seed=7))
        cls.frame = ft.build(cls.ds, 0, stride=14, seed=3)
        cls.arrays = data.training_arrays(cls.frame)
        cls.params = {"num_leaves": 7, "min_data_in_leaf": 20, "min_data_per_group": 20}

    def fit(self, name="V1"):
        variant = train.VARIANTS[name]
        booster, _ = train.fit(variant, self.params, self.arrays, self.arrays, rounds=25, early_stopping=25)
        return variant, booster

    def test_training_is_deterministic(self):
        _, first = self.fit()
        _, second = self.fit()
        self.assertEqual(first.model_to_string(), second.model_to_string())

    def test_monotone_discount_constraint_is_respected(self):
        variant, booster = self.fit("V4")
        x, _, baseline = self.arrays
        sample = x[:2000].copy()
        higher = sample.copy()
        higher[:, schema.FEATURE_NAMES.index("discount")] += 0.15
        low = train.predict_rates(booster, variant, sample, baseline[:2000])
        high = train.predict_rates(booster, variant, higher, baseline[:2000])
        self.assertTrue((high >= low - 1e-9).all())
        self.assertGreater(float(np.abs(high - low).max()), 0)

    def test_variant_choice_prefers_constrained_models_within_tolerance(self):
        self.assertEqual(pipeline.choose({"V3": {"deviance": 0.8684}, "V4": {"deviance": 0.8685}}), "V4")
        self.assertEqual(pipeline.choose({"V3": {"deviance": 0.80}, "V4": {"deviance": 0.8685}}), "V3")

    def test_metrics(self):
        y = np.array([0.0, 1.0, 3.0])
        self.assertAlmostEqual(evaluate.poisson_deviance(y, y + 1e-12), 0, places=6)
        self.assertGreater(evaluate.poisson_deviance(y, np.array([2.0, 2.0, 2.0])), 0)
        table = evaluate.window_table(self.frame, self.frame.baseline.astype(float))
        self.assertEqual(len(table[7]["actual"]), len(self.frame) // H)
        report = evaluate.window_report(table)
        entry = report["7"]["all"]
        self.assertGreater(entry["windows"], 100)
        self.assertIsNotNone(entry["actual"]["mean_28"]["wape"])
        closed = ~self.frame.meta["target_open"].reshape(-1, H)[:, :7].all(axis=1)
        self.assertTrue((table[7]["model"][closed] <= table[7]["baseline_only"][closed] + 1e-9).all())


class ArtifactAndPredictorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = generate(SimConfig(products=12, variants_per_product=2, days=520, seed=7))
        cls.frame = ft.build(cls.ds, 0, stride=14, seed=3)
        arrays = data.training_arrays(cls.frame)
        cls.variant = train.VARIANTS["V1"]
        cls.booster, _ = train.fit(cls.variant, {"num_leaves": 7, "min_data_in_leaf": 20, "min_data_per_group": 20},
                                   arrays, arrays, rounds=25, early_stopping=25)
        table = evaluate.window_table(cls.frame, train.predict_rates(cls.booster, cls.variant, cls.frame.X, cls.frame.baseline))
        usable = {w: table[w]["usable"] for w in WINDOWS}
        cls.calibration = Calibration.fit(
            {w: table[w]["model"][usable[w]] for w in WINDOWS}, {w: table[w]["actual"][usable[w]] for w in WINDOWS},
            {w: table[w]["eventful"][usable[w]] for w in WINDOWS})
        cls.predictor = runtime.Predictor(cls.booster, offset=True, calibration=cls.calibration)

    def payload(self, sku: int, origin: int, closed_step: int | None = None):
        ds = self.ds
        dates = [date.fromisoformat(str(value)) for value in ds["dates"]]
        first = int(np.argmax(ds["listed"][sku]))
        history = [{"date": dates[t], "units_sold": int(ds["units_sold"][sku, t]), "stockout": bool(ds["stockout"][sku, t]),
                    "discount": float(ds["discount"][sku, t]), "store_open": bool(ds["store_open"][t])}
                   for t in range(first, origin)]
        plan = [{"date": dates[t], "discount": float(ds["discount"][sku, t]), "store_open": bool(ds["store_open"][t])}
                for t in range(origin, origin + H)]
        if closed_step is not None:
            plan[closed_step]["store_open"] = False
        group = builder.group_lookup_of(builder.group_totals(ds, str(ds["category"][sku]), origin))
        return ft.batch_from_payload(dates[origin - 1], str(ds["category"][sku]), str(ds["sector"][sku]), history, plan, group=group)

    def test_payload_path_matches_the_training_path(self):
        view = builder.DatasetView(self.ds)
        rng = np.random.default_rng(1)
        checked = 0
        for _ in range(30):
            sku, origin = int(rng.integers(0, self.ds.shape[0])), int(rng.integers(40, self.ds.shape[1] - H))
            if view.listed_before(origin)[sku] < schema.MIN_HISTORY:
                continue
            features, baseline = ft.compute_features(view.batch(np.array([sku]), origin))
            expected = self.predictor.rates(features.reshape(H, -1), np.repeat(baseline, H)) * view.store_open[origin:origin + H]
            actual = np.array(self.predictor.forecast(self.payload(sku, origin))[0]["daily"])
            np.testing.assert_allclose(actual, expected, rtol=1e-12)
            checked += 1
        self.assertGreater(checked, 15)

    def test_forecast_is_valid(self):
        sku, origin = 0, 300
        result = self.predictor.forecast(self.payload(sku, origin, closed_step=3))[0]
        daily = np.array(result["daily"])
        self.assertTrue((daily >= 0).all() and np.isfinite(daily).all())
        self.assertEqual(daily[3], 0.0)
        totals = result["totals"]
        self.assertTrue(totals["d7"] <= totals["d14"] <= totals["d28"])
        self.assertAlmostEqual(sum(result["segments"].values()), totals["d28"])
        self.assertAlmostEqual(result["segments"]["days_1_7"], totals["d7"])
        for window in ("d7", "d14", "d28"):
            values = [result["quantiles"][window][f"p{int(level * 100):02d}"] for level in LEVELS]
            self.assertEqual(values, sorted(values))
        self.assertGreaterEqual(result["daily_sigma"], 0)

    def test_artifact_round_trip_integrity_and_schema_guard(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "model"
            artifact.save(out, self.booster, self.calibration, variant="V1", offset=True, params={"a": 1}, extra={"k": 2})
            loaded = artifact.load(out)
            x, baseline = self.frame.X[:500], self.frame.baseline[:500]
            np.testing.assert_array_equal(loaded.rates(x, baseline), self.predictor.rates(x, baseline))
            self.assertEqual(loaded.metadata["dataset_kind"], artifact.DATASET_KIND)
            with self.assertRaises(FileExistsError):
                artifact.save(out, self.booster, self.calibration, variant="V1", offset=True, params={})
            metadata = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
            (out / "metadata.json").write_text(json.dumps(metadata | {"schema_hash": "0" * 64}), encoding="utf-8")
            with self.assertRaises(ValueError):
                artifact.load(out)
            (out / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
            with (out / "model.txt").open("a", encoding="utf-8") as file:
                file.write("\n")
            with self.assertRaises(ValueError):
                artifact.load(out)


class OlderSchemaTests(unittest.TestCase):
    def test_a_model_of_the_previous_schema_reads_its_own_columns_by_name(self):
        ds = generate(SimConfig(products=10, variants_per_product=2, days=500, seed=6))
        frame = ft.build(ds, 0, stride=21, seed=1)
        old_names = [name for name in schema.FEATURE_NAMES if name not in schema.FEATURE_GROUPS["group_season"]]
        columns = [schema.FEATURE_NAMES.index(name) for name in old_names]
        variant = train.VARIANTS["V4"]
        arrays = data.training_arrays(frame)
        booster, _ = train.fit(variant, {"num_leaves": 7, "min_data_in_leaf": 20}, arrays, arrays, rounds=10, early_stopping=10,
                               columns=columns)
        table = evaluate.window_table(frame, train.predict_rates(booster, variant, frame.X, frame.baseline, columns))
        usable = {w: table[w]["usable"] for w in WINDOWS}
        calibration = Calibration.fit({w: table[w]["model"][usable[w]] for w in WINDOWS}, {w: table[w]["actual"][usable[w]] for w in WINDOWS},
                                      {w: table[w]["eventful"][usable[w]] for w in WINDOWS})
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "model"
            artifact.save(out, booster, calibration, variant="old", offset=True, params={}, columns=columns)
            metadata = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
            older = metadata | {"schema_version": "features-v2", "schema_hash": "0" * 64, "feature_names": old_names, "feature_subset": None}
            (out / "metadata.json").write_text(json.dumps(older), encoding="utf-8")
            loaded = artifact.load(out)
            np.testing.assert_array_equal(loaded.rates(frame.X[:300], frame.baseline[:300]),
                                          train.predict_rates(booster, variant, frame.X[:300], frame.baseline[:300], columns))
            (out / "metadata.json").write_text(json.dumps(older | {"schema_version": "features-v1"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                artifact.load(out)


class SeasonHoldoutWorldTests(unittest.TestCase):
    def test_the_season_holdout_worlds_are_locked_and_have_other_seasons(self):
        for seed in worlds.ROLE_SEEDS_SEASON[worlds.SEASON_HOLDOUT]:
            self.assertEqual(worlds.role_of(seed), worlds.SEASON_HOLDOUT)
            with self.assertRaises(worlds.WorldRoleError):
                worlds.require_role(seed, worlds.SEASON_HOLDOUT)
            config = worlds.world_config(seed)
            self.assertEqual(config.price_change_rate, worlds.PRICE_CHANGE_RATE)
            self.assertTrue(config.season_shape != "cosine" or config.season_year_jitter > 0)
        with worlds.season_holdout_access():
            worlds.require_role(901, worlds.SEASON_HOLDOUT)
        with self.assertRaises(worlds.WorldRoleError):
            worlds.require_role(901, worlds.SEASON_HOLDOUT)


if __name__ == "__main__":
    unittest.main()
