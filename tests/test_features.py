import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from abcml import vn_calendar
from abcml import features as ft
from abcml.features import builder, history_features, promo_features, schema, splits
from abcml.features.series import UNKNOWN_STOCKOUT, SeriesBatch
from abcml.simulator import SimConfig, generate
from abcml.simulator import config as sim_config
from abcml.simulator.dataset import SimDataset

L, H = schema.HISTORY_DAYS, schema.HORIZON


def make_batch(units=2.0, origin=date(2026, 3, 1), **changes) -> SeriesBatch:
    arrays = dict(
        origin=origin, category_id=np.array([0]), sector_id=np.array([0]), days_listed=np.array([L]),
        units=np.full((1, L), units, dtype=np.float32), stockout=np.zeros((1, L), dtype=np.int8),
        listed=np.ones((1, L), dtype=bool), store_open=np.ones((1, L), dtype=bool),
        discount=np.zeros((1, L), dtype=np.float32), future_discount=np.zeros((1, H), dtype=np.float32),
        future_open=np.ones((1, H), dtype=bool))
    arrays.update(changes)
    return SeriesBatch(**arrays)


class SchemaTests(unittest.TestCase):
    def test_schema_is_consistent(self):
        self.assertEqual(len(schema.FEATURE_NAMES), 74)
        self.assertEqual(schema.EVENT_COLUMNS, tuple(f"event_offset_{name}" for name in vn_calendar.EVENT_IDS))
        self.assertEqual(schema.CATEGORY_NAMES, tuple(category.name for category in sim_config.CATEGORIES))
        self.assertEqual(schema.SECTOR_NAMES, sim_config.SECTORS)
        self.assertEqual(schema.schema_hash(), schema.schema_hash())
        self.assertFalse([name for name in schema.FEATURE_NAMES if "oracle" in name or "latent" in name])
        future = set(schema.columns(*schema.FUTURE_GROUPS))
        self.assertEqual(future | set(schema.without(*schema.FUTURE_GROUPS)), set(range(len(schema.FEATURE_NAMES))))
        self.assertFalse(future & set(schema.without(*schema.FUTURE_GROUPS)))


class PromoFeatureTests(unittest.TestCase):
    def test_promotion_run_and_gaps(self):
        history = np.zeros((1, L))
        history[0, -2:] = 0.2  # promotion A started two days before the origin
        future = np.zeros((1, H))
        future[0, 0:2] = 0.2
        future[0, 5:8] = 0.3  # promotion B
        result = promo_features.promo_features(history, future)

        def at(name, step):
            return result[name][0, step]

        self.assertEqual((at("promo_run_length", 0), at("promo_days_left", 0), at("days_to_next_promo", 0)), (3, 1, 5))
        self.assertAlmostEqual(at("next_promo_depth", 0), 0.3)
        self.assertTrue(np.isnan(at("days_since_promo_end", 0)))
        self.assertEqual((at("promo_run_length", 1), at("promo_days_left", 1)), (4, 0))
        self.assertEqual((at("promo_run_length", 2), at("days_since_promo_end", 2), at("days_to_next_promo", 2)), (0, 1, 3))
        self.assertAlmostEqual(at("last_promo_depth", 2), 0.2)
        self.assertEqual((at("promo_run_length", 5), at("promo_days_left", 5)), (1, 2))
        self.assertTrue(np.isnan(at("days_to_next_promo", 5)))
        self.assertEqual((at("days_since_promo_end", 8), at("last_promo_depth", 8)), (1, 0.3))
        self.assertTrue(np.isnan(at("days_since_promo_end", 27)))  # 20 days after, beyond the 14-day cap
        self.assertAlmostEqual(at("mean_discount_horizon", 3), (2 * 0.2 + 3 * 0.3) / H)

    def test_closure_distances(self):
        history_open = np.ones((1, L), dtype=bool)
        history_open[0, -3:] = False
        future_open = np.ones((1, H), dtype=bool)
        future_open[0, 10] = False
        result = promo_features.closure_features(history_open, future_open)
        self.assertEqual((result["days_since_closed"][0, 0], result["days_until_closed"][0, 0]), (1, 10))
        self.assertEqual(result["days_since_closed"][0, 5], 6)
        self.assertEqual(result["days_since_closed"][0, 10], 11)
        self.assertEqual(result["days_until_closed"][0, 11], schema.CLOSURE_CAP)


class HistoryFeatureTests(unittest.TestCase):
    def test_constant_series(self):
        result = history_features.history_features(make_batch())
        for name in ("mean_7", "mean_14", "mean_28", "mean_56", "same_weekday_mean_8w", "lag364_mean_7", "lag364_level"):
            np.testing.assert_allclose(result[name], 2.0, err_msg=name)
        np.testing.assert_allclose(result["std_28"], 0)
        np.testing.assert_allclose(result["trend_7_28"], 1)
        np.testing.assert_allclose(result["weekday_ratio_hist"], 1)
        np.testing.assert_allclose(result["lag364_ratio"], 1)
        np.testing.assert_allclose(result["baseline_all"], (56 * 2 + 1.5) / 59)
        self.assertEqual((result["days_since_sale"][0], result["days_since_stockout"][0]), (1, 90))
        self.assertTrue((result["same_weekday_count"] == 8).all())

    def test_stockout_days_are_censored_and_unknown_days_ignored(self):
        stockout = np.zeros((1, L), dtype=np.int8)
        stockout[0, -3:] = 1
        stockout[0, -4] = UNKNOWN_STOCKOUT
        batch = make_batch(stockout=stockout)
        batch.units[0, -3:] = 0
        result = history_features.history_features(batch)
        self.assertAlmostEqual(float(result["mean_7"][0]), 2.0)  # only the 3 clean days count
        self.assertEqual(result["clean_count_28"][0], 24)
        self.assertEqual(result["days_since_stockout"][0], 1)
        self.assertAlmostEqual(float(result["stockout_share_28"][0]), 3 / 28)
        self.assertEqual(result["days_since_sale"][0], 4)

    def test_promotion_uplift_estimate(self):
        batch = make_batch()
        batch.discount[0, -50:-40] = 0.2
        batch.units[0, -50:-40] = 6
        result = history_features.history_features(batch)
        self.assertAlmostEqual(float(result["promo_uplift_112"][0]), 64 / 24)
        self.assertAlmostEqual(float(result["hist_discount_on_promo_112"][0]), 0.2, places=6)
        self.assertEqual((result["promo_uplift_n"][0], result["nonpromo_count"][0], result["baseline_count"][0]), (10, 46, 56))
        self.assertAlmostEqual(float(result["hist_promo_share_28"][0]), 0)
        self.assertAlmostEqual(float(result["baseline_all"][0]), (46 * 2 + 60 + 1.5) / 59)
        self.assertAlmostEqual(float(result["baseline_nonpromo"][0]), (46 * 2 + 1.5) / 49)
        self.assertEqual(history_features.baseline_rate(result)[0], result["baseline_nonpromo"][0])

    def test_short_history_has_missing_yearly_features_but_valid_baseline(self):
        end = date(2026, 3, 1)
        history = [{"date": end - timedelta(days=29 - i), "units_sold": 2, "stockout": False} for i in range(30)]
        plan = [{"date": end + timedelta(days=1 + i)} for i in range(H)]
        batch = ft.batch_from_payload(end, "unknown_category", None, history, plan)
        result = history_features.history_features(batch)
        self.assertTrue(np.isnan(result["lag364_mean_7"]).all())
        self.assertAlmostEqual(float(result["mean_28"][0]), 2.0)
        self.assertEqual((result["category_id"][0], result["sector_id"][0]), (schema.UNKNOWN_CATEGORY, schema.UNKNOWN_SECTOR))
        self.assertGreater(history_features.baseline_rate(result)[0], 0)

    def test_payload_validation(self):
        end = date(2026, 3, 1)
        history = [{"date": end - timedelta(days=29 - i), "units_sold": 1, "stockout": False} for i in range(30)]
        plan = [{"date": end + timedelta(days=1 + i)} for i in range(H)]
        broken = history[:10] + history[11:]
        with self.assertRaises(ValueError):
            ft.batch_from_payload(end, "ao_thun", "fashion", broken, plan)
        with self.assertRaises(ValueError):
            ft.batch_from_payload(end, "ao_thun", "fashion", history, plan[:-1])


class DatasetFeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = generate(SimConfig(products=12, variants_per_product=2, days=520, seed=7))
        cls.frame = ft.build(cls.ds, 0, stride=14, seed=3)

    def copy_dataset(self) -> SimDataset:
        return SimDataset(self.ds.config, {key: value.copy() for key, value in self.ds.arrays.items()})

    def test_no_leakage_from_the_future_or_oracle_state(self):
        origin, skus = 460, np.arange(self.ds.shape[0])
        reference, base = ft.compute_features(builder.DatasetView(self.ds).batch(skus, origin))
        rng = np.random.default_rng(0)
        mutated = self.copy_dataset()
        for name in mutated.arrays:
            if name.startswith("oracle_"):
                mutated.arrays[name] = (rng.random(mutated.arrays[name].shape) * 50).astype(mutated.arrays[name].dtype)
        mutated.arrays["units_sold"][:, origin:] = rng.integers(0, 30, mutated.arrays["units_sold"][:, origin:].shape)
        mutated.arrays["stockout"][:, origin:] = ~mutated.arrays["stockout"][:, origin:]
        mutated.arrays["listed"][:, origin:] = False
        mutated.arrays["discount"][:, origin + H:] = 0.5
        mutated.arrays["store_open"][origin + H:] = ~mutated.arrays["store_open"][origin + H:]
        features, baseline = ft.compute_features(builder.DatasetView(mutated).batch(skus, origin))
        np.testing.assert_array_equal(features, reference)
        np.testing.assert_array_equal(baseline, base)
        changed = self.copy_dataset()
        changed.arrays["units_sold"][:, origin - 5:origin] += 3
        features, _ = ft.compute_features(builder.DatasetView(changed).batch(skus, origin))
        self.assertFalse(np.allclose(features[:, 0, schema.FEATURE_NAMES.index("mean_7")],
                                     reference[:, 0, schema.FEATURE_NAMES.index("mean_7")]))

    def test_history_cap_hides_old_days_but_keeps_the_true_age(self):
        origin, skus = 460, np.arange(self.ds.shape[0])
        full = builder.DatasetView(self.ds).batch(skus, origin)
        capped = builder.DatasetView(self.ds, 60).batch(skus, origin)
        np.testing.assert_array_equal(capped.days_listed, full.days_listed)
        self.assertFalse(capped.listed[:, :schema.HISTORY_DAYS - 60].any())
        np.testing.assert_array_equal(capped.units[:, -60:], full.units[:, -60:])
        reference, _ = ft.compute_features(capped)
        older = self.copy_dataset()
        older.arrays["units_sold"][:, :origin - 60] += 5
        changed, _ = ft.compute_features(builder.DatasetView(older, 60).batch(skus, origin))
        np.testing.assert_array_equal(changed, reference)
        with self.assertRaises(ValueError):
            builder.DatasetView(self.ds, 10)

    def test_frames_built_with_a_history_cap_differ_from_full_history(self):
        full = ft.build(self.ds, 0, stride=14, seed=3)
        capped = ft.build(self.ds, 0, stride=14, seed=3, history_cap=60)
        self.assertEqual(capped.config["history_cap"], 60)
        self.assertEqual(len(capped), len(full))
        name = schema.FEATURE_NAMES.index("lag364_level")
        self.assertTrue(np.isnan(capped.X[:, name]).all())
        self.assertFalse(np.isnan(full.X[:, name]).all())

    def test_service_payload_path_matches_training_path(self):
        ds, view = self.ds, builder.DatasetView(self.ds)
        dates = [date.fromisoformat(str(value)) for value in ds["dates"]]
        rng = np.random.default_rng(1)
        checked = 0
        for _ in range(40):
            sku, origin = int(rng.integers(0, ds.shape[0])), int(rng.integers(40, ds.shape[1] - H))
            if view.listed_before(origin)[sku] < schema.MIN_HISTORY:
                continue
            first = int(np.argmax(ds["listed"][sku]))
            history = [{"date": dates[t], "units_sold": int(ds["units_sold"][sku, t]),
                        "stockout": bool(ds["stockout"][sku, t]), "discount": float(ds["discount"][sku, t]),
                        "store_open": bool(ds["store_open"][t])} for t in range(first, origin)]
            plan = [{"date": dates[t], "discount": float(ds["discount"][sku, t]), "store_open": bool(ds["store_open"][t])}
                    for t in range(origin, origin + H)]
            payload = ft.batch_from_payload(dates[origin - 1], str(ds["category"][sku]), str(ds["sector"][sku]), history, plan)
            expected, expected_base = ft.compute_features(view.batch(np.array([sku]), origin))
            actual, actual_base = ft.compute_features(payload)
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(actual_base, expected_base)
            checked += 1
        self.assertGreater(checked, 20)

    def test_labels_and_masks(self):
        frame, ds = self.frame, self.ds
        rng = np.random.default_rng(2)
        for row in rng.integers(0, len(frame), 300):
            sku, origin = int(frame.meta["sku_index"][row]), int(frame.meta["origin_index"][row])
            step = int(frame.meta["horizon_step"][row])
            target = origin + step - 1
            self.assertEqual(frame.y[row], ds["units_sold"][sku, target])
            usable = ds["listed"][sku, target] and ds["store_open"][target] and not ds["stockout"][sku, target]
            self.assertEqual(bool(frame.valid[row]), bool(usable))
            self.assertEqual(frame.eval_only["oracle_rate"][row], ds["oracle_rate"][sku, target])
            self.assertGreaterEqual(int(np.sum(ds["listed"][sku, :origin])), schema.MIN_HISTORY)
            self.assertEqual(frame.X[row, schema.FEATURE_NAMES.index("horizon_step")], step)
            self.assertEqual(int(frame.meta["origin_day"][row]), (np.datetime64(ds["dates"][origin]) - builder.DAY_ORIGIN).astype(int))
        self.assertGreater(frame.valid.mean(), 0.7)
        self.assertTrue((frame.baseline > 0).all())

    def test_calendar_columns_match_the_calendar(self):
        frame = self.frame
        names = schema.FEATURE_NAMES
        for row in np.random.default_rng(3).integers(0, len(frame), 100):
            target = date.fromisoformat(str(self.ds["dates"][int(frame.meta["origin_index"][row]) + int(frame.meta["horizon_step"][row]) - 1]))
            self.assertEqual(frame.X[row, names.index("weekday")], target.weekday())
            self.assertEqual(frame.X[row, names.index("day_of_month")], target.day)
            offset = vn_calendar.event_offset(target, "tet")
            value = frame.X[row, names.index("event_offset_tet")]
            if abs(offset) <= schema.EVENT_CLIP:
                self.assertEqual(value, offset)
            else:
                self.assertTrue(np.isnan(value))

    def test_origins_cover_every_weekday_and_series(self):
        meta = self.frame.meta
        weekday = (meta["origin_day"] + 3) % 7
        self.assertEqual(set(weekday.tolist()), set(range(7)))
        for sku in range(0, self.ds.shape[0], 4):
            self.assertGreaterEqual(len(set(weekday[meta["sku_index"] == sku].tolist())), 4)

    def test_values_are_finite_and_complete(self):
        frame = self.frame
        self.assertFalse(np.isinf(frame.X).any())
        for name in schema.NEVER_MISSING:
            self.assertFalse(np.isnan(frame.X[:, schema.FEATURE_NAMES.index(name)]).any(), name)
        self.assertEqual(frame.X.shape[1], len(schema.FEATURE_NAMES))
        self.assertEqual(frame.X.dtype, np.float32)

    def test_build_is_deterministic(self):
        again = ft.build(self.ds, 0, stride=14, seed=3)
        np.testing.assert_array_equal(again.X, self.frame.X)
        other = ft.build(self.ds, 0, stride=14, seed=4)
        self.assertFalse(np.array_equal(other.meta["origin_index"], self.frame.meta["origin_index"]))

    def test_regular_origins_keep_a_fixed_phase_per_series(self):
        frame = ft.build(self.ds, 0, stride=7, seed=3, regular=True)
        sku = int(np.flatnonzero(self.ds["launch_index"] <= 0)[0])
        origins = np.unique(frame.meta["origin_index"][frame.meta["sku_index"] == sku])
        self.assertGreater(len(origins), 20)
        self.assertTrue((np.diff(origins) == 7).all())
        weekdays = {int((value + 3) % 7) for value in frame.meta["origin_day"][frame.meta["sku_index"] == sku]}
        self.assertEqual(len(weekdays), 1)

    def test_origin_date_range_is_respected(self):
        frame = ft.build(self.ds, 0, stride=7, seed=3, first_origin_date=date(2023, 12, 1), last_origin_date=date(2024, 1, 31))
        days = frame.meta["origin_day"]
        self.assertTrue(((days >= (np.datetime64("2023-12-01") - builder.DAY_ORIGIN).astype(int))
                         & (days <= (np.datetime64("2024-01-31") - builder.DAY_ORIGIN).astype(int))).all())

    def test_split_purges_and_holds_out_products(self):
        periods = (splits.Period("train", None, date(2023, 12, 31)),
                   splits.Period("val", date(2024, 1, 1), date(2024, 3, 31)),
                   splits.Period("test", date(2024, 4, 1), date(2024, 6, 3)))
        masks = ft.split(self.frame, periods, holdout_fraction=0.5)
        origin, last = self.frame.meta["origin_day"], self.frame.meta["origin_day"] + H - 1
        day = lambda value: int((np.datetime64(value) - builder.DAY_ORIGIN).astype(int))
        self.assertTrue((last[masks["train"]] <= day("2023-12-31")).all())
        for name, start, end in (("val", "2024-01-01", "2024-03-31"), ("test", "2024-04-01", "2024-06-03")):
            for key in (name, f"{name}_unseen"):
                self.assertGreater(masks[key].sum(), 0, key)
                self.assertTrue((origin[masks[key]] >= day(start)).all() and (last[masks[key]] <= day(end)).all())
        held = splits.holdout_products(self.frame, 0.5)
        self.assertFalse((masks["train"] & held).any())
        self.assertTrue((held[masks["val_unseen"]]).all() and not held[masks["val"]].any())
        self.assertFalse((masks["val"] & masks["test"]).any() or (masks["train"] & masks["val"]).any())
        self.assertTrue((splits.holdout_products(self.frame, 0.5) == held).all())

    def test_frame_round_trip_and_integrity(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "frame"
            ft.save(self.frame, out)
            loaded = ft.load(out)
            np.testing.assert_array_equal(loaded.X, self.frame.X)
            np.testing.assert_array_equal(loaded.eval_only["oracle_rate"], self.frame.eval_only["oracle_rate"])
            self.assertEqual(loaded.names, schema.FEATURE_NAMES)
            with self.assertRaises(FileExistsError):
                ft.save(self.frame, out)
            with (out / "frame.npz").open("ab") as file:
                file.write(b"x")
            with self.assertRaises(ValueError):
                ft.load(out)

    def test_concatenate_keeps_world_ids(self):
        other = ft.build(self.ds, 1, stride=28, seed=0)
        joined = ft.concatenate([self.frame, other])
        self.assertEqual(len(joined), len(self.frame) + len(other))
        self.assertEqual(set(joined.meta["world_id"].tolist()), {0, 1})


if __name__ == "__main__":
    unittest.main()
