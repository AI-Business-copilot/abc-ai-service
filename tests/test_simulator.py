import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from abcml import vn_calendar
from abcml.simulator import SimConfig, generate, load, save
from abcml.simulator import diagnostics

SMALL = dict(products=12, variants_per_product=2, start=date(2023, 1, 1), days=520)


def small(**changes) -> SimConfig:
    return SimConfig(**(SMALL | changes))


class SimulatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = generate(small(seed=7))

    def test_same_seed_is_identical_and_other_seed_differs(self):
        again = generate(small(seed=7))
        for name, values in self.ds.arrays.items():
            np.testing.assert_array_equal(values, again[name], name)
        other = generate(small(seed=8))
        self.assertFalse(np.array_equal(self.ds["units_sold"], other["units_sold"]))

    def test_sales_are_consistent_with_demand_and_stock(self):
        ds = self.ds
        units, latent = ds["units_sold"], ds["oracle_latent_demand"]
        self.assertTrue((units >= 0).all() and (ds["stock_end"] >= 0).all())
        self.assertTrue((units <= latent).all())
        np.testing.assert_array_equal(ds["oracle_lost_demand"], latent - units)
        flow = ds["stock_end"][:, 1:] - ds["stock_end"][:, :-1]
        np.testing.assert_array_equal(flow, (ds["received_qty"] + ds["units_returned"] - units)[:, 1:])
        self.assertTrue((ds["stockout"] == ((ds["stock_end"] == 0) & ds["listed"] & ds["store_open"][None, :])).all())

    def test_no_sales_when_closed_or_not_listed(self):
        ds = self.ds
        self.assertTrue((ds["units_sold"][:, ~ds["store_open"]] == 0).all())
        self.assertTrue((ds["oracle_latent_demand"][:, ~ds["store_open"]] == 0).all())
        self.assertTrue((ds["units_sold"][~ds["listed"]] == 0).all())
        self.assertTrue((ds["oracle_life"][~ds["listed"]] == 0).all())

    def test_store_closes_around_tet(self):
        ds = generate(small(tet_closure_days=4, world_jitter=0))
        days = [date.fromisoformat(str(value)) for value in ds["dates"]]
        closed = {day for day, is_open in zip(days, ds["store_open"]) if not is_open}
        expected = set()
        for year in (2023, 2024):
            tet = vn_calendar.event_dates(year)["tet"]
            expected |= {tet + timedelta(days=offset) for offset in range(-1, 3)}
        self.assertEqual(closed, {day for day in expected if day <= days[-1]})

    def test_promotions_lift_demand_and_dip_afterwards(self):
        ds = self.ds
        promo, discount = ds["oracle_promo"], ds["discount"]
        self.assertGreater((discount > 0).mean(), 0.05)
        self.assertTrue((promo[discount > 0] > 1).all())
        self.assertTrue((promo[discount == 0] <= 1 + 1e-6).all())
        self.assertLess(promo[discount == 0].min(), 1)
        self.assertLessEqual(discount.max(), 0.5)
        kinds = ds["promo_kind"]
        self.assertTrue(((kinds > 0) == (discount > 0)).all())

    def test_tet_calendar_effect_direction(self):
        ds = generate(small(world_jitter=0))
        days = [date.fromisoformat(str(value)) for value in ds["dates"]]
        tet = vn_calendar.event_dates(2023)["tet"]
        before, after = days.index(tet - timedelta(days=7)), days.index(tet + timedelta(days=10))
        self.assertTrue((ds["oracle_calendar"][:, before] > 1).all())
        self.assertTrue((ds["oracle_calendar"][:, after] < 1).all())

    def test_zero_effect_scale_removes_external_drivers(self):
        ds = generate(small(effect_scale=0))
        np.testing.assert_allclose(ds["oracle_calendar"], 1)
        np.testing.assert_allclose(ds["oracle_promo"], 1)
        stronger = generate(small(effect_scale=1.5, seed=ds.config["seed"]))
        self.assertGreater(np.abs(np.log(stronger["oracle_calendar"])).mean(), 0)

    def test_save_load_round_trip_and_integrity(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "ds"
            save(self.ds, out)
            loaded = load(out)
            np.testing.assert_array_equal(loaded["units_sold"], self.ds["units_sold"])
            self.assertEqual(loaded.config["seed"], 7)
            with self.assertRaises(FileExistsError):
                save(self.ds, out)
            with (out / "dataset.npz").open("ab") as file:
                file.write(b"x")
            with self.assertRaises(ValueError):
                load(out)

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            SimConfig(start=date(2018, 1, 1))
        with self.assertRaises(ValueError):
            SimConfig(start=date(2028, 1, 1), days=400)
        with self.assertRaises(ValueError):
            SimConfig(effect_scale=-1)

    def test_known_future_factors_have_headroom_in_shifted_windows(self):
        report = diagnostics.headroom(generate(SimConfig(products=60, seed=11)))
        self.assertTrue(report["passes"], report)
        self.assertGreater(report["shifted"]["expected"]["oracle_gain"], 0.3)


class PriceTests(unittest.TestCase):
    def test_without_price_changes_the_list_price_is_constant_and_has_no_effect(self):
        ds = generate(small(seed=7))
        price = ds["regular_price"]
        np.testing.assert_array_equal(price, np.repeat(price[:, :1], price.shape[1], axis=1))
        np.testing.assert_array_equal(ds["oracle_price"], 1.0)

    def test_price_changes_follow_the_product_and_move_demand_the_other_way(self):
        from abcml.simulator import config as cfg
        ds = generate(small(seed=7, price_change_rate=3.0))
        plain = generate(small(seed=7))
        price, effect = ds["regular_price"].astype(float), ds["oracle_price"].astype(float)
        relative = price / price[:, :1]
        self.assertTrue((relative != 1).any(axis=1).sum() >= 10)
        products = np.unique(ds["product_id"], return_inverse=True)[1]
        for product in np.unique(products):
            rows = price[products == product]
            np.testing.assert_array_equal(rows, np.repeat(rows[:1], len(rows), axis=0))
        changes = np.flatnonzero(np.abs(np.diff(np.log(price[0]))) > 0)
        self.assertTrue((np.diff(changes) >= cfg.PRICE_MIN_GAP).all())
        self.assertTrue((changes + 1 >= cfg.PRICE_MIN_GAP).all())
        settled = np.flatnonzero(np.abs(np.diff(np.log(price), axis=1)).max(axis=0) == 0)
        late = settled[settled > 60]
        up, down = relative[:, late] > 1.001, relative[:, late] < 0.999
        self.assertTrue((effect[:, late][up] < 1).all() and (effect[:, late][down] > 1).all())
        # The other streams are untouched: the same calendar, promotions and listings as without price changes.
        for name in ("discount", "listed", "oracle_weekday", "oracle_calendar", "oracle_promo"):
            np.testing.assert_array_equal(ds[name], plain[name], name)

    def test_a_sim_v3_world_loads_with_a_constant_price(self):
        import json
        ds = generate(small(seed=5))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "world"
            save(ds, out)
            arrays = {k: v for k, v in ds.arrays.items() if k not in ("regular_price", "oracle_price")}
            np.savez_compressed(out / "dataset.npz", **arrays)
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            import hashlib
            manifest |= {"dataset_version": "sim-v3", "sha256": hashlib.sha256((out / "dataset.npz").read_bytes()).hexdigest()}
            (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            loaded = load(out)
        np.testing.assert_array_equal(loaded["regular_price"], 1.0)
        np.testing.assert_array_equal(loaded["oracle_price"], 1.0)
        np.testing.assert_array_equal(loaded["units_sold"], ds["units_sold"])


class SeasonShapeTests(unittest.TestCase):
    """Season options of the season holdout worlds; the defaults leave every other world as it was."""

    base = dict(products=8, variants_per_product=2, days=800, seed=21)

    def test_default_options_keep_the_world_unchanged(self):
        plain = generate(SimConfig(**self.base))
        explicit = generate(SimConfig(**self.base, season_shape="cosine", season_amp_scale=1.0, season_peak_shift=0,
                                      season_year_jitter=0.0))
        for name in ("units_sold", "oracle_season", "stockout"):
            np.testing.assert_array_equal(plain[name], explicit[name])

    def test_shapes_stay_within_the_amplitude_and_change_only_the_season(self):
        plain = generate(SimConfig(**self.base))
        for options in ({"season_shape": "abrupt"}, {"season_shape": "plateau"}, {"season_year_jitter": 20.0},
                        {"season_peak_shift": 30}):
            other = generate(SimConfig(**self.base, **options))
            self.assertFalse(np.array_equal(plain["oracle_season"], other["oracle_season"]), options)
            self.assertTrue((other["oracle_season"] >= 0.2 - 1e-9).all() and (other["oracle_season"] <= 1.8 + 1e-9).all())
            np.testing.assert_array_equal(plain["oracle_weekday"], other["oracle_weekday"])
        abrupt = generate(SimConfig(**self.base, season_shape="abrupt"))["oracle_season"]
        # An abrupt season spends more of the year near its high and low than the cosine does.
        deviation = lambda season: np.mean(np.abs(season - 1) > 0.8 * np.abs(season - 1).max(axis=1, keepdims=True))
        self.assertGreater(deviation(abrupt), deviation(plain["oracle_season"]))

    def test_invalid_season_options_are_refused(self):
        for options in ({"season_shape": "square"}, {"season_amp_scale": -1.0}, {"season_year_jitter": -1.0}):
            with self.assertRaises(ValueError):
                SimConfig(**self.base, **options)


if __name__ == "__main__":
    unittest.main()
