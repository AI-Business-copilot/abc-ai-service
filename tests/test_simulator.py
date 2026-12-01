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


if __name__ == "__main__":
    unittest.main()
