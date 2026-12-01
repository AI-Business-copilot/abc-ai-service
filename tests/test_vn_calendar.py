import unittest
from datetime import date

from abcml import vn_calendar as cal

# Published Vietnamese dates for mung 1 Tet.
TET = {
    2019: date(2019, 2, 5), 2020: date(2020, 1, 25), 2021: date(2021, 2, 12), 2022: date(2022, 2, 1),
    2023: date(2023, 1, 22), 2024: date(2024, 2, 10), 2025: date(2025, 1, 29), 2026: date(2026, 2, 17),
    2027: date(2027, 2, 6), 2028: date(2028, 1, 26),
}


class VnCalendarTests(unittest.TestCase):
    def test_tet_matches_published_dates(self):
        for year, expected in TET.items():
            self.assertEqual(cal.event_dates(year)["tet"], expected, year)

    def test_other_lunar_events(self):
        dates = cal.event_dates(2025)
        self.assertEqual(dates["gio_to"], date(2025, 4, 7))
        self.assertEqual(dates["trung_thu"], date(2025, 10, 6))
        self.assertEqual(dates["tet_eve"], date(2025, 1, 28))

    def test_floating_events(self):
        self.assertEqual(cal.event_dates(2025)["black_friday"], date(2025, 11, 28))
        self.assertEqual(cal.event_dates(2024)["black_friday"], date(2024, 11, 29))
        self.assertEqual(cal.event_dates(2025)["mothers_day"], date(2025, 5, 11))

    def test_public_holiday(self):
        self.assertTrue(cal.is_public_holiday(date(2026, 2, 16)))
        self.assertTrue(cal.is_public_holiday(date(2026, 2, 21)))
        self.assertFalse(cal.is_public_holiday(date(2026, 2, 22)))
        self.assertTrue(cal.is_public_holiday(date(2025, 9, 1)))
        self.assertFalse(cal.is_public_holiday(date(2024, 9, 1)))
        self.assertFalse(cal.is_public_holiday(date(2026, 3, 8)))

    def test_event_offset_uses_nearest_occurrence(self):
        self.assertEqual(cal.event_offset(date(2026, 2, 10), "tet"), -7)
        self.assertEqual(cal.event_offset(date(2026, 2, 20), "tet"), 3)
        # Late December 2026 is closer to Tet 2027 (6 Feb) than to Tet 2026.
        self.assertEqual(cal.event_offset(date(2026, 12, 30), "tet"), -38)
        self.assertEqual(cal.event_offset(date(2025, 11, 11), "singles_day"), 0)

    def test_calendar_row(self):
        row = cal.calendar_row(date(2026, 2, 28))
        self.assertEqual((row["weekday"], row["is_weekend"], row["days_to_month_end"]), (5, 1, 0))
        self.assertEqual(cal.calendar_row(date(2026, 12, 31))["days_to_month_end"], 0)
        self.assertEqual(cal.calendar_row(date(2026, 3, 7))["is_salary_window"], 1)

    def test_out_of_range_is_rejected(self):
        for day in (date(2018, 12, 31), date(2029, 1, 1)):
            with self.assertRaises(ValueError):
                cal.is_public_holiday(day)
        with self.assertRaises(ValueError):
            cal.event_offset(date(2025, 1, 1), "unknown")


if __name__ == "__main__":
    unittest.main()
