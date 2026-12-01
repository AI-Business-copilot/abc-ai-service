"""Vietnamese retail calendar. Pure standard library so the service can import it.

Lunar dates come from a static table valid for 2018-2029 (see tools/build_lunar_table.py).
Queries are limited to SUPPORTED_FIRST..SUPPORTED_LAST so that the nearest event in the
neighbouring years is always available; anything outside raises ValueError.
"""

from datetime import date, timedelta
from functools import lru_cache

from abcml.lunar_table import LUNAR_EVENTS

SUPPORTED_FIRST = date(2019, 1, 1)
SUPPORTED_LAST = date(2028, 12, 31)
TABLE_FIRST_YEAR, TABLE_LAST_YEAR = min(LUNAR_EVENTS), max(LUNAR_EVENTS)

FIXED_EVENTS = {
    "new_year": (1, 1),
    "valentine": (2, 14),
    "womens_day_intl": (3, 8),
    "reunification_day": (4, 30),
    "labor_day": (5, 1),
    "childrens_day": (6, 1),
    "national_day": (9, 2),
    "back_to_school": (9, 5),
    "double_9_9": (9, 9),
    "double_10_10": (10, 10),
    "womens_day_vn": (10, 20),
    "singles_day": (11, 11),
    "teachers_day": (11, 20),
    "double_12_12": (12, 12),
    "christmas": (12, 24),
}
FLOATING_EVENTS = ("mothers_day", "black_friday")
LUNAR_EVENT_IDS = tuple(LUNAR_EVENTS[TABLE_FIRST_YEAR])
EVENT_IDS = tuple(sorted(set(FIXED_EVENTS) | set(FLOATING_EVENTS) | set(LUNAR_EVENT_IDS) | {"tet_eve"}))


def _check_year(year: int) -> None:
    if not TABLE_FIRST_YEAR <= year <= TABLE_LAST_YEAR:
        raise ValueError(f"calendar table covers {TABLE_FIRST_YEAR}-{TABLE_LAST_YEAR}, got {year}")


def _nth_weekday(year: int, month: int, weekday: int, nth: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (nth - 1))


@lru_cache(maxsize=None)
def event_dates(year: int) -> dict:
    """Date of every event that falls in the Gregorian year."""
    _check_year(year)
    result = {name: date(year, month, day) for name, (month, day) in FIXED_EVENTS.items()}
    result["mothers_day"] = _nth_weekday(year, 5, 6, 2)  # second Sunday of May
    result["black_friday"] = _nth_weekday(year, 11, 3, 4) + timedelta(days=1)  # day after Thanksgiving
    for name, value in LUNAR_EVENTS[year].items():
        result[name] = date.fromisoformat(value)
    result["tet_eve"] = result["tet"] - timedelta(days=1)
    return result


def _check_day(day: date) -> None:
    if not SUPPORTED_FIRST <= day <= SUPPORTED_LAST:
        raise ValueError(f"calendar supports {SUPPORTED_FIRST} to {SUPPORTED_LAST}, got {day}")


def is_public_holiday(day: date) -> bool:
    """Simplified official holidays: Tet from the eve to the 5th day, plus fixed and Hung Kings days."""
    _check_day(day)
    dates = event_dates(day.year)
    if dates["tet"] - timedelta(days=1) <= day <= dates["tet"] + timedelta(days=4):
        return True
    if day in (dates["new_year"], dates["gio_to"], dates["reunification_day"], dates["labor_day"], dates["national_day"]):
        return True
    # Since 2025 the National Day break also includes 1 September.
    return day.year >= 2025 and day == dates["national_day"] - timedelta(days=1)


def event_offset(day: date, event_id: str) -> int:
    """Signed days from the nearest occurrence of the event to `day` (negative: event is ahead)."""
    _check_day(day)
    if event_id not in EVENT_IDS:
        raise ValueError(f"unknown event {event_id}")
    offsets = [(day - event_dates(year)[event_id]).days for year in (day.year - 1, day.year, day.year + 1)]
    return min(offsets, key=lambda value: (abs(value), value))


def calendar_row(day: date) -> dict:
    """Numeric calendar attributes of a single date."""
    _check_day(day)
    month_end = (date(day.year + (day.month == 12), day.month % 12 + 1, 1) - timedelta(days=1)).day
    return {
        "weekday": day.weekday(),
        "is_weekend": int(day.weekday() >= 5),
        "day_of_month": day.day,
        "days_to_month_end": month_end - day.day,
        "month": day.month,
        "day_of_year": day.timetuple().tm_yday,
        "is_public_holiday": int(is_public_holiday(day)),
        "is_salary_window": int(5 <= day.day <= 10),
    }
