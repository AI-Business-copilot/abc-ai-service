"""The shop's own corrections beyond the level, measured by the backend from past forecasts of this shop.

The backend compares what sold with what the model forecast, per weekday, per phase of the month, on promotion days and
around each group of calendar events, and sends a multiplier only once it has enough evidence and it made the newest weeks closer. They are
applied here, to the model's daily forecast, so totals, quantiles, confidence and the price response all move together.
"""

from datetime import date, timedelta
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from abcml import vn_calendar
from abcml.simulator.config import EVENTS

MIN_PROMOTION_DISCOUNT = 0.05  # the backend measures the promotion factor on days at least this deep
FACTOR_MIN, FACTOR_MAX = 0.5, 2.0
EventGroup = Literal["tet", "gift", "shopping_day", "school"]


class PhaseFactors(BaseModel):
    model_config = ConfigDict(extra="forbid")
    buildup: float | None = Field(default=None, ge=FACTOR_MIN, le=FACTOR_MAX)  # days before the event and its own days
    after: float | None = Field(default=None, ge=FACTOR_MIN, le=FACTOR_MAX)  # the days after it


class FactorAdjustments(BaseModel):
    model_config = ConfigDict(extra="forbid")
    weekday: list[float] | None = Field(default=None, min_length=7, max_length=7)  # Monday first
    month_cycle: list[float] | None = Field(default=None, min_length=3, max_length=3)  # days 1-10, 11-20, 21 to the end
    promotion: float | None = Field(default=None, ge=FACTOR_MIN, le=FACTOR_MAX)
    events: dict[EventGroup, PhaseFactors] | None = None
    # Promotion days inside an event phase, a context of the shop's own: multiplied on top of the promotion and event factors.
    overlaps: dict[EventGroup, PhaseFactors] | None = None

    def model_post_init(self, _context) -> None:
        for name in ("weekday", "month_cycle"):
            values = getattr(self, name)
            if values is not None and any(not FACTOR_MIN <= value <= FACTOR_MAX for value in values):
                raise ValueError(f"{name} factors must be in [{FACTOR_MIN}, {FACTOR_MAX}]")


def month_phase(day: date) -> int:
    """Days 1-10, 11-20 and 21 to the end of the month: 0, 1, 2."""
    return 0 if day.day <= 10 else 1 if day.day <= 20 else 2


def event_phases(day: date) -> set:
    """The (group, phase) pairs the day is in, with the event windows of the simulated worlds the model learned from."""
    found = set()
    for year in (day.year - 1, day.year, day.year + 1):
        if not vn_calendar.TABLE_FIRST_YEAR <= year <= vn_calendar.TABLE_LAST_YEAR:
            continue
        for name, when in vn_calendar.event_dates(year).items():
            spec = EVENTS.get(name)
            if spec is None:
                continue
            offset = (day - when).days
            if -spec.pre <= offset < spec.during:
                found.add((spec.group, "buildup"))
            elif spec.during <= offset < spec.during + spec.post:
                found.add((spec.group, "after"))
    return found


WEEK = 7


def weekday_multipliers(origin: date, horizon: int, adjustments: FactorAdjustments | None, base: np.ndarray | None = None) -> np.ndarray:
    """The weekday factor of each forecast day starting at `origin`; ones without one.

    The shop's weekday pattern only shares out the week the model forecast: with `base`, the product's daily forecast before
    the factors, each whole week from `origin` is rescaled so its total with the factors equals its total without them. The
    shop's factors average 1, but a product whose forecast is already higher on some days would otherwise gain or lose a little.
    A trailing part week is left as it is.
    """
    if adjustments is None or adjustments.weekday is None:
        return np.ones(horizon)
    values = np.array([adjustments.weekday[(origin + timedelta(days=step)).weekday()] for step in range(horizon)], dtype=float)
    if base is None:
        return values
    for start in range(0, horizon - WEEK + 1, WEEK):
        week = slice(start, start + WEEK)
        total, weighted = float(base[week].sum()), float((base[week] * values[week]).sum())
        if total > 0 and weighted > 0:
            values[week] *= total / weighted
    return values


def day_multipliers(origin: date, discounts: np.ndarray, adjustments: FactorAdjustments | None, with_events: bool = True,
                    base: np.ndarray | None = None) -> np.ndarray:
    """One multiplier per forecast day starting at `origin`; ones when nothing is adjusted.

    `with_events=False` reads the days as if no event fell on them, as the explanation does when it switches events off.
    `base`, the daily forecast the multipliers go on, keeps each week's total under the weekday factor (`weekday_multipliers`).
    """
    horizon = len(discounts)
    result = np.ones(horizon)
    if adjustments is None:
        return result
    weekdays = weekday_multipliers(origin, horizon, adjustments, base)
    for step in range(horizon):
        day = origin + timedelta(days=step)
        factor = float(weekdays[step])
        if adjustments.month_cycle is not None:
            factor *= adjustments.month_cycle[month_phase(day)]
        promoted = discounts[step] >= MIN_PROMOTION_DISCOUNT
        if adjustments.promotion is not None and promoted:
            factor *= adjustments.promotion
        for group, phase in (event_phases(day) if with_events and (adjustments.events or adjustments.overlaps) else ()):
            for table, applies in ((adjustments.events, True), (adjustments.overlaps, promoted)):
                phases = table.get(group) if table and applies else None
                value = getattr(phases, phase) if phases is not None else None
                if value is not None:
                    factor *= value
        result[step] = min(FACTOR_MAX, max(FACTOR_MIN, factor))
    return result
