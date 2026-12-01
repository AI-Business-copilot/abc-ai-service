"""Calendar and event features of the forecast days (known in advance)."""

from datetime import date, timedelta
from functools import lru_cache

import numpy as np

from abcml import vn_calendar
from abcml.features import schema


@lru_cache(maxsize=None)
def _day_vector(day: date) -> np.ndarray:
    row = vn_calendar.calendar_row(day)
    values = [float(row[name]) for name in schema.CALENDAR_COLUMNS]
    for event_id in vn_calendar.EVENT_IDS:
        offset = vn_calendar.event_offset(day, event_id)
        values.append(float(offset) if abs(offset) <= schema.EVENT_CLIP else np.nan)
    vector = np.array(values, dtype=np.float32)
    vector.setflags(write=False)
    return vector


def future_calendar(origin: date, horizon: int = schema.HORIZON) -> dict:
    """Features of days origin .. origin+horizon-1 as {name: array[horizon]}."""
    table = np.stack([_day_vector(origin + timedelta(days=step)) for step in range(horizon)])
    names = schema.CALENDAR_COLUMNS + schema.EVENT_COLUMNS
    result = {name: table[:, index] for index, name in enumerate(names)}
    result["horizon_step"] = np.arange(1, horizon + 1, dtype=np.float32)
    return result
