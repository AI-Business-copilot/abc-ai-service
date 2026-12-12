"""Request schema of the v2 forecast API."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, field_validator

from abcml.features import schema
from abcml.serving.adjustments import FactorAdjustments

MAX_VARIANTS = 200
MAX_HISTORY_DAYS = 730
MAX_DISCOUNT = 0.9


class HistoryDay(BaseModel):
    model_config = ConfigDict(extra="forbid")
    date: date
    units_sold: StrictInt = Field(ge=0, le=1_000_000)
    stockout: StrictBool | None = None  # null: the closing stock of that day cannot be verified
    discount: float | None = Field(default=None, ge=0, le=MAX_DISCOUNT)  # realised average discount, null = none
    store_open: StrictBool | None = None  # null = open


class PlanDay(BaseModel):
    model_config = ConfigDict(extra="forbid")
    date: date
    discount: float = Field(default=0.0, ge=0, le=MAX_DISCOUNT)  # planned effective discount of the day
    store_open: StrictBool = True


class PastCorrections(BaseModel):
    """The corrections the backend would have sent on a past day, measured only from what was known then."""

    model_config = ConfigDict(extra="forbid")
    as_of: date  # the last day of sales of a backtest window's history
    calibration_scale: float | None = Field(default=None, ge=0.5, le=1.5)
    adjustments: FactorAdjustments | None = None


class VariantV2(BaseModel):
    model_config = ConfigDict(extra="forbid")
    variant_id: str = Field(min_length=1, max_length=100)
    category: str | None = Field(default=None, max_length=200)
    age_days: int | None = Field(default=None, ge=0, le=100_000)  # true age when the history window is shorter
    history: list[HistoryDay] = Field(max_length=MAX_HISTORY_DAYS)
    plan: list[PlanDay] = Field(min_length=schema.HORIZON, max_length=schema.HORIZON)
    # Level correction of this product learned from its own past forecasts; applies to whichever forecast is given.
    calibration_scale: float | None = Field(default=None, ge=0.5, le=1.5)
    # Weekday, promotion and event corrections of this shop that passed the backend's check; only model forecasts take them.
    adjustments: FactorAdjustments | None = None
    # Per backtest window, the corrections of that time, so the forecast as served is scored out of sample. Left out by
    # older backends: then only the model itself is scored. A window without an entry had no correction.
    backtest_corrections: list[PastCorrections] | None = Field(default=None, max_length=8)


class CalibrationInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scale: float = Field(default=1.0, ge=0.5, le=1.5)  # shop-level level correction learned from past forecasts


class RequestV2(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(min_length=1, max_length=100)
    as_of: date
    min_series_days: StrictInt = Field(default=28, ge=28, le=MAX_HISTORY_DAYS)
    calibration: CalibrationInput | None = None
    variants: list[VariantV2] = Field(min_length=1, max_length=MAX_VARIANTS)


class PriceResponseRequest(BaseModel):
    """What would sales be if the whole period were sold at each of these discounts? One variant, same history as predict.

    The period starts at as_of + 2 (plan index 1): the backend's as_of is yesterday, so this is tomorrow."""

    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(min_length=1, max_length=100)
    as_of: date
    days: Literal[7, 14, 28]
    discounts: list[float] = Field(min_length=1, max_length=12)
    variant: VariantV2

    @field_validator("discounts")
    @classmethod
    def _valid_discounts(cls, values: list[float]) -> list[float]:
        if any(value < 0 or value > MAX_DISCOUNT for value in values) or len(set(values)) != len(values):
            raise ValueError("discounts must be distinct values in [0, 0.9]")
        return values
