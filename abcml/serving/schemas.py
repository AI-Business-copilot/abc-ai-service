"""Request schema of the v2 forecast API."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, field_validator, model_validator

from abcml.features import schema
from abcml.serving.adjustments import FactorAdjustments

MAX_VARIANTS = 200
MAX_HISTORY_DAYS = 730
MAX_DISCOUNT = 0.9
MAX_PRICE = 1_000_000_000  # list price per base unit, in the shop's currency
MAX_GROUPS = 500


class HistoryDay(BaseModel):
    model_config = ConfigDict(extra="forbid")
    date: date
    units_sold: StrictInt = Field(ge=0, le=1_000_000)
    stockout: StrictBool | None = None  # null: the closing stock of that day cannot be verified
    discount: float | None = Field(default=None, ge=0, le=MAX_DISCOUNT)  # realised average discount, null = none
    store_open: StrictBool | None = None  # null = open
    regular_price: float | None = Field(default=None, gt=0, le=MAX_PRICE)  # list price before discounts, null = unknown


class PlanDay(BaseModel):
    model_config = ConfigDict(extra="forbid")
    date: date
    discount: float = Field(default=0.0, ge=0, le=MAX_DISCOUNT)  # planned effective discount of the day
    store_open: StrictBool = True
    regular_price: float | None = Field(default=None, gt=0, le=MAX_PRICE)  # planned list price, null = the last known one


class GroupDay(BaseModel):
    """One day of a product group over the whole shop: units sold on clean days (listed, open, in stock, no discount) and
    how many products such days counted."""

    model_config = ConfigDict(extra="forbid")
    date: date
    units: float = Field(ge=0, le=1_000_000_000)
    products: StrictInt = Field(ge=0, le=1_000_000)

    @model_validator(mode="after")
    def _units_need_products(self):
        if self.products == 0 and self.units > 0:
            raise ValueError("units need at least one product")
        return self


class GroupHistory(BaseModel):
    model_config = ConfigDict(extra="forbid")
    group_id: str = Field(min_length=1, max_length=100)
    history: list[GroupDay] = Field(max_length=MAX_HISTORY_DAYS)

    @field_validator("history")
    @classmethod
    def _distinct_days(cls, days: list) -> list:
        if len({day.date for day in days}) != len(days):
            raise ValueError("group history days must be distinct")
        return days


def _distinct_groups(groups: list) -> list:
    if len({group.group_id for group in groups}) != len(groups):
        raise ValueError("group ids must be distinct")
    return groups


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
    group_id: str | None = Field(default=None, min_length=1, max_length=100)  # its entry in the request's `groups`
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
    # Daily totals of the product groups over the whole shop (not only these variants); left out by older backends.
    groups: list[GroupHistory] = Field(default_factory=list, max_length=MAX_GROUPS)

    @field_validator("groups")
    @classmethod
    def _distinct(cls, value: list) -> list:
        return _distinct_groups(value)


class PriceResponseRequest(BaseModel):
    """What would sales be if the whole period were sold at each of these discounts, or at each of these list prices?
    One variant, same history as predict. Exactly one of `discounts` and `list_prices` is given.

    The period starts at as_of + 2 (plan index 1): the backend's as_of is yesterday, so this is tomorrow. A list price
    holds from then on, as a lasting change of the price before discounts would."""

    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(min_length=1, max_length=100)
    as_of: date
    days: Literal[7, 14, 28]
    discounts: list[float] = Field(default_factory=list, max_length=12)
    list_prices: list[float] = Field(default_factory=list, max_length=12)
    variant: VariantV2
    groups: list[GroupHistory] = Field(default_factory=list, max_length=MAX_GROUPS)

    @field_validator("groups")
    @classmethod
    def _distinct(cls, value: list) -> list:
        return _distinct_groups(value)

    @field_validator("list_prices")
    @classmethod
    def _valid_list_prices(cls, values: list[float]) -> list[float]:
        if any(not 0 < value <= MAX_PRICE for value in values) or len(set(values)) != len(values):
            raise ValueError(f"list_prices must be distinct values in (0, {MAX_PRICE}]")
        return values

    @model_validator(mode="after")
    def _one_kind(self):
        if bool(self.discounts) == bool(self.list_prices):
            raise ValueError("give either discounts or list_prices")
        return self

    @field_validator("discounts")
    @classmethod
    def _valid_discounts(cls, values: list[float]) -> list[float]:
        if any(value < 0 or value > MAX_DISCOUNT for value in values) or len(set(values)) != len(values):
            raise ValueError("discounts must be distinct values in [0, 0.9]")
        return values
