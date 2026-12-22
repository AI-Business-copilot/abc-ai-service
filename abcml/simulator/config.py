"""Assumptions of the simulated Vietnamese retail world.

Every number here is an uncalibrated assumption chosen to be plausible, not an estimate
from real data. `SimConfig.world_jitter` randomises them per seed and
`SimConfig.effect_scale` scales the external drivers (events, holidays, salary, promotions)
so that robustness to wrong assumptions can be tested later.
"""

from dataclasses import asdict, dataclass
from datetime import date, timedelta

from abcml import vn_calendar

SECTORS = ("fashion", "cosmetics")
EVENT_GROUPS = ("tet", "gift", "shopping_day", "school")


@dataclass(frozen=True)
class Category:
    name: str
    sector: str
    median_rate: float  # units per variant per day
    weekday: tuple  # Monday..Sunday, normalised to mean 1
    season_amp: float
    season_peak_doy: int
    promo_elasticity: float  # lift = exp(elasticity * discount)
    affinity: tuple  # sensitivity to EVENT_GROUPS, 0 = unaffected


CATEGORIES = (
    Category("ao_thun", "fashion", 1.1, (0.9, 0.9, 0.9, 0.95, 1.1, 1.3, 1.25), 0.25, 170, 2.4, (1.0, 0.4, 0.8, 1.2)),
    Category("ao_khoac", "fashion", 0.55, (0.9, 0.9, 0.9, 0.95, 1.1, 1.3, 1.25), 0.45, 355, 2.6, (1.0, 0.4, 0.8, 0.6)),
    Category("quan_jean", "fashion", 0.8, (0.9, 0.9, 0.9, 0.95, 1.1, 1.3, 1.25), 0.10, 90, 2.3, (1.0, 0.4, 0.8, 1.2)),
    Category("vay_dam", "fashion", 0.7, (0.85, 0.85, 0.9, 0.95, 1.15, 1.4, 1.25), 0.20, 150, 2.5, (1.2, 1.2, 0.9, 0.2)),
    Category("phu_kien", "fashion", 0.6, (0.9, 0.9, 0.95, 1.0, 1.1, 1.2, 1.1), 0.05, 200, 2.2, (0.9, 1.0, 0.9, 0.2)),
    Category("cham_soc_da", "cosmetics", 1.0, (0.95, 0.95, 1.0, 1.0, 1.05, 1.1, 1.0), 0.08, 330, 3.0, (0.8, 0.6, 1.4, 0.0)),
    Category("trang_diem", "cosmetics", 0.8, (0.9, 0.9, 0.95, 1.0, 1.1, 1.25, 1.15), 0.05, 100, 2.8, (1.0, 1.2, 1.2, 0.0)),
    Category("nuoc_hoa_qua_tang", "cosmetics", 0.4, (0.85, 0.85, 0.9, 0.95, 1.1, 1.4, 1.35), 0.05, 355, 2.5, (1.1, 1.8, 1.0, 0.0)),
)


@dataclass(frozen=True)
class EventSpec:
    group: str
    pre: int  # days of build-up before the event date
    during: int  # days starting on the event date
    post: int  # days of recovery after the event
    effects: dict  # sector -> (pre peak, during, post dip) multipliers at affinity 1


EVENTS = {
    "tet": EventSpec("tet", 21, 7, 14, {"fashion": (1.6, 1.05, 0.7), "cosmetics": (1.4, 1.05, 0.75)}),
    "valentine": EventSpec("gift", 5, 1, 2, {"fashion": (1.10, 1.15, 0.95), "cosmetics": (1.30, 1.40, 0.95)}),
    "womens_day_intl": EventSpec("gift", 5, 1, 2, {"fashion": (1.2, 1.3, 0.95), "cosmetics": (1.4, 1.6, 0.92)}),
    "womens_day_vn": EventSpec("gift", 5, 1, 2, {"fashion": (1.2, 1.3, 0.95), "cosmetics": (1.4, 1.6, 0.92)}),
    "mothers_day": EventSpec("gift", 5, 1, 2, {"fashion": (1.1, 1.2, 0.95), "cosmetics": (1.2, 1.3, 0.95)}),
    "teachers_day": EventSpec("gift", 4, 1, 1, {"fashion": (1.0, 1.05, 1.0), "cosmetics": (1.1, 1.2, 0.97)}),
    "trung_thu": EventSpec("gift", 7, 1, 3, {"fashion": (1.05, 1.1, 0.95), "cosmetics": (1.1, 1.15, 0.95)}),
    "christmas": EventSpec("gift", 10, 3, 7, {"fashion": (1.2, 1.25, 0.85), "cosmetics": (1.25, 1.3, 0.85)}),
    "double_9_9": EventSpec("shopping_day", 2, 1, 2, {"fashion": (1.08, 1.25, 0.92), "cosmetics": (1.08, 1.25, 0.92)}),
    "double_10_10": EventSpec("shopping_day", 2, 1, 2, {"fashion": (1.08, 1.25, 0.92), "cosmetics": (1.08, 1.25, 0.92)}),
    "singles_day": EventSpec("shopping_day", 2, 1, 2, {"fashion": (1.1, 1.3, 0.9), "cosmetics": (1.1, 1.3, 0.9)}),
    "double_12_12": EventSpec("shopping_day", 2, 1, 2, {"fashion": (1.08, 1.25, 0.92), "cosmetics": (1.08, 1.25, 0.92)}),
    "black_friday": EventSpec("shopping_day", 3, 3, 3, {"fashion": (1.1, 1.3, 0.9), "cosmetics": (1.1, 1.3, 0.9)}),
    "back_to_school": EventSpec("school", 14, 1, 5, {"fashion": (1.2, 1.0, 0.9), "cosmetics": (1.0, 1.0, 1.0)}),
}

HOLIDAY_EFFECT = {"fashion": 1.12, "cosmetics": 1.05}  # public holidays outside the Tet break
SALARY_EFFECT = {"fashion": 1.06, "cosmetics": 1.05}  # days 5-10 of the month


@dataclass(frozen=True)
class Campaign:
    """Shop-wide promotion tied to a calendar event."""

    event: str
    start_offset: int
    length: int
    discounts: tuple
    probability: float
    groups: tuple = ()  # restrict to categories with positive affinity to these groups


CAMPAIGNS = (
    Campaign("tet", -14, 12, (0.10, 0.15, 0.20), 1.0),
    Campaign("valentine", -2, 3, (0.10, 0.15), 0.6),
    Campaign("womens_day_intl", -3, 5, (0.10, 0.15), 0.9),
    Campaign("womens_day_vn", -3, 5, (0.10, 0.15), 0.9),
    Campaign("singles_day", -1, 3, (0.15, 0.20, 0.30), 1.0),
    Campaign("double_9_9", 0, 1, (0.15, 0.20), 0.7),
    Campaign("double_10_10", 0, 1, (0.15, 0.20), 0.7),
    Campaign("double_12_12", 0, 1, (0.15, 0.20), 0.7),
    Campaign("black_friday", -1, 4, (0.20, 0.30, 0.40), 1.0),
    Campaign("christmas", -5, 8, (0.10, 0.15, 0.20), 0.9),
    Campaign("back_to_school", -10, 14, (0.10, 0.15), 0.9, ("school",)),
)
MID_YEAR_SALE = ((6, 15), 16, (0.20, 0.25, 0.30))  # (month, day), length, discounts
CATEGORY_PROMO_PER_YEAR = 5.0
CATEGORY_PROMO_DISCOUNTS = (0.10, 0.15, 0.20, 0.25)
FLASH_SALE_PER_PRODUCT_YEAR = 0.6
FLASH_SALE_DISCOUNTS = (0.20, 0.30, 0.50)
CAMPAIGN_PARTICIPATION = 0.9
CATEGORY_PROMO_PARTICIPATION = 0.85
MAX_DISCOUNT = 0.5

# List price changes (sim-v4). Off in SimConfig by default, which keeps a seed's sim-v3 world unchanged.
PRICE_MEDIAN = 250_000.0  # VND, first list price of a typical product
PRICE_SPREAD = 0.6  # sd of log price across products
PRICE_STEPS = (0.05, 0.10, 0.15, 0.20)  # size of one change
PRICE_UP_SHARE = 0.7  # most changes are increases (costs rise)
PRICE_MIN_GAP = 45  # days between two changes of one product, and before the first
PRICE_RELATIVE_MIN, PRICE_RELATIVE_MAX = 0.6, 1.8  # bounds of the price relative to the first one
PRICE_ELASTICITY = 1.5  # demand ~ price ** -elasticity once settled
PRICE_ELASTICITY_SPREAD = 0.3  # sd of log elasticity across products
REFERENCE_STRENGTH = 0.5  # extra short-term reaction, as a share of the settled one
REFERENCE_DAYS = 10.0  # e-folding time of that extra reaction

assert all(name in vn_calendar.EVENT_IDS for name in EVENTS)
assert all(spec.group in EVENT_GROUPS for spec in EVENTS.values())
assert all(campaign.event in vn_calendar.EVENT_IDS for campaign in CAMPAIGNS)


# Shapes of the yearly season (the season holdout worlds, 2026-12-22). "cosine" is the shape every other world has.
SEASON_SHAPES = ("cosine", "abrupt", "plateau")


@dataclass(frozen=True)
class SimConfig:
    seed: int = 42
    products: int = 150
    variants_per_product: int = 3
    start: date = date(2023, 1, 1)
    days: int = 1461
    world_jitter: float = 0.25  # sd of the log-normal perturbation of the assumptions above
    effect_scale: float = 1.0  # scales log-effects of events, holidays, salary and promotions
    promo_intensity: float = 1.0
    tet_closure_days: int | None = None  # None: 3-5 days chosen from the seed
    price_change_rate: float = 0.0  # list price changes per product per year (sim-v4); 0 = never
    # The yearly season; the defaults keep a seed's world as it was. "abrupt" switches between low and high season within a few
    # weeks, "plateau" holds a flat high and low season with ramps between them. `season_year_jitter` moves each year's season
    # earlier or later by a random number of days (its sd), so last year is a less exact guide.
    season_shape: str = "cosine"
    season_amp_scale: float = 1.0
    season_peak_shift: int = 0
    season_year_jitter: float = 0.0

    def __post_init__(self):
        if self.products < 1 or self.variants_per_product < 1:
            raise ValueError("products and variants_per_product must be positive")
        if self.days < 90:
            raise ValueError("days must be at least 90")
        if self.world_jitter < 0 or self.effect_scale < 0 or self.promo_intensity < 0 or self.price_change_rate < 0:
            raise ValueError("world_jitter, effect_scale, promo_intensity and price_change_rate must not be negative")
        if self.season_shape not in SEASON_SHAPES or self.season_amp_scale < 0 or self.season_year_jitter < 0:
            raise ValueError(f"season_shape must be one of {SEASON_SHAPES}; season_amp_scale and season_year_jitter not negative")
        if self.tet_closure_days is not None and not 0 <= self.tet_closure_days <= 7:
            raise ValueError("tet_closure_days must be between 0 and 7")
        if self.start < vn_calendar.SUPPORTED_FIRST or self.end > vn_calendar.SUPPORTED_LAST:
            raise ValueError(
                f"simulation must stay within {vn_calendar.SUPPORTED_FIRST}..{vn_calendar.SUPPORTED_LAST}")

    @property
    def end(self) -> date:
        return self.start + timedelta(days=self.days - 1)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["start"] = self.start.isoformat()
        return data
