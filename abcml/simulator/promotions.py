"""Promotion schedule and its demand effect (uplift, fatigue and post-promotion dip)."""

from datetime import date

import numpy as np

from abcml import vn_calendar
from abcml.simulator import config as cfg

PROMO_KIND = {"none": 0, "campaign": 1, "category": 2, "flash": 3}
FATIGUE_PER_DAY = 0.03  # uplift decays after the first week of a continuous promotion
DIP_DAYS = 7
DIP_STRENGTH = 0.3  # share of the uplift that is pulled forward from the following week


def schedule(rng: np.random.Generator, days: list, product_category: np.ndarray, sku_product: np.ndarray,
             intensity: float) -> tuple:
    """Return (discount fraction [sku, day], promo kind [sku, day]); the highest discount wins."""
    skus, count = len(sku_product), len(days)
    discount = np.zeros((skus, count), dtype=np.float32)
    kind = np.zeros((skus, count), dtype=np.int8)
    sku_category = product_category[sku_product]
    products = len(product_category)

    def apply(mask: np.ndarray, start: int, length: int, value: float, label: str) -> None:
        low, high = max(start, 0), min(start + length, count)
        if low >= high or not mask.any():
            return
        window = discount[:, low:high]
        better = mask[:, None] & (value > window)
        window[better] = value
        kind[:, low:high][better] = PROMO_KIND[label]

    years = range(days[0].year - 1, days[-1].year + 2)
    first = days[0]
    group_affinity = np.array([category.affinity for category in cfg.CATEGORIES])
    for year in years:
        dates = vn_calendar.event_dates(year)
        for campaign in cfg.CAMPAIGNS:
            if rng.random() > min(1.0, campaign.probability * max(intensity, 0.0)):
                continue
            value = float(rng.choice(campaign.discounts))
            eligible = np.ones(len(cfg.CATEGORIES), dtype=bool)
            for group in campaign.groups:
                eligible &= group_affinity[:, cfg.EVENT_GROUPS.index(group)] > 0
            joins = rng.random(products) < cfg.CAMPAIGN_PARTICIPATION
            start = (dates[campaign.event] - first).days + campaign.start_offset
            apply(eligible[sku_category] & joins[sku_product], start, campaign.length, value, "campaign")
        (month, day), length, discounts = cfg.MID_YEAR_SALE
        if intensity > 0:
            start = (date(year, month, day) - first).days
            joins = rng.random(products) < cfg.CAMPAIGN_PARTICIPATION
            apply(joins[sku_product], start, length, float(rng.choice(discounts)), "campaign")

    years_covered = count / 365.25
    for category_index in range(len(cfg.CATEGORIES)):
        for _ in range(rng.poisson(cfg.CATEGORY_PROMO_PER_YEAR * intensity * years_covered)):
            joins = rng.random(products) < cfg.CATEGORY_PROMO_PARTICIPATION
            mask = (sku_category == category_index) & joins[sku_product]
            apply(mask, int(rng.integers(0, count)), int(rng.integers(5, 15)),
                  float(rng.choice(cfg.CATEGORY_PROMO_DISCOUNTS)), "category")
    for product in range(products):
        for _ in range(rng.poisson(cfg.FLASH_SALE_PER_PRODUCT_YEAR * intensity * years_covered)):
            apply(sku_product == product, int(rng.integers(0, count)), int(rng.integers(1, 4)),
                  float(rng.choice(cfg.FLASH_SALE_DISCOUNTS)), "flash")
    np.minimum(discount, cfg.MAX_DISCOUNT, out=discount)
    return discount, kind


def multiplier(discount: np.ndarray, elasticity: np.ndarray) -> np.ndarray:
    """Demand multiplier [sku, day]; `elasticity` already includes the effect scale."""
    skus, count = discount.shape
    result = np.ones((skus, count))
    run = np.zeros(skus)
    last_lift = np.ones(skus)
    age = np.full(skus, DIP_DAYS + 1.0)
    for index in range(count):
        depth = discount[:, index].astype(float)
        active = depth > 0
        run = np.where(active, run + 1, 0)
        fatigue = np.clip(1 - FATIGUE_PER_DAY * np.maximum(run - 7, 0), 0.6, 1.0)
        lift = np.exp(elasticity * depth * fatigue)
        age = np.where(active, 0, age + 1)
        dip = 1 - DIP_STRENGTH * (1 - 1 / last_lift) * (1 - (age - 1) / DIP_DAYS)
        last_lift = np.where(active, lift, last_lift)
        result[:, index] = np.where(active, lift, np.where(age <= DIP_DAYS, dip, 1.0))
    return result
