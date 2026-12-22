"""Regular (list) price of each product and its demand effect (sim-v4).

A shop sometimes changes the list price of a product for good: a supplier raises its cost, a slow product is marked
down. Demand settles at a new level, `(price / first price) ** -elasticity`, and for a few weeks it overshoots, because
buyers still compare with the old price (a reference-price effect). Temporary discounts stay in `promotions` and apply
on top of whatever the list price is that day.
"""

import numpy as np

from abcml.simulator import config as cfg


def base_prices(rng: np.random.Generator, products: int) -> np.ndarray:
    """First list price of each product, VND rounded to the thousand."""
    raw = np.exp(rng.normal(np.log(cfg.PRICE_MEDIAN), cfg.PRICE_SPREAD, products))
    return np.maximum(np.round(raw / 1000) * 1000, 1000)


def schedule(rng: np.random.Generator, products: int, days: int, rate: float) -> np.ndarray:
    """Relative list price [product, day], 1 at the start; `rate` changes per product per year."""
    relative = np.ones((products, days))
    if rate <= 0:
        return relative
    for product in range(products):
        count = rng.poisson(rate * days / 365.25)
        if not count:
            continue
        starts = np.sort(rng.choice(np.arange(cfg.PRICE_MIN_GAP, days), size=min(count, days // cfg.PRICE_MIN_GAP),
                                    replace=False))
        kept, last = [], -cfg.PRICE_MIN_GAP
        for start in starts:
            if start - last >= cfg.PRICE_MIN_GAP:
                kept.append(int(start))
                last = start
        level = 1.0
        for start in kept:
            step = float(rng.choice(cfg.PRICE_STEPS))
            up = rng.random() < cfg.PRICE_UP_SHARE
            level = float(np.clip(level * (1 + step if up else 1 - step), cfg.PRICE_RELATIVE_MIN, cfg.PRICE_RELATIVE_MAX))
            relative[product, start:] = level
    return relative


def multiplier(relative: np.ndarray, elasticity: np.ndarray) -> np.ndarray:
    """Demand multiplier [sku, day] of the list price; `elasticity` [sku] already includes the effect scale."""
    skus, days = relative.shape
    level = np.exp(-elasticity[:, None] * np.log(relative))
    # Overshoot after each change: the step in log price, fading with REFERENCE_DAYS, weighted like the level effect.
    log_price = np.log(relative)
    jumps = np.diff(log_price, axis=1, prepend=log_price[:, :1])
    memory = np.zeros(skus)
    overshoot = np.zeros((skus, days))
    decay = np.exp(-1.0 / cfg.REFERENCE_DAYS)
    for day in range(days):
        memory = memory * decay + jumps[:, day]
        overshoot[:, day] = memory
    return level * np.exp(-cfg.REFERENCE_STRENGTH * elasticity[:, None] * overshoot)
