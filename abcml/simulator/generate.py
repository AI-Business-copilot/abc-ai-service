"""Simulate daily POS history: structured latent demand, negative binomial sales and stock."""

import numpy as np

from abcml.simulator import config as cfg
from abcml.simulator import factors, pricing, promotions
from abcml.simulator.dataset import SimDataset

PACK_SIZE = 2
RETURN_RATE = 0.03
RETURN_DELAY = 3
REVIEW_PERIOD = 7
SUPPLIER_DELAY_PROBABILITY = 0.05
SUPPLIER_DELAY_DAYS = 7
MAX_ARRIVAL_SLACK = 30


def _streams(seed: int) -> dict:
    # Child streams depend only on their position, so "price" (added in sim-v4) and "season" (season holdout worlds) leave the
    # earlier ones as they were.
    names = ("world", "sku", "promo", "demand", "stock", "price", "season")
    return dict(zip(names, (np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(len(names)))))


def _sample_skus(config: cfg.SimConfig, world: factors.World, rng: np.random.Generator) -> dict:
    products, variants = config.products, config.variants_per_product
    categories = cfg.CATEGORIES
    product_category = rng.integers(0, len(categories), products)
    median = np.array([category.median_rate for category in categories])[product_category]
    product_rate = median * np.exp(rng.normal(0, 0.55, products))
    shares = rng.dirichlet(np.full(variants, 6.0), products) * variants
    skus = products * variants
    sku_product = np.repeat(np.arange(products), variants)
    sku_category = product_category[sku_product]
    sector_index = np.array([cfg.SECTORS.index(category.sector) for category in categories])
    return {
        "product_category": product_category,
        "sku_product": sku_product,
        "category": sku_category,
        "sector": sector_index[sku_category],
        "base_rate": (product_rate[:, None] * shares).reshape(skus),
        "event_sensitivity": np.exp(rng.normal(0, 0.25, products))[sku_product],
        "promo_sensitivity": np.exp(rng.normal(0, 0.20, products))[sku_product],
        "dispersion": np.exp(rng.normal(np.log(5.0), 0.4, skus)),
        "lead_time": rng.choice([3, 5, 7], products)[sku_product],
        "safety": rng.uniform(0.0, 1.2, skus),
        "review_phase": rng.integers(0, REVIEW_PERIOD, skus),
    }


def _simulate_stock(rng: np.random.Generator, latent: np.ndarray, listed: np.ndarray, store_open: np.ndarray,
                    launch: np.ndarray, sku: dict) -> dict:
    skus, days = latent.shape
    units = np.zeros((skus, days), dtype=np.int32)
    received = np.zeros((skus, days), dtype=np.int32)
    returned = np.zeros((skus, days), dtype=np.int32)
    stock_end = np.zeros((skus, days), dtype=np.int32)
    arrivals = np.zeros((skus, days + MAX_ARRIVAL_SLACK), dtype=np.int64)
    in_transit = np.zeros(skus, dtype=np.int64)
    stock = np.zeros(skus, dtype=np.int64)
    list_start = np.maximum(launch, 0)
    lead, safety, base = sku["lead_time"], sku["safety"], sku["base_rate"]
    for day in range(days):
        live = listed[:, day]
        fresh = live if day == 0 else live & ~listed[:, day - 1]
        opening = np.ceil(base * (30 if day == 0 else 14 + lead) * 1.2).astype(np.int64) * fresh
        stock += opening
        received[:, day] += opening
        if store_open[day]:
            arriving = arrivals[:, day]
            stock += arriving
            received[:, day] += arriving
            in_transit -= arriving
            if day >= RETURN_DELAY:
                back = rng.binomial(units[:, day - RETURN_DELAY], RETURN_RATE)
                stock += back
                returned[:, day] = back
            sold = np.minimum(stock, latent[:, day]) * live
        else:
            arrivals[:, day + 1] += arrivals[:, day]
            sold = np.zeros(skus, dtype=np.int64)
        units[:, day] = sold
        stock -= sold
        stock_end[:, day] = stock
        if not store_open[day]:
            continue
        due = live & ((day + sku["review_phase"]) % REVIEW_PERIOD == 0)
        if not due.any():
            continue
        live_days = np.maximum(day - list_start + 1, 1)
        recent = units[:, max(0, day - 27):day + 1].sum(axis=1) / np.minimum(live_days, 28)
        rate = np.where(live_days < 7, base * 0.8, recent)
        horizon = REVIEW_PERIOD + lead
        target = rate * horizon * (1 + 0.5 * safety) + np.ceil(safety * np.sqrt(rate * horizon))
        need = target - (stock + in_transit)
        qty = np.where(due & (need >= 1), np.ceil(need / PACK_SIZE) * PACK_SIZE, 0).astype(np.int64)
        delay = np.where(rng.random(skus) < SUPPLIER_DELAY_PROBABILITY, SUPPLIER_DELAY_DAYS, 0)
        arrival = day + lead + rng.integers(0, 2, skus) + delay
        placed = np.flatnonzero(qty)
        np.add.at(arrivals, (placed, arrival[placed]), qty[placed])
        in_transit += qty
    return {"units": units, "received": received, "returned": returned, "stock_end": stock_end}


def generate(config: cfg.SimConfig) -> SimDataset:
    streams = _streams(config.seed)
    world = factors.sample_world(config, streams["world"])
    sku = _sample_skus(config, world, streams["sku"])
    skus = len(sku["sku_product"])
    days = factors.date_range(config.start, config.days)
    tables = factors.calendar_tables(days, world.closure_days)
    launch, listed, life = factors.lifecycle_factor(streams["sku"], skus, config.days)
    store_open = tables["store_open"]

    category = sku["category"]
    weekday = factors.weekday_factor(world, tables)[category]
    season = factors.season_factor(world, tables, config, streams["season"])[category]
    calendar = np.exp(factors.calendar_log_effect(
        world, tables, category, sku["sector"], sku["event_sensitivity"], config.effect_scale))
    discount, kind = promotions.schedule(
        streams["promo"], days, sku["product_category"], sku["sku_product"], config.promo_intensity)
    elasticity = world.elasticity[category] * sku["promo_sensitivity"] * config.effect_scale
    promo = promotions.multiplier(discount, elasticity)
    products = len(sku["product_category"])
    first_price = pricing.base_prices(streams["price"], products)
    relative = pricing.schedule(streams["price"], products, config.days, config.price_change_rate)[sku["sku_product"]]
    price_elasticity = cfg.PRICE_ELASTICITY * np.exp(
        streams["price"].normal(0, cfg.PRICE_ELASTICITY_SPREAD, products))[sku["sku_product"]] * config.effect_scale
    price = pricing.multiplier(relative, price_elasticity)

    rate = sku["base_rate"][:, None] * weekday * season * calendar * promo * price * life * listed * store_open[None, :]
    dispersion = sku["dispersion"][:, None]
    latent = streams["demand"].negative_binomial(dispersion, dispersion / (dispersion + rate)).astype(np.int32)
    stock = _simulate_stock(streams["stock"], latent, listed, store_open, launch, sku)

    units, stock_end = stock["units"], stock["stock_end"]
    arrays = {
        "dates": np.array([day.isoformat() for day in days], dtype="datetime64[D]"),
        "store_open": store_open,
        "variant_id": np.array([f"v3-{index:05d}" for index in range(skus)]),
        "product_id": np.array([f"p3-{index:04d}" for index in sku["sku_product"]]),
        "category": np.array([cfg.CATEGORIES[index].name for index in category]),
        "sector": np.array([cfg.SECTORS[index] for index in sku["sector"]]),
        "launch_index": launch.astype(np.int32),
        "units_sold": units,
        "units_returned": stock["returned"],
        "received_qty": stock["received"],
        "stock_end": stock_end,
        "stockout": (stock_end == 0) & listed & store_open[None, :],
        "listed": listed,
        "discount": discount,
        "promo_kind": kind,
        "regular_price": (first_price[sku["sku_product"]][:, None] * relative).astype(np.float32),
        "oracle_latent_demand": latent,
        "oracle_lost_demand": (latent - units).astype(np.int32),
        "oracle_rate": rate.astype(np.float32),
        "oracle_weekday": weekday.astype(np.float32),
        "oracle_season": season.astype(np.float32),
        "oracle_calendar": calendar.astype(np.float32),
        "oracle_promo": promo.astype(np.float32),
        "oracle_price": price.astype(np.float32),
        "oracle_life": (life * listed).astype(np.float32),
    }
    dataset = SimDataset(config.to_dict() | {"closure_days": world.closure_days}, arrays)
    dataset.validate()
    return dataset
