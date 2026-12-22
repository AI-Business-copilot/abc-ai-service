"""Deterministic demand multipliers: calendar, season, events and per-SKU lifecycle."""

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

from abcml import vn_calendar
from abcml.simulator import config as cfg

DRIFT_PERSISTENCE = 0.98
DRIFT_NOISE = 0.03


@dataclass(frozen=True)
class World:
    """Category-level assumptions after seed-dependent perturbation."""

    weekday: np.ndarray  # [category, 7]
    season_amp: np.ndarray  # [category]
    season_peak: np.ndarray  # [category]
    elasticity: np.ndarray  # [category]
    affinity: np.ndarray  # [category, event group]
    closure_days: int


def sample_world(config: cfg.SimConfig, rng: np.random.Generator) -> World:
    jitter = config.world_jitter
    categories = cfg.CATEGORIES
    count = len(categories)
    weekday = np.array([category.weekday for category in categories], dtype=float)
    weekday = 1 + (weekday - 1) * np.exp(rng.normal(0, jitter, (count, 1)))
    weekday = np.clip(weekday, 0.2, None)
    weekday /= weekday.mean(axis=1, keepdims=True)
    affinity = np.array([category.affinity for category in categories], dtype=float)
    affinity *= np.exp(rng.normal(0, jitter, affinity.shape))
    elasticity = np.array([category.promo_elasticity for category in categories], dtype=float)
    elasticity *= np.exp(rng.normal(0, jitter * 0.5, count))
    season_amp = np.array([category.season_amp for category in categories], dtype=float)
    season_amp *= np.exp(rng.normal(0, jitter, count))
    closure = config.tet_closure_days
    if closure is None:
        closure = int(rng.integers(3, 6))
    return World(
        weekday=weekday,
        season_amp=np.minimum(season_amp, 0.8),
        season_peak=np.array([category.season_peak_doy for category in categories], dtype=float),
        elasticity=elasticity,
        affinity=affinity,
        closure_days=closure,
    )


def date_range(start: date, days: int) -> list:
    return [start + timedelta(days=index) for index in range(days)]


def event_log_effects(days: list) -> np.ndarray:
    """Sum of log multipliers per [event group, sector, day] at affinity 1."""
    result = np.zeros((len(cfg.EVENT_GROUPS), len(cfg.SECTORS), len(days)))
    for event_id, spec in cfg.EVENTS.items():
        offsets = np.array([vn_calendar.event_offset(day, event_id) for day in days])
        since_end = offsets - spec.during
        for sector_index, sector in enumerate(cfg.SECTORS):
            pre, during, post = (np.log(value) for value in spec.effects[sector])
            effect = np.zeros(len(days))
            ramp = (offsets >= -spec.pre) & (offsets <= -1)
            effect[ramp] = pre * (spec.pre + offsets[ramp] + 1) / spec.pre
            effect[(offsets >= 0) & (offsets < spec.during)] = during
            recovery = (since_end >= 0) & (since_end < spec.post)
            effect[recovery] = post * (1 - since_end[recovery] / spec.post)
            result[cfg.EVENT_GROUPS.index(spec.group), sector_index] += effect
    return result


def calendar_tables(days: list, closure_days: int) -> dict:
    tet_offsets = np.array([vn_calendar.event_offset(day, "tet") for day in days])
    tet_break = (tet_offsets >= -1) & (tet_offsets <= 4)
    holiday = np.array([vn_calendar.is_public_holiday(day) for day in days]) & ~tet_break
    return {
        "event_log": event_log_effects(days),
        "holiday": holiday,
        "salary": np.array([5 <= day.day <= 10 for day in days]),
        "weekday": np.array([day.weekday() for day in days]),
        "day_of_year": np.array([day.timetuple().tm_yday for day in days]),
        "year": np.array([day.year for day in days]),
        "store_open": ~((tet_offsets >= -1) & (tet_offsets <= closure_days - 2)),
    }


def weekday_factor(world: World, tables: dict) -> np.ndarray:
    return world.weekday[:, tables["weekday"]]


def season_factor(world: World, tables: dict, config: cfg.SimConfig | None = None, rng: np.random.Generator | None = None) -> np.ndarray:
    default = config is None or (config.season_shape == "cosine" and config.season_amp_scale == 1.0
                                 and config.season_peak_shift == 0 and config.season_year_jitter == 0)
    if default:
        phase = 2 * np.pi * (tables["day_of_year"][None, :] - world.season_peak[:, None]) / 365.25
        return 1 + world.season_amp[:, None] * np.cos(phase)
    shift = np.full(len(tables["day_of_year"]), float(config.season_peak_shift))
    if config.season_year_jitter > 0:
        # One random shift per year, moving smoothly from one year's middle to the next.
        years = np.arange(tables["year"].min() - 1, tables["year"].max() + 2)
        offsets = rng.normal(0, config.season_year_jitter, len(years))
        position = tables["year"] + (tables["day_of_year"] - 183) / 365.25
        shift += np.interp(position, years, offsets)
    phase = 2 * np.pi * (tables["day_of_year"][None, :] - world.season_peak[:, None] - shift[None, :]) / 365.25
    wave = np.cos(phase)
    if config.season_shape == "abrupt":
        wave = np.tanh(4 * wave) / np.tanh(4)
    elif config.season_shape == "plateau":
        wave = np.clip(1.6 * wave, -1, 1)
    amplitude = np.minimum(world.season_amp * config.season_amp_scale, 0.8)
    return 1 + amplitude[:, None] * wave


def calendar_log_effect(world: World, tables: dict, category: np.ndarray, sector: np.ndarray,
                        sensitivity: np.ndarray, scale: float) -> np.ndarray:
    """Log multiplier [sku, day] from events, public holidays and the salary window."""
    affinity = world.affinity[category]  # [sku, group]
    events = tables["event_log"][:, sector, :]  # [group, sku, day]
    result = sensitivity[:, None] * np.einsum("sg,gst->st", affinity, events)
    holiday = np.log([cfg.HOLIDAY_EFFECT[name] for name in cfg.SECTORS])[sector]
    salary = np.log([cfg.SALARY_EFFECT[name] for name in cfg.SECTORS])[sector]
    result = result + holiday[:, None] * tables["holiday"][None, :] + salary[:, None] * tables["salary"][None, :]
    return scale * result


def lifecycle_factor(rng: np.random.Generator, skus: int, days: int) -> tuple:
    """Return (launch index, listed mask, multiplier) with ramp-up, decline and slow drift."""
    existing = rng.random(skus) < 0.65
    launch = np.where(existing, -rng.integers(0, 500, skus), rng.integers(0, max(1, days - 120), skus))
    lifespan = rng.uniform(500, 1500, skus)
    tau = rng.uniform(90, 240, skus)
    age = np.arange(days)[None, :] - launch[:, None]
    listed = age >= 0
    ramp = np.clip(0.5 + 0.5 * age / 28, 0.5, 1.0)
    decline = np.exp(-np.maximum(age - lifespan[:, None], 0) / tau[:, None])
    noise = rng.normal(0, DRIFT_NOISE, (skus, days))
    drift = np.zeros((skus, days))
    level = np.zeros(skus)
    for index in range(days):
        level = DRIFT_PERSISTENCE * level + noise[:, index]
        drift[:, index] = level
    return launch, listed, ramp * decline * np.exp(drift)
