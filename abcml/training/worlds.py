"""Roles of the simulated worlds. A seed can only be loaded for the purpose it is reserved for."""

import json
from contextlib import contextmanager
from datetime import date
from pathlib import Path

from abcml import simulator
from abcml.simulator import SimConfig, diagnostics

TRAIN, VALIDATION, CALIBRATION, TEST = "train", "validation", "calibration", "test"
ABLATION, STRESS, INTEGRATION = "ablation", "stress", "integration"
SEASON_HOLDOUT = "season_holdout"
ROLE_SEEDS = {
    TRAIN: tuple(range(101, 109)),
    ABLATION: tuple(range(121, 129)),
    VALIDATION: (201, 202),
    CALIBRATION: (211, 212),
    STRESS: (221, 222, 223, 224),
    TEST: (301, 302, 303, 304, 311, 312),
    INTEGRATION: (401, 402, 403, 404, 411, 412),
}
# sim-v4 worlds: the same roles and assumptions, plus list price changes; their own seeds, so no sim-v3 world (locked ones
# included) is ever regenerated under another name.
ROLE_SEEDS_V4 = {
    TRAIN: tuple(range(501, 509)),
    VALIDATION: (601, 602),
    CALIBRATION: (611, 612),
    STRESS: (621, 622, 623, 624),
    TEST: (701, 702, 703, 704, 711, 712),
    INTEGRATION: (801, 802, 803, 804, 811, 812),
}
PRICE_CHANGE_RATE = 1.0  # list price changes per product per year in sim-v4 worlds
# Season holdout worlds (2026-12-22): sim-v4 shops whose seasons have other shapes than every world the model or its features
# were chosen on. Locked; opened once by tools/season_evaluation.py to accept the group season features.
ROLE_SEEDS_SEASON = {SEASON_HOLDOUT: (901, 902, 903, 904)}
SEASON_CONFIGS = {
    901: {"season_shape": "abrupt"},
    902: {"season_shape": "plateau", "season_amp_scale": 1.3},
    903: {"season_year_jitter": 20.0, "season_peak_shift": 30},
    904: {"season_shape": "abrupt", "season_year_jitter": 15.0, "season_amp_scale": 1.2},
}
DEPLOY_ROLES = (TRAIN, VALIDATION, CALIBRATION, STRESS)


def deploy_seeds(role: str) -> tuple:
    """Development worlds of the deployed model: sim-v3 then sim-v4 (shops that never and that do change list prices)."""
    if role not in DEPLOY_ROLES:
        raise WorldRoleError(f"{role} worlds are not used to build the deployed model")
    return ROLE_SEEDS[role] + ROLE_SEEDS_V4[role]
LOCKED_ROLES = (TEST, INTEGRATION, SEASON_HOLDOUT)  # opened once, by their own acceptance run
TRAIN_EFFECT_SCALES = (0.8, 0.9, 1.0, 1.1, 1.2)
TRAIN_PROMO_INTENSITIES = (0.8, 1.0, 1.2)
TEST_EFFECT_SCALES = {311: 0.7, 312: 1.3, 411: 0.7, 412: 1.3,  # deliberately mis-specified worlds
                      711: 0.7, 712: 1.3, 811: 0.7, 812: 1.3}
# Development worlds with wrong assumptions: weaker and stronger drivers, fewer promotions, noisier coefficients.
STRESS_CONFIGS = {
    221: {"effect_scale": 0.7}, 222: {"effect_scale": 1.3}, 223: {"promo_intensity": 0.5}, 224: {"world_jitter": 0.5},
    621: {"effect_scale": 0.7}, 622: {"effect_scale": 1.3}, 623: {"promo_intensity": 0.5}, 624: {"world_jitter": 0.5},
}

# Forecast days of each purpose; origins are limited so that the whole 28-day window stays inside.
PERIODS = {
    TRAIN: (None, date(2024, 12, 31)),
    ABLATION: (None, date(2024, 12, 31)),
    VALIDATION: (date(2025, 1, 1), date(2025, 12, 31)),
    CALIBRATION: (date(2025, 1, 1), date(2025, 12, 31)),
    STRESS: (date(2025, 1, 1), date(2025, 12, 31)),
    TEST: (date(2026, 1, 1), date(2026, 12, 31)),
    INTEGRATION: (date(2026, 1, 1), date(2026, 12, 31)),
    SEASON_HOLDOUT: (date(2025, 1, 1), date(2025, 12, 31)),
}


class WorldRoleError(ValueError):
    pass


def role_of(seed: int) -> str:
    for table in (ROLE_SEEDS, ROLE_SEEDS_V4, ROLE_SEEDS_SEASON):
        for role, seeds in table.items():
            if seed in seeds:
                return role
    raise WorldRoleError(f"seed {seed} has no reserved role")


def is_v4(seed: int) -> bool:
    return any(seed in seeds for seeds in ROLE_SEEDS_V4.values()) or seed in SEASON_CONFIGS


def world_config(seed: int) -> SimConfig:
    role = role_of(seed)
    prices = {"price_change_rate": PRICE_CHANGE_RATE} if is_v4(seed) else {}
    if role == TRAIN:
        index = (ROLE_SEEDS_V4 if is_v4(seed) else ROLE_SEEDS)[TRAIN].index(seed)
        return SimConfig(seed=seed, effect_scale=TRAIN_EFFECT_SCALES[index % len(TRAIN_EFFECT_SCALES)],
                         promo_intensity=TRAIN_PROMO_INTENSITIES[index % len(TRAIN_PROMO_INTENSITIES)], **prices)
    return SimConfig(seed=seed, **({"effect_scale": TEST_EFFECT_SCALES.get(seed, 1.0)} | STRESS_CONFIGS.get(seed, {}) | prices
                                   | SEASON_CONFIGS.get(seed, {})))


def world_path(root: Path, seed: int) -> Path:
    if seed in SEASON_CONFIGS:
        return root / f"sim-v4-season-seed{seed}"
    return root / f"sim-{'v4' if is_v4(seed) else 'v3'}-seed{seed}"


def ensure_world(root: Path, seed: int) -> Path:
    """Generate the world once; later calls reuse the directory."""
    path = world_path(root, seed)
    if not path.exists():
        data = simulator.generate(world_config(seed))
        report = {"summary": diagnostics.summarize(data), "headroom": diagnostics.headroom(data)}
        simulator.save(data, path, report["summary"])
        (path / "diagnostics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path


def require_role(seed: int, purpose: str) -> None:
    role = role_of(seed)
    if role != purpose:
        raise WorldRoleError(f"seed {seed} is reserved for {role}, not {purpose}")
    if role in LOCKED_ROLES and role not in _unlocked:
        raise WorldRoleError(f"the {role} worlds are locked; they are only opened by their one-shot run")


_unlocked: set = set()


@contextmanager
def _access(role: str):
    _unlocked.add(role)
    try:
        yield
    finally:
        _unlocked.discard(role)


def test_access():
    """Open the locked test worlds; used only by the one-shot test run."""
    return _access(TEST)


def integration_access():
    """Open the locked integration worlds; used only by the one-shot acceptance run of the deployed model."""
    return _access(INTEGRATION)


def season_holdout_access():
    """Open the locked season holdout worlds; used only by the one-shot season acceptance run."""
    return _access(SEASON_HOLDOUT)


def load_world(root: Path, seed: int, purpose: str):
    """Load a world for one purpose; refuses when the seed is reserved for another."""
    require_role(seed, purpose)
    return simulator.load(world_path(root, seed))
