"""Roles of the simulated worlds. A seed can only be loaded for the purpose it is reserved for."""

import json
from datetime import date
from pathlib import Path

from abcml import simulator
from abcml.simulator import SimConfig, diagnostics

TRAIN, VALIDATION, CALIBRATION, TEST = "train", "validation", "calibration", "test"
ROLE_SEEDS = {
    TRAIN: tuple(range(101, 109)),
    VALIDATION: (201, 202),
    CALIBRATION: (211, 212),
    TEST: (301, 302, 303, 304, 311, 312),
}
TRAIN_EFFECT_SCALES = (0.8, 0.9, 1.0, 1.1, 1.2)
TRAIN_PROMO_INTENSITIES = (0.8, 1.0, 1.2)
TEST_EFFECT_SCALES = {311: 0.7, 312: 1.3}  # deliberately mis-specified worlds for the robustness study

# Forecast days of each purpose; origins are limited so that the whole 28-day window stays inside.
PERIODS = {
    TRAIN: (None, date(2024, 12, 31)),
    VALIDATION: (date(2025, 1, 1), date(2025, 12, 31)),
    CALIBRATION: (date(2025, 1, 1), date(2025, 12, 31)),
    TEST: (date(2026, 1, 1), date(2026, 12, 31)),
}


class WorldRoleError(ValueError):
    pass


def role_of(seed: int) -> str:
    for role, seeds in ROLE_SEEDS.items():
        if seed in seeds:
            return role
    raise WorldRoleError(f"seed {seed} has no reserved role")


def world_config(seed: int) -> SimConfig:
    role = role_of(seed)
    if role == TRAIN:
        index = ROLE_SEEDS[TRAIN].index(seed)
        return SimConfig(seed=seed, effect_scale=TRAIN_EFFECT_SCALES[index % len(TRAIN_EFFECT_SCALES)],
                         promo_intensity=TRAIN_PROMO_INTENSITIES[index % len(TRAIN_PROMO_INTENSITIES)])
    return SimConfig(seed=seed, effect_scale=TEST_EFFECT_SCALES.get(seed, 1.0))


def world_path(root: Path, seed: int) -> Path:
    return root / f"sim-v3-seed{seed}"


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


def load_world(root: Path, seed: int, purpose: str):
    """Load a world for one purpose; refuses when the seed is reserved for another."""
    require_role(seed, purpose)
    return simulator.load(world_path(root, seed))
