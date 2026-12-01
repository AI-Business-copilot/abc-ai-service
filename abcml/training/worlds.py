"""Roles of the simulated worlds. A seed can only be loaded for the purpose it is reserved for."""

import json
from contextlib import contextmanager
from datetime import date
from pathlib import Path

from abcml import simulator
from abcml.simulator import SimConfig, diagnostics

TRAIN, VALIDATION, CALIBRATION, TEST = "train", "validation", "calibration", "test"
ABLATION, STRESS = "ablation", "stress"
ROLE_SEEDS = {
    TRAIN: tuple(range(101, 109)),
    ABLATION: tuple(range(121, 129)),
    VALIDATION: (201, 202),
    CALIBRATION: (211, 212),
    STRESS: (221, 222, 223, 224),
    TEST: (301, 302, 303, 304, 311, 312),
}
TRAIN_EFFECT_SCALES = (0.8, 0.9, 1.0, 1.1, 1.2)
TRAIN_PROMO_INTENSITIES = (0.8, 1.0, 1.2)
TEST_EFFECT_SCALES = {311: 0.7, 312: 1.3}  # deliberately mis-specified worlds for the robustness study
# Development worlds with wrong assumptions: weaker and stronger drivers, fewer promotions, noisier coefficients.
STRESS_CONFIGS = {
    221: {"effect_scale": 0.7}, 222: {"effect_scale": 1.3}, 223: {"promo_intensity": 0.5}, 224: {"world_jitter": 0.5},
}

# Forecast days of each purpose; origins are limited so that the whole 28-day window stays inside.
PERIODS = {
    TRAIN: (None, date(2024, 12, 31)),
    ABLATION: (None, date(2024, 12, 31)),
    VALIDATION: (date(2025, 1, 1), date(2025, 12, 31)),
    CALIBRATION: (date(2025, 1, 1), date(2025, 12, 31)),
    STRESS: (date(2025, 1, 1), date(2025, 12, 31)),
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
    return SimConfig(seed=seed, **({"effect_scale": TEST_EFFECT_SCALES.get(seed, 1.0)} | STRESS_CONFIGS.get(seed, {})))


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
    if role == TEST and not _test_unlocked:
        raise WorldRoleError("the test worlds are locked; they are only opened by the one-shot test run")


_test_unlocked = False


@contextmanager
def test_access():
    """Open the locked test worlds; used only by the one-shot test run."""
    global _test_unlocked
    _test_unlocked = True
    try:
        yield
    finally:
        _test_unlocked = False


def load_world(root: Path, seed: int, purpose: str):
    """Load a world for one purpose; refuses when the seed is reserved for another."""
    require_role(seed, purpose)
    return simulator.load(world_path(root, seed))
