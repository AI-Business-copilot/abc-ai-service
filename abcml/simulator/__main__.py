"""Command line: python -m abcml.simulator --out data\\sim-v4-seed42 --seed 42 [--price-change-rate 1.0]"""

import argparse
import json
from datetime import date
from pathlib import Path

from abcml.simulator import config as cfg
from abcml.simulator import dataset, diagnostics
from abcml.simulator.generate import generate


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a simulated Vietnamese retail dataset (sim-v4; sim-v3 without list price changes)")
    parser.add_argument("--out", type=Path, required=True, help="directory to create; must not exist")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--products", type=int, default=150)
    parser.add_argument("--variants-per-product", type=int, default=3)
    parser.add_argument("--start", type=date.fromisoformat, default=date(2023, 1, 1))
    parser.add_argument("--days", type=int, default=1461)
    parser.add_argument("--world-jitter", type=float, default=0.25)
    parser.add_argument("--effect-scale", type=float, default=1.0)
    parser.add_argument("--promo-intensity", type=float, default=1.0)
    parser.add_argument("--tet-closure-days", type=int, default=None)
    parser.add_argument("--price-change-rate", type=float, default=0.0, help="list price changes per product per year")
    args = parser.parse_args()
    config = cfg.SimConfig(
        seed=args.seed, products=args.products, variants_per_product=args.variants_per_product,
        start=args.start, days=args.days, world_jitter=args.world_jitter, effect_scale=args.effect_scale,
        promo_intensity=args.promo_intensity, tet_closure_days=args.tet_closure_days,
        price_change_rate=args.price_change_rate)
    data = generate(config)
    report = {"summary": diagnostics.summarize(data), "headroom": diagnostics.headroom(data)}
    dataset.save(data, args.out, report["summary"])
    (args.out / "diagnostics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
