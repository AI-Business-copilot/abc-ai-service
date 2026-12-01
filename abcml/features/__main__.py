"""Command line: python -m abcml.features --dataset data\\sim-v3-seed42 --out data\\features-v1-seed42"""

import argparse
import json
from datetime import date
from pathlib import Path

from abcml import simulator
from abcml.features import builder, schema


def main() -> None:
    parser = argparse.ArgumentParser(description=f"Build a feature table ({schema.SCHEMA_VERSION}) from sim-v3 datasets")
    parser.add_argument("--dataset", type=Path, nargs="+", required=True, help="dataset directories; world ids follow the order")
    parser.add_argument("--out", type=Path, required=True, help="directory to create; must not exist")
    parser.add_argument("--stride", type=int, default=14, help="days between origins of one series (random jitter added)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--from-date", type=date.fromisoformat, default=None, help="first origin date")
    parser.add_argument("--to-date", type=date.fromisoformat, default=None, help="last origin date")
    args = parser.parse_args()
    frames = [
        builder.build(simulator.load(path), world, stride=args.stride, seed=args.seed,
                      first_origin_date=args.from_date, last_origin_date=args.to_date)
        for world, path in enumerate(args.dataset)
    ]
    frame = frames[0] if len(frames) == 1 else builder.concatenate(frames)
    builder.save(frame, args.out)
    print(json.dumps({"rows": len(frame), "features": len(frame.names), "valid_share": float(frame.valid.mean()),
                      "schema": schema.SCHEMA_VERSION}, indent=2))


if __name__ == "__main__":
    main()
