"""Command line: python -m abcml.training <stage> --root data\\worlds --run artifacts\\training\\main"""

import argparse
import json
from pathlib import Path

from abcml.training import pipeline, worlds


def main() -> None:
    parser = argparse.ArgumentParser(description="Training pipeline of the daily forecasting model")
    parser.add_argument("stage", choices=["worlds", "compare", "tune", "train", "calibrate", "explain", "package"])
    parser.add_argument("--root", type=Path, default=Path("data/worlds"))
    parser.add_argument("--run", type=Path, default=Path("artifacts/training/main"))
    parser.add_argument("--variants", default=None, help="comma separated variant names (compare, tune)")
    parser.add_argument("--trials", type=int, default=40)
    parser.add_argument("--out", type=Path, default=None, help="artifact directory for the package stage")
    args = parser.parse_args()
    variants = tuple(args.variants.split(",")) if args.variants else None
    if args.stage == "worlds":
        for seeds in worlds.ROLE_SEEDS.values():
            for seed in seeds:
                worlds.ensure_world(args.root, seed)
        print("worlds ready under", args.root)
    elif args.stage == "compare":
        result = pipeline.compare(args.root, args.run, variants) if variants else pipeline.compare(args.root, args.run)
        print(json.dumps({"ranking": result["ranking"]}, indent=2))
    elif args.stage == "tune":
        results = pipeline.tune_variants(args.root, args.run, variants, args.trials)
        print(json.dumps({name: result["best_value"] for name, result in results.items()}, indent=2))
    elif args.stage == "train":
        result = pipeline.train_final(args.root, args.run)
        print(json.dumps({"chosen": result["chosen"]}, indent=2))
    elif args.stage == "calibrate":
        print(json.dumps(pipeline.calibrate(args.root, args.run)["validation"]["p10_p90"]["7"]["all"], indent=2))
    elif args.stage == "explain":
        print(json.dumps({name: {"correlation": curve["correlation"], "max_relative_error": curve["max_relative_error"]}
                          for name, curve in pipeline.explain_model(args.root, args.run)["curves"].items()}, indent=2))
    elif args.stage == "package":
        if args.out is None:
            raise SystemExit("--out is required for package")
        print(json.dumps(pipeline.package(args.root, args.run, args.out), indent=2))
    else:
        raise SystemExit(f"stage {args.stage} is not implemented yet")


if __name__ == "__main__":
    main()
