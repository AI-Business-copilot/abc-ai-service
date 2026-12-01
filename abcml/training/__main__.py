"""Command line: python -m abcml.training <stage> --root data\\worlds --run artifacts\\training\\main"""

import argparse
import json
from pathlib import Path

from abcml.training import pipeline, worlds

STAGES = ["worlds", "compare", "tune", "train", "calibrate", "explain", "package", "censoring", "ablation", "curve",
          "mixture", "robustness", "dry-run", "test", "censoring-gate", "package-censored", "report", "ablation-extra", "deploy-cap", "deploy-category", "deploy-train", "serving-calibrate", "integration-dry-run", "integration"]


def _candidates(items: list) -> tuple:
    """Parse NAME=DIRECTORY arguments into predictors and directories."""
    from abcml.model import artifact

    predictors, directories = {}, {}
    for item in items:
        name, _, folder = item.partition("=")
        directories[name] = Path(folder)
        predictors[name] = artifact.load(Path(folder))
    return predictors, directories


def main() -> None:
    parser = argparse.ArgumentParser(description="Training and evaluation pipeline of the daily forecasting model")
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--root", type=Path, default=Path("data/worlds"))
    parser.add_argument("--run", type=Path, default=Path("artifacts/training/main"))
    parser.add_argument("--variants", default=None, help="comma separated variant names (compare, tune)")
    parser.add_argument("--trials", type=int, default=40)
    parser.add_argument("--out", type=Path, default=None, help="artifact directory for the package stage")
    parser.add_argument("--candidate", action="append", default=[], metavar="NAME=DIR",
                        help="model artifact to evaluate (robustness, dry-run, test)")
    parser.add_argument("--v1-model", type=Path, default=Path("artifacts/run-next-day-42"))
    parser.add_argument("--eval-out", type=Path, default=Path("artifacts/evaluation"))
    parser.add_argument("--force-reason", default=None, help="documented reason to repeat the test run")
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
    elif args.stage == "censoring":
        from abcml.training import censored_training

        result = censored_training.run(args.root, args.run)
        print(json.dumps({"best_round": result["best_round"], "gate": result["gate"]}, indent=2))
    elif args.stage == "report":
        from abcml.training import report

        target = args.out or Path("docs/evaluation-report.md")
        target.write_text(report.build(args.run, args.eval_out), encoding="utf-8")
        print("wrote", target)
    elif args.stage == "censoring-gate":
        from abcml.training import censored_training

        print(json.dumps(censored_training.finalize_gate(args.root, args.run), indent=2))
    elif args.stage == "package-censored":
        from abcml.training import censored_training

        if args.out is None:
            raise SystemExit("--out is required for package-censored")
        print(json.dumps(censored_training.package_best(args.root, args.run, args.out), indent=2))
    elif args.stage == "package":
        if args.out is None:
            raise SystemExit("--out is required for package")
        print(json.dumps(pipeline.package(args.root, args.run, args.out), indent=2))
    elif args.stage in ("ablation", "curve", "mixture"):
        from abcml.training import experiments

        {"ablation": experiments.ablation, "curve": experiments.learning_curve, "mixture": experiments.mixture}[args.stage](
            args.root, args.run)
    elif args.stage == "ablation-extra":
        from abcml.training import experiments

        experiments.ablation(args.root, args.run, extra=True)
    elif args.stage == "deploy-cap":
        from abcml.training import deployment

        deployment.history_cap_experiment(args.root, args.run)
    elif args.stage == "deploy-train":
        from abcml.training import deployment

        if args.out is None:
            raise SystemExit("--out is required for deploy-train")
        print(json.dumps(deployment.train_deploy(args.root, args.run, args.out), indent=2))
    elif args.stage == "deploy-category":
        from abcml.training import deployment

        predictors, _ = _candidates(args.candidate)
        deployment.unknown_category_experiment(args.root, args.run, next(iter(predictors.values())))
    elif args.stage == "serving-calibrate":
        from abcml.training import serving_calibration

        if args.out is None:
            raise SystemExit("--out (model directory) is required for serving-calibrate")
        print(json.dumps(serving_calibration.run(args.root, args.run, args.out), indent=2))
    elif args.stage in ("integration-dry-run", "integration"):
        from abcml.training import integration_evaluation

        if args.out is None:
            raise SystemExit("--out (model directory) is required")
        runner = integration_evaluation.dry_run if args.stage == "integration-dry-run" else integration_evaluation.run
        print(json.dumps(runner(args.root, args.out, args.eval_out), indent=2, default=str))
    elif args.stage == "robustness":
        from abcml.training import experiments

        predictors, _ = _candidates(args.candidate)
        experiments.robustness(args.root, args.run, predictors)
    elif args.stage in ("dry-run", "test"):
        from abcml.training import experiments, final_evaluation

        predictors, directories = _candidates(args.candidate)
        rule = experiments.fit_rule(args.root, args.run)
        if args.stage == "test":
            final_evaluation.run_test(args.root, args.run, args.eval_out, predictors, directories, rule, args.v1_model,
                                      args.force_reason)
        else:
            validation = worlds.ROLE_SEEDS[worlds.VALIDATION]
            payload = {"group": final_evaluation.evaluate_group(args.root, worlds.VALIDATION, validation, predictors, rule,
                                                                args.v1_model, v1_sample=1500),
                       "replenishment": final_evaluation.replenishment(args.root, worlds.VALIDATION, validation[:1], predictors, rule)}
            experiments._write(args.eval_out / "dry-run-validation.json", payload)
    else:
        raise SystemExit(f"stage {args.stage} is not implemented")


if __name__ == "__main__":
    main()
