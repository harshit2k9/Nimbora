"""Command-line entry point for the Nimbora research pipeline."""
from __future__ import annotations

import argparse

from nimbora.utils.logging_utils import get_logger

log = get_logger("nimbora.cli")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="nimbora", description="Nimbora research pipeline")
    p.add_argument("stage", choices=["acquire", "validate", "panel", "features", "train", "anomaly", "explain", "all"])
    p.add_argument("--stages", default="", help="comma-separated training stages for 'train'")
    p.add_argument("--force", action="store_true", help="retrain models even if artefacts exist")
    args = p.parse_args(argv)

    if args.stage in ("acquire", "all"):
        from nimbora.data.acquire import acquire_all
        acquire_all()
    if args.stage in ("validate", "all"):
        from nimbora.data.validate import run_validation
        run_validation()
    if args.stage in ("panel", "all"):
        from nimbora.data.clean import build_panel
        build_panel()
    if args.stage in ("features", "all"):
        from nimbora.features.build_features import build_feature_matrix
        build_feature_matrix()
    if args.stage in ("train", "all"):
        from nimbora.models.train import run_all_training
        stages = [s.strip() for s in args.stages.split(",") if s.strip()] or None
        run_all_training(stages=stages, force=args.force)
    if args.stage in ("anomaly", "all"):
        from nimbora.models.anomaly import run_anomaly
        run_anomaly(force=args.force)
    if args.stage in ("explain", "all"):
        from nimbora.explainability.explain import run_explain
        run_explain(force=args.force)


if __name__ == "__main__":
    main()
