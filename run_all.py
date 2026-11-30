#!/usr/bin/env python3
"""Command-line entrypoint to reproduce all CR-IT2-Former experiments, tables, and figures.

Examples:
    # Fast smoke test on AirlineTwitter (~5-10 min on GPU)
    python run_all.py --smoke-test

    # Full paper reproduction (Experiments B-F + LaTeX tables + figures)
    python run_all.py

    # Run specific stages only (reusing cached runs in results/runs/)
    python run_all.py --stages robustness report

    # Include computational efficiency benchmark (Table 15)
    python run_all.py --stages efficiency
"""

import argparse
import json
import os
from typing import List

import transformers

from src.config import ExperimentConfig
from src.data import check_t4sa_availability, export_dataset_statistics
from src.engine import run_smoke_test
from src.experiments import (
    run_ablation_study,
    run_backbone_study,
    run_efficiency_benchmark,
    run_main_benchmark,
    run_pilot_comparison,
    run_robustness_suite,
    run_sensitivity_study,
)
from src.reporting import generate_all_figures, generate_all_tables
from src.reporting.latex_tables import cr_seed0, van_seed0
from src.utils import Timer, collect_env_info, configure_cuda, seed_everything

ALL_STAGES = ["efficiency", "main", "ablation", "backbones", "sensitivity", "robustness", "report"]
DEFAULT_STAGES = ["main", "ablation", "backbones", "sensitivity", "robustness", "report"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CR-IT2-Former: Reproducible Experiment Pipeline (Applied Soft Computing)"
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a quick sanity check of CR-IT2-Former on AirlineTwitter (seed 42) and exit.",
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=ALL_STAGES,
        default=None,
        help="Subset of experiment stages to execute (default: main ablation backbones sensitivity robustness report).",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["Amazon", "AirlineTwitter", "Sentiment140", "T4SA"],
        default=None,
        help="Override benchmark datasets to evaluate.",
    )
    parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs (default: 2).")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size (default: 32).")
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 43, 44],
        help="Random seeds for main models and ablations (default: 42 43 44).",
    )
    parser.add_argument(
        "--cr-tag",
        type=str,
        default="v3",
        help="Run/checkpoint prefix for CR-IT2-Former (default: v3, matching the paper).",
    )
    parser.add_argument(
        "--pua-decoupled",
        action="store_true",
        help="Detach center logit in PUA loss (v4 decoupled variant).",
    )
    parser.add_argument(
        "--run-pilot",
        action="store_true",
        help="Enable validation 2-fold CV pilot comparing --cr-tag against v3 before main runs.",
    )
    parser.add_argument(
        "--predictive-rule",
        choices=["center", "probit", "interval_lower", "radius_temperature"],
        default=None,
        help="Fix predictive probability rule (default: auto-select by 2-fold CV on validation).",
    )
    parser.add_argument(
        "--base-dir",
        type=str,
        default=os.path.abspath(os.getcwd()),
        help="Workspace directory containing data/, cache_tokenized/, and results/.",
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Allow running on CPU if no CUDA GPU is available (not recommended for full runs).",
    )
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> ExperimentConfig:
    stages: List[str] = args.stages if args.stages is not None else DEFAULT_STAGES
    cfg = ExperimentConfig(
        cr_tag=args.cr_tag,
        pua_decoupled=args.pua_decoupled,
        run_pilot=args.run_pilot,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seeds=args.seeds,
        ablation_seeds=args.seeds,
        predictive_rule=args.predictive_rule,
        base_dir=os.path.abspath(args.base_dir),
        smoke_test_only=args.smoke_test,
        run_efficiency="efficiency" in stages,
        run_main="main" in stages,
        run_ablation="ablation" in stages,
        run_backbones="backbones" in stages,
        run_sensitivity="sensitivity" in stages,
        run_robustness="robustness" in stages,
        run_report="report" in stages,
    )
    if args.datasets is not None:
        cfg.datasets = list(args.datasets)
    return cfg


def main() -> None:
    transformers.logging.set_verbosity_error()
    args = parse_args()
    cfg = build_config(args)
    cfg.ensure_dirs()

    seed_everything(42)
    cfg.device = configure_cuda(require_gpu=not args.allow_cpu)
    env_info = collect_env_info(cfg.device)
    cfg.save_snapshot(env_info)
    print(json.dumps(env_info, indent=2))

    timer = Timer()

    # Check data availability and prepare tokenized caches + dataset_statistics.csv
    check_t4sa_availability(cfg)
    export_dataset_statistics(cfg)

    if cfg.smoke_test_only:
        run_smoke_test(cfg, timer)
        return

    if cfg.run_efficiency:
        run_efficiency_benchmark(cfg, timer)

    if cfg.run_main:
        run_pilot_comparison(cfg, timer)
        run_main_benchmark(cfg, timer)

    if cfg.run_ablation:
        run_ablation_study(cfg, timer)

    if cfg.run_backbones:
        run_backbone_study(cfg, timer)

    if cfg.run_sensitivity:
        run_sensitivity_study(cfg, timer)

    if cfg.run_robustness:
        run_robustness_suite(cfg, timer)

    if cfg.run_report:
        print(f"[{timer.elapsed()}] GENERATING LATEX TABLES AND FIGURES")
        valid_datasets = [
            d for d in cfg.datasets if cr_seed0(cfg, d) is not None and van_seed0(cfg, d) is not None
        ]
        _, _, rc_curves = generate_all_tables(cfg, env_info, valid_datasets)
        generate_all_figures(cfg, valid_datasets, rc_curves)
        print(f"\n[{timer.elapsed()}] Saved tables to {cfg.tab_dir} and figures to {cfg.fig_dir}.")


if __name__ == "__main__":
    main()
