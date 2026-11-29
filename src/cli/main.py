"""Unified CLI dispatcher (`finrag`) for Earnings-Call RAG with Quantitative Sentiment Calibration."""

from __future__ import annotations

import argparse
import json
import sys
import yaml

from src.backtest.engine import run_ablation_and_slippage_stress_test, run_finrag_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="finrag",
        description=(
            "Earnings-Call RAG with Quantitative Sentiment Calibration (finrag) — "
            "T+1 Timestamp Alignment, Speaker-Segmented ChromaDB Retrieval, Local Ollama "
            "JSON Extraction, Platt/Isotonic PEAD Calibration, and CPCV/DSR Validation."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_p = subparsers.add_parser(
        "run",
        help="Execute the end-to-end T+1 Earnings-Call RAG, Platt Calibration, and CPCV/DSR pipeline.",
    )
    run_p.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML pipeline configuration.",
    )

    ablate_p = subparsers.add_parser(
        "ablate",
        help="Run 4-model NLP Ablation (Loughran-McDonald, Random Chunking, FinBERT, Proposed RAG) & Slippage Decay.",
    )
    ablate_p.add_argument(
        "--config",
        type=str,
        default="configs/ablation.yaml",
        help="Path to YAML ablation configuration.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    with open(args.config, "r") as fp:
        cfg = yaml.safe_load(fp)

    seed = int(cfg.get("seed", 42))
    ing_cfg = cfg.get("ingestion", {})
    bkt_cfg = cfg.get("backtest", {})

    if args.command == "run":
        res = run_finrag_pipeline(
            num_events=int(ing_cfg.get("num_events", 400)),
            horizon=int(bkt_cfg.get("forecast_horizon_days", 20)),
            cost_bps=float(bkt_cfg.get("transaction_cost_bps", 10.0)),
            num_trials=int(bkt_cfg.get("num_trials", 50)),
            seed=seed,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "ablate":
        res = run_ablation_and_slippage_stress_test(
            num_events=int(ing_cfg.get("num_events", 400)),
            horizon=int(bkt_cfg.get("forecast_horizon_days", 20)),
            cost_bps=float(bkt_cfg.get("transaction_cost_bps", 10.0)),
            num_trials=int(bkt_cfg.get("num_trials", 50)),
            seed=seed,
        )
        print(json.dumps(res, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
