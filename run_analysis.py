#!/usr/bin/env python3
"""
run_analysis.py
===============
Entry point for Skill 1.2A — State Transition & Time-to-Transition Analysis.

Usage
-----
    python run_analysis.py                          # run with sample data
    python run_analysis.py --generate-sample        # regenerate sample data
    python run_analysis.py --data path/to/data.csv  # use real data
    python run_analysis.py --config my_config.yaml  # custom config
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import yaml


def _setup_logging(cfg: dict) -> None:
    lc = cfg.get("logging", {})
    logging.basicConfig(
        level=getattr(logging, lc.get("level", "INFO")),
        format=lc.get("format", "%(asctime)s [%(levelname)s] %(name)s — %(message)s"),
        datefmt=lc.get("datefmt", "%Y-%m-%d %H:%M:%S"),
        handlers=[logging.StreamHandler(sys.stdout)],
    )


logger = logging.getLogger(__name__)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Skill 1.2A — State Transition Analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--config", "-c", default="config.yaml")
    p.add_argument("--data",   "-d", default=None)
    p.add_argument("--generate-sample", action="store_true")
    p.add_argument("--n-users", type=int, default=5_000)
    p.add_argument("--no-report", action="store_true")
    return p


def run(args: argparse.Namespace) -> None:
    # ── Load config ────────────────────────────────────────────────────────
    cfg_path = Path(args.config)
    if not cfg_path.exists():
        print(f"Config not found: {cfg_path}"); sys.exit(1)
    with open(cfg_path) as f:
        config = yaml.safe_load(f)
    _setup_logging(config)

    logger.info("=" * 60)
    logger.info("  Skill 1.2A — State Transition Analysis")
    logger.info("=" * 60)
    t0 = time.perf_counter()

    from src.data_loader import DataLoader, generate_sample_data
    from src.state_engine import StateEngine
    from src.transition_analysis import TransitionAnalyzer
    from src.report_generator import ReportGenerator

    # ── Step 1: Data ──────────────────────────────────────────────────────
    data_path = Path(args.data or config["data"]["raw_path"])
    if args.generate_sample or not data_path.exists():
        logger.info("--- Step 1: Generating sample data (%d users) ---", args.n_users)
        generate_sample_data(args.n_users, output_path=data_path)
    else:
        logger.info("--- Step 1: Using data from %s ---", data_path)

    # ── Step 2: Load ──────────────────────────────────────────────────────
    logger.info("--- Step 2: Loading data ---")
    loader = DataLoader(config)
    sessions_df = loader.load(data_path)

    # ── Step 3: Assign states ─────────────────────────────────────────────
    logger.info("--- Step 3: Assigning states ---")
    engine  = StateEngine(config)
    records = engine.fit(sessions_df)

    user_df = StateEngine.records_to_df(records)
    user_df.to_csv("output/user_states.csv", index=False)
    logger.info("User states saved → output/user_states.csv")

    # ── Step 4: Transition analysis ───────────────────────────────────────
    logger.info("--- Step 4: Transition analysis ---")
    analyzer = TransitionAnalyzer(config)
    results  = analyzer.compute_all(records)

    # Print summary
    _print_summary(results)

    # ── Step 5: Report ────────────────────────────────────────────────────
    if not args.no_report:
        logger.info("--- Step 5: Generating HTML report ---")
        reporter  = ReportGenerator(config, config["output"]["reports_dir"])
        rpt_path  = reporter.generate(records, results, sessions_df)
        logger.info("Report → %s", rpt_path)

    elapsed = time.perf_counter() - t0
    logger.info("=" * 60)
    logger.info("  Done in %.1f seconds", elapsed)
    logger.info("=" * 60)


def _print_summary(results: dict) -> None:
    print("\n" + "=" * 55)
    print("  FUNNEL")
    print("=" * 55)
    for _, row in results["funnel"].iterrows():
        print(f"  {row['state']:<8} {row['n_users']:>6,}  ({row['pct_of_total']:.1f}%)")

    print("\n  TIME-TO-TRANSITION (sequential only)")
    print("-" * 55)
    ttt = results["time_to_transition"]
    seq_pairs = [("S0","S1"),("S1","S2"),("S2","S3"),("S3","S4")]
    for fr, to in seq_pairs:
        row = ttt[(ttt["from_state"]==fr) & (ttt["to_state"]==to)]
        if not row.empty:
            r = row.iloc[0]
            print(f"  {fr}→{to}  median={r['median_days']}d  "
                  f"p90={r['p90_days']}d  n={r['n_users']:,}")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    args = _parser().parse_args()
    try:
        run(args)
    except KeyboardInterrupt:
        sys.exit(0)
    except Exception as e:
        logging.exception("Fatal: %s", e)
        sys.exit(1)
