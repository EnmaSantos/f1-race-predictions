"""Command-line entrypoint for the 2026 F1 Season Review pipeline."""

from __future__ import annotations

import argparse
import json
from typing import Sequence

from .analytics import run_analytics
from .ingest import run_ingestion
from .modeling import run_modeling_backtest
from .refresh import refresh_season_dataset
from .report import generate_html_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="f1-2026-season-review",
        description="Reproducible 2026 Formula 1 Season Review (refresh, ingest, analyze, model, report).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_refresh = sub.add_parser("refresh", help="Rebuild CSV and grid notes from FastF1 + Formula1.com.")
    p_refresh.add_argument("--write", action="store_true", help="Overwrite raw CSV and grid_notes_2026.json.")

    sub.add_parser("ingest", help="Load raw CSV and grid notes into DuckDB and verify SQL checks.")
    sub.add_parser("analyze", help="Run DuckDB SQL rankings, Theil-Sen trends, LOO checks, and highlights.")
    sub.add_parser("model", help="Run chronological logistic regression backtest across Rounds 9-23.")
    sub.add_parser("report", help="Run full pipeline and render the interactive HTML report.")
    sub.add_parser("all", help="Run ingest, analyze, model, and generate the HTML report.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "refresh":
        res = refresh_season_dataset(write=bool(args.write))
        print(json.dumps({k: v for k, v in res.items() if k != "diffs_vs_existing"}, indent=2))
        print(f"Diffs vs existing CSV: {len(res['diffs_vs_existing'])}")
        return 0

    if args.command == "ingest":
        validation = run_ingestion()
        print(json.dumps(validation, indent=2))
        return 0

    if args.command == "analyze":
        analytics = run_analytics()
        print(f"Analytics complete. Exported {len(analytics) - 1} processed CSV tables.")
        return 0

    if args.command == "model":
        modeling = run_modeling_backtest()
        print(json.dumps(modeling["summary"], indent=2, default=str))
        return 0

    if args.command in ("report", "all"):
        validation = run_ingestion()
        analytics = run_analytics()
        modeling = run_modeling_backtest()
        out_path = generate_html_report(analytics, modeling)
        print(f"Validation passed: {validation['all_checks_passed']}")
        print(
            f"Modeling Brier: baseline={modeling['summary']['mean_brier_grid_only']:.4f}, "
            f"form={modeling['summary']['mean_brier_grid_plus_form']:.4f}, "
            f"diff={modeling['summary']['overall_diff_form_minus_grid']:+.4f}"
        )
        print(f"Report written to: {out_path}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
