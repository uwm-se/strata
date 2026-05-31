"""Shared CLI helpers for Strata demos."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def add_quiet_argument(parser) -> None:
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Do not print JSON or summaries to stdout (use with --csv or --csv-dir).",
    )


def add_benchmark_arguments(
    parser,
    *,
    case_choices: list[str],
    default_repeat: int = 1,
    repeat_dest: str = "repeat",
) -> None:
    parser.add_argument(
        "--case",
        choices=case_choices,
        action="append",
        help="Benchmark case(s) to run. Defaults to all cases.",
    )
    parser.add_argument(
        f"--{repeat_dest}",
        type=int,
        default=default_repeat,
        help="How many times to run each selected case.",
    )
    if repeat_dest == "repeat":
        parser.add_argument(
            "--repeats",
            type=int,
            dest="repeat",
            help="Alias for --repeat (tower-defense compatibility).",
        )
    parser.add_argument(
        "--profile-runtime",
        action="store_true",
        help="Enable runtime stage profiling (adds kernel_* columns to CSV).",
    )
    parser.add_argument("--csv", type=str, help="Write per-step trace CSV to this file (single run).")
    parser.add_argument(
        "--csv-dir",
        type=str,
        help="Directory for per-step CSV traces (one file per case/run).",
    )
    parser.add_argument("--json", action="store_true", help="Print compact JSON.")
    add_quiet_argument(parser)


def resolve_csv_path(
    *,
    case_name: str,
    run_idx: int,
    csv_path: str | None = None,
    csv_dir: str | Path | None = None,
) -> str | None:
    if csv_path is not None:
        return str(csv_path)
    if csv_dir is None:
        return None
    target_dir = Path(csv_dir)
    target_dir = target_dir / f"run_{run_idx + 1}"
    target_dir.mkdir(parents=True, exist_ok=True)
    return str(target_dir / f"{case_name}.csv")


def emit_report(result, *, args) -> None:
    if getattr(args, "quiet", False):
        return
    if getattr(args, "json", False):
        print(json.dumps(result, sort_keys=True))
    else:
        print(json.dumps(result, indent=2, sort_keys=True))