#!/usr/bin/env python3
"""Compare DSL and handwritten correctness from per-step CSV outputs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Any


DEMO_COLUMNS = {
    "particle_fountain": (
        "active_count",
        "spawned_total",
        "mean_height",
        "max_height",
        "mean_speed",
        "max_speed",
    ),
    "tower_defense": (
        "active_enemies",
        "entity_spawned",
        "entity_killed",
        "bullet_spawned",
        "escaped",
        "result",
    ),
    "traffic_ring": (
        "occupied_cells",
        "density",
        "mean_speed",
        "flow",
    ),
    "reaction_diffusion": (
        "mean_a",
        "mean_b",
        "max_b",
        "std_b",
    ),
    "ant_colony": (
        "collected_food",
        "colony_food_stored",
        "carrying_ants",
        "carrying_food_mass",
        "food_remaining",
        "food_pheromone_mean",
        "food_pheromone_max",
        "home_pheromone_mean",
        "home_pheromone_max",
    ),
}

DEMO_FOLDER_ALIASES = {
    "particle_fountain": ("PF", "particle_fountain"),
    "tower_defense": ("TD", "tower_defense"),
    "traffic_ring": ("TR", "traffic_ring"),
    "reaction_diffusion": ("RD", "reaction_diffusion"),
    "ant_colony": ("AC", "ant_colony"),
}


def _csv_files(root: Path, demo: str, case: str) -> list[Path]:
    demo_dir = root / demo
    return _csv_files_in_dir(demo_dir, case)


def _csv_files_in_dir(demo_dir: Path, case: str) -> list[Path]:
    if not demo_dir.exists():
        return []
    files = list(demo_dir.glob(f"**/{case}.csv"))
    files.extend(demo_dir.glob(f"**/{case}_run_*.csv"))
    return sorted(set(files), key=_natural_key)


def _child_case_insensitive(parent: Path, *names: str) -> Path | None:
    if not parent.exists():
        return None
    wanted = {name.lower() for name in names}
    for child in parent.iterdir():
        if child.is_dir() and child.name.lower() in wanted:
            return child
    return None


def _csv_files_prefer_last(root: Path, case: str) -> list[Path]:
    last_dir = _child_case_insensitive(root, "last")
    if last_dir is not None:
        last_files = _csv_files_in_dir(last_dir, case)
        if last_files:
            return last_files
    return _csv_files_in_dir(root, case)


def _natural_key(path: Path) -> list[Any]:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", str(path))]


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _is_present(value: str | None) -> bool:
    return value is not None and str(value).strip() != ""


def _last_comparable_row(rows: list[dict[str, str]], columns: tuple[str, ...]) -> dict[str, str] | None:
    for row in reversed(rows):
        if any(_is_present(row.get(column)) for column in columns):
            return row
    return None


def _as_number(value: str) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _compare_value(left: str, right: str, *, rel_tol: float, abs_tol: float) -> dict[str, Any]:
    left_num = _as_number(left)
    right_num = _as_number(right)
    if left_num is None or right_num is None:
        return {
            "dsl": left,
            "handwritten": right,
            "abs_diff": None,
            "rel_diff": None,
            "pass": str(left) == str(right),
        }

    abs_diff = abs(left_num - right_num)
    scale = max(abs(left_num), abs(right_num), abs_tol)
    rel_diff = abs_diff / scale if scale > 0.0 else 0.0
    return {
        "dsl": left_num,
        "handwritten": right_num,
        "abs_diff": abs_diff,
        "rel_diff": rel_diff,
        "pass": abs_diff <= abs_tol or rel_diff <= rel_tol,
    }


def compare_pair(
    demo: str,
    dsl_csv: Path,
    handwritten_csv: Path,
    *,
    rel_tol: float,
    abs_tol: float,
) -> dict[str, Any]:
    columns = tuple(column for column in DEMO_COLUMNS[demo])
    dsl_rows = _read_rows(dsl_csv)
    handwritten_rows = _read_rows(handwritten_csv)
    dsl_row = _last_comparable_row(dsl_rows, columns)
    handwritten_row = _last_comparable_row(handwritten_rows, columns)
    if dsl_row is None or handwritten_row is None:
        return {
            "dsl_csv": str(dsl_csv),
            "handwritten_csv": str(handwritten_csv),
            "status": "missing_comparable_behavior_rows",
            "pass": False,
            "columns": {},
        }

    compared = {}
    for column in columns:
        if not _is_present(dsl_row.get(column)) and not _is_present(handwritten_row.get(column)):
            continue
        compared[column] = _compare_value(
            dsl_row.get(column, ""),
            handwritten_row.get(column, ""),
            rel_tol=rel_tol,
            abs_tol=abs_tol,
        )

    return {
        "dsl_csv": str(dsl_csv),
        "handwritten_csv": str(handwritten_csv),
        "status": "compared" if compared else "no_common_behavior_columns",
        "pass": bool(compared) and all(item["pass"] for item in compared.values()),
        "columns": compared,
    }


def compare_demo(
    demo: str,
    dsl_root: Path,
    handwritten_root: Path,
    *,
    case: str,
    rel_tol: float,
    abs_tol: float,
) -> dict[str, Any]:
    dsl_files = _csv_files(dsl_root, demo, case)
    handwritten_files = _csv_files(handwritten_root, demo, case)
    pair_count = min(len(dsl_files), len(handwritten_files))
    pairs = [
        compare_pair(
            demo,
            dsl_files[idx],
            handwritten_files[idx],
            rel_tol=rel_tol,
            abs_tol=abs_tol,
        )
        for idx in range(pair_count)
    ]
    return {
        "dsl_csv_count": len(dsl_files),
        "handwritten_csv_count": len(handwritten_files),
        "paired_count": pair_count,
        "pass": bool(pairs) and all(pair["pass"] for pair in pairs),
        "pairs": pairs,
    }


def compare_demo_from_suite(
    demo: str,
    suite_root: Path,
    *,
    case: str,
    rel_tol: float,
    abs_tol: float,
) -> dict[str, Any]:
    dsl_files = _csv_files_in_dir(suite_root / demo / "dsl" / "csv", case)
    handwritten_files = _csv_files_in_dir(suite_root / demo / "handwritten" / "csv", case)
    pair_count = min(len(dsl_files), len(handwritten_files))
    pairs = [
        compare_pair(
            demo,
            dsl_files[idx],
            handwritten_files[idx],
            rel_tol=rel_tol,
            abs_tol=abs_tol,
        )
        for idx in range(pair_count)
    ]
    return {
        "dsl_csv_count": len(dsl_files),
        "handwritten_csv_count": len(handwritten_files),
        "paired_count": pair_count,
        "pass": bool(pairs) and all(pair["pass"] for pair in pairs),
        "pairs": pairs,
    }


def compare_demo_from_correctness_layout(
    demo: str,
    suite_root: Path,
    *,
    case: str,
    rel_tol: float,
    abs_tol: float,
) -> dict[str, Any]:
    demo_dir = None
    for folder_name in DEMO_FOLDER_ALIASES[demo]:
        candidate = suite_root / folder_name
        if candidate.exists():
            demo_dir = candidate
            break
    if demo_dir is None:
        return {
            "dsl_csv_count": 0,
            "handwritten_csv_count": 0,
            "paired_count": 0,
            "pass": False,
            "pairs": [],
            "status": "missing_demo_folder",
        }

    dsl_dir = _child_case_insensitive(demo_dir, "dsl", "strata")
    handwritten_dir = _child_case_insensitive(demo_dir, "handwritten")
    dsl_files = _csv_files_prefer_last(dsl_dir, case) if dsl_dir is not None else []
    handwritten_files = _csv_files_prefer_last(handwritten_dir, case) if handwritten_dir is not None else []
    pair_count = min(len(dsl_files), len(handwritten_files))
    pairs = [
        compare_pair(
            demo,
            dsl_files[idx],
            handwritten_files[idx],
            rel_tol=rel_tol,
            abs_tol=abs_tol,
        )
        for idx in range(pair_count)
    ]
    return {
        "dsl_csv_count": len(dsl_files),
        "handwritten_csv_count": len(handwritten_files),
        "paired_count": pair_count,
        "pass": bool(pairs) and all(pair["pass"] for pair in pairs),
        "pairs": pairs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--correctness-dir",
        default="",
        help="Root with abbreviated demo folders like PF/TD/TR/RD/AC containing dsl and Handwritten.",
    )
    parser.add_argument(
        "--suite-dir",
        default="",
        help="Root with demo/dsl/csv and demo/handwritten/csv folders.",
    )
    parser.add_argument("--dsl-dir", default="results/eval/profile/strata")
    parser.add_argument("--handwritten-dir", default="results/eval/profile/handwritten")
    parser.add_argument("--case", default="baseline_headless")
    parser.add_argument("--rel-tol", type=float, default=0.01)
    parser.add_argument("--abs-tol", type=float, default=0.01)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    correctness_root = Path(args.correctness_dir) if args.correctness_dir else None
    suite_root = Path(args.suite_dir) if args.suite_dir else None
    dsl_root = Path(args.dsl_dir)
    handwritten_root = Path(args.handwritten_dir)
    report = {
        "case": args.case,
        "rel_tol": args.rel_tol,
        "abs_tol": args.abs_tol,
        "demos": {
            demo: (
                compare_demo_from_correctness_layout(
                    demo,
                    correctness_root,
                    case=args.case,
                    rel_tol=args.rel_tol,
                    abs_tol=args.abs_tol,
                )
                if correctness_root is not None
                else compare_demo_from_suite(
                    demo,
                    suite_root,
                    case=args.case,
                    rel_tol=args.rel_tol,
                    abs_tol=args.abs_tol,
                )
                if suite_root is not None
                else compare_demo(
                    demo,
                    dsl_root,
                    handwritten_root,
                    case=args.case,
                    rel_tol=args.rel_tol,
                    abs_tol=args.abs_tol,
                )
            )
            for demo in DEMO_COLUMNS
        },
    }
    report["pass"] = all(demo_report["pass"] for demo_report in report["demos"].values())

    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
