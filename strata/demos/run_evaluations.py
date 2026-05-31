#!/usr/bin/env python3
"""Run evaluation suites: per-step CSV (written once at end), seed 13, no JSON stdout.

Usage (from repo root):
  python strata/demos/run_evaluations.py --section all
  python strata/demos/run_evaluations.py --section performance

Per-step rows are accumulated in memory during the run; write_trace_csv() flushes once at the end.
Use --profile-runtime on individual demos only when you need stage columns in the CSV.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from strata.demos._shared.eval_defaults import (  # noqa: E402
    BASELINE_CASE,
    CORRECTNESS_REPEATS,
    EVAL_RESULTS_DIR,
    EVAL_SEED,
    EVAL_SEED_SIZE,
    PERFORMANCE_REPEATS,
)


BENCHMARK_SCRIPTS = {
    # "particle_fountain": "strata/demos/particle_fountain/benchmark.py",
    "tower_defense": "strata/demos/tower_defense/benchmark.py",
    # "traffic_ring": "strata/demos/traffic_ring/benchmark.py",
    # "reaction_diffusion": "strata/demos/reaction_diffusion/benchmark.py",
    # "ant_colony": "strata/demos/ant_colony/benchmark.py",
}

READBACK_CASES = {
    demo: (
        # "baseline_headless",
        # "snapshot_every_60",
        # "snapshot_every_1",
        "non_gpu_resident",
    )
    for demo in BENCHMARK_SCRIPTS
}

STRUCTURAL_CASES = {
    "particle_fountain": ("baseline_headless", "high_emitters", "high_churn"),
    "tower_defense": ("baseline_headless", "tight_capacity", "spawn_flood"),
    "traffic_ring": ("baseline_headless", "near_jam"),
    "reaction_diffusion": ("baseline_headless", "high_res"),
    "ant_colony": ("baseline_headless", "high_ant_count"),
}

MEMORY_CASES = {
    "particle_fountain": ("baseline_headless", "high_capacity", "paging_small_chunks"),
    "tower_defense": ("baseline_headless", "paging_small_chunks"),
    "traffic_ring": ("baseline_headless", "near_jam", "paging_small_chunks"),
    "reaction_diffusion": ("baseline_headless", "high_res", "ultra_res"),
    "ant_colony": ("baseline_headless", "high_ant_count", "large_grid"),
}


def _run(cmd: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess:
    print("+", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=cwd or REPO_ROOT, check=False, text=True, capture_output=True)
    if proc.returncode != 0:
        if proc.stdout:
            print(proc.stdout, file=sys.stderr, end="" if proc.stdout.endswith("\n") else "\n")
        if proc.stderr:
            print(proc.stderr, file=sys.stderr, end="" if proc.stderr.endswith("\n") else "\n")
        raise subprocess.CalledProcessError(proc.returncode, cmd, output=proc.stdout, stderr=proc.stderr)
    return proc


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _run_benchmark_case(section: Path, demo: str, case_name: str) -> None:
    case_dir = _ensure_dir(section / demo / case_name)
    proc = _run(
        [
            sys.executable,
            BENCHMARK_SCRIPTS[demo],
            "--case",
            case_name,
            "--repeat",
            str(PERFORMANCE_REPEATS),
            "--csv-dir",
            str(case_dir),
            "--json",
        ]
    )
    (case_dir / "summary.json").write_text(proc.stdout, encoding="utf-8")


def _run_benchmark_suite(results: Path, suite_name: str, cases_by_demo: dict[str, tuple[str, ...]]) -> None:
    section = _ensure_dir(results / suite_name)
    for demo, case_names in cases_by_demo.items():
        for case_name in case_names:
            _run_benchmark_case(section, demo, case_name)


def run_correctness(results: Path) -> None:
    section = _ensure_dir(results / "correctness")
    r = str(CORRECTNESS_REPEATS)

    _run(
        [
            sys.executable,
            "strata/demos/particle_fountain/compare.py",
            "--repeat",
            r,
            "--delay-window",
            "0",
            "--csv-dir",
            str(section / "particle_fountain"),
            "--quiet",
        ]
    )
    _run([sys.executable, "strata/demos/tower_defense/compare.py", "--repeat", r, "--quiet"])
    _run(
        [
            sys.executable,
            "strata/demos/traffic_ring/compare.py",
            "--repeat",
            r,
            "--quiet",
        ]
    )
    _run(
        [
            sys.executable,
            "strata/demos/ant_colony/compare.py",
            "--repeat",
            r,
            "--csv-dir",
            str(section / "ant_colony"),
            "--quiet",
        ]
    )
    _run(
        [
            sys.executable,
            "strata/demos/reaction_diffusion/compare.py",
            "--repeat",
            r,
            "--csv-dir",
            str(section / "reaction_diffusion"),
            "--quiet",
        ]
    )
    proc = _run([sys.executable, "strata/demos/ecs_lifecycle.py", "--steps", "6", "--trace"])
    (section / "ecs_lifecycle_trace.txt").write_text(proc.stdout, encoding="utf-8")


def run_performance(results: Path) -> None:
    section = _ensure_dir(results / "performance")
    repeats = str(PERFORMANCE_REPEATS)
    case = BASELINE_CASE

    strata = _ensure_dir(section / "strata")
    hw = _ensure_dir(section / "handwritten")

    _run(
        [
            sys.executable,
            "strata/demos/particle_fountain/benchmark.py",
            "--case",
            case,
            "--repeat",
            repeats,
            "--csv-dir",
            str(strata / "particle_fountain"),
            "--quiet",
        ]
    )
    _run(
        [
            sys.executable,
            "strata/demos/tower_defense/benchmark.py",
            "--case",
            case,
            "--repeat",
            repeats,
            "--csv-dir",
            str(strata / "tower_defense"),
            "--quiet",
        ]
    )
    _run(
        [
            sys.executable,
            "strata/demos/traffic_ring/benchmark.py",
            "--case",
            case,
            "--repeat",
            repeats,
            "--csv-dir",
            str(strata / "traffic_ring"),
            "--quiet",
        ]
    )
    _run(
        [
            sys.executable,
            "strata/demos/reaction_diffusion/benchmark.py",
            "--case",
            case,
            "--repeat",
            repeats,
            "--csv-dir",
            str(strata / "reaction_diffusion"),
            "--quiet",
        ]
    )
    _run(
        [
            sys.executable,
            "strata/demos/ant_colony/benchmark.py",
            "--case",
            case,
            "--repeat",
            repeats,
            "--csv-dir",
            str(strata / "ant_colony"),
            "--quiet",
        ]
    )

    _run(
        [
            sys.executable,
            "strata/demos/particle_fountain/handwritten_benchmark.py",
            "--case",
            case,
            "--repeat",
            repeats,
            "--csv-dir",
            str(hw / "particle_fountain"),
            "--quiet",
        ]
    )
    _run(
        [
            sys.executable,
            "strata/demos/tower_defense/handwritten_benchmark.py",
            "--case",
            case,
            "--repeat",
            repeats,
            "--csv-dir",
            str(hw / "tower_defense"),
            "--quiet",
        ]
    )
    _run(
        [
            sys.executable,
            "strata/demos/traffic_ring/handwritten_benchmark.py",
            "--case",
            case,
            "--repeat",
            repeats,
            "--csv-dir",
            str(hw / "traffic_ring"),
            "--quiet",
        ]
    )
    _run(
        [
            sys.executable,
            "strata/demos/reaction_diffusion/handwritten_benchmark.py",
            "--case",
            case,
            "--repeat",
            repeats,
            "--csv-dir",
            str(hw / "reaction_diffusion"),
            "--quiet",
        ]
    )
    _run(
        [
            sys.executable,
            "strata/demos/ant_colony/handwritten_benchmark.py",
            "--case",
            case,
            "--repeat",
            repeats,
            "--csv-dir",
            str(hw / "ant_colony"),
            "--quiet",
        ]
    )


def run_stratair(results: Path) -> None:
    section = _ensure_dir(results / "stratair")
    proc = _run(
        [
            sys.executable,
            "strata/demos/paging_verify.py",
            "--steps",
            "4",
            "--explicit-budget",
            "--budget-bytes",
            "2048",
        ],
    )
    (section / "paging_verify.txt").write_text(proc.stdout, encoding="utf-8")
    _run(
        [
            sys.executable,
            "strata/demos/ir_dump_all.py",
            "--out-dir",
            str(section / "ir_dump"),
            "--skip-cuda",
        ]
    )


def run_readback(results: Path) -> None:
    _run_benchmark_suite(results, "readback", READBACK_CASES)


def run_structural(results: Path) -> None:
    _run_benchmark_suite(results, "structural", STRUCTURAL_CASES)


def run_memory(results: Path) -> None:
    _run_benchmark_suite(results, "memory", MEMORY_CASES)


def run_ablation(results: Path) -> None:
    run_readback(results / "ablation")
    run_structural(results / "ablation")
    run_memory(results / "ablation")


def write_manifest(results: Path, sections: list[str]) -> None:
    manifest = {
        "eval_seed": EVAL_SEED,
        "eval_seed_size": EVAL_SEED_SIZE,
        "correctness_repeats": CORRECTNESS_REPEATS,
        "performance_repeats": PERFORMANCE_REPEATS,
        "sections_run": sections,
        "results_dir": str(results.relative_to(REPO_ROOT)),
        "csv_note": "Per-step rows buffered in memory; one write_trace_csv() at end of each run.",
        "summary_note": "Manuscript benchmark sections write captured benchmark JSON to summary.json beside CSV traces.",
    }
    (results / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Strata evaluations (CSV traces, no JSON stdout).")
    parser.add_argument(
        "--section",
        choices=(
            "all",
            "correctness",
            "performance",
            "stratair",
            "ablation",
            "readback",
            "structural",
            "memory",
        ),
        default="all",
    )
    parser.add_argument("--results-dir", default=EVAL_RESULTS_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    results = (REPO_ROOT / args.results_dir).resolve()
    _ensure_dir(results)

    sections: list[str] = []
    if args.section in ("all", "correctness"):
        run_correctness(results)
        sections.append("correctness")
    if args.section in ("all", "performance"):
        run_performance(results)
        sections.append("performance")
    if args.section in ("all", "stratair"):
        run_stratair(results)
        sections.append("stratair")
    if args.section in ("readback",):
        run_readback(results)
        sections.append("readback")
    if args.section in ("structural",):
        run_structural(results)
        sections.append("structural")
    if args.section in ("memory",):
        run_memory(results)
        sections.append("memory")
    if args.section in ("all", "ablation"):
        run_ablation(results)
        sections.append("ablation")

    write_manifest(results, sections)
    print(f"\nDone. CSV traces under: {results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
