#!/usr/bin/env python3
"""Run manuscript comparison data collection.

Output layout:
  results/manuscript_comparisons/
    particle_fountain/
      dsl/
      handwritten/
      ablation/
    ...

Benchmarks can be collected in separate measurement modes so performance,
profiling, and correctness traces do not get mixed in manuscript tables.
JSON summaries, stdout/stderr logs, and command metadata are saved beside the
generated artifacts so each folder is self-contained for manuscript tables/plots.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from strata.demos.run_evaluations import (  # noqa: E402
    BENCHMARK_SCRIPTS,
    MEMORY_CASES,
    READBACK_CASES,
    STRUCTURAL_CASES,
)

DEFAULT_RESULTS_DIR = "results/manuscript_comparisons"
DEFAULT_REPEAT = 3
BASELINE_CASE = "baseline_headless"
MEASUREMENT_MODES = ("instrumented", "performance", "profiling", "correctness")

DEMO_ORDER = (
    "particle_fountain",
    "tower_defense",
    "traffic_ring",
    "reaction_diffusion",
    "ant_colony",
)

HANDWRITTEN_BENCHMARKS = {
    "particle_fountain": "strata/demos/particle_fountain/handwritten_benchmark.py",
    "tower_defense": "strata/demos/tower_defense/handwritten_benchmark.py",
    "traffic_ring": "strata/demos/traffic_ring/handwritten_benchmark.py",
    "reaction_diffusion": "strata/demos/reaction_diffusion/handwritten_benchmark.py",
    "ant_colony": "strata/demos/ant_colony/handwritten_benchmark.py",
}


def measurement_mode_settings(mode: str) -> dict[str, bool]:
    if mode == "instrumented":
        return {"profile_runtime": True, "csv_enabled": True}
    if mode == "performance":
        return {"profile_runtime": False, "csv_enabled": False}
    if mode == "profiling":
        return {"profile_runtime": True, "csv_enabled": True}
    if mode == "correctness":
        return {"profile_runtime": False, "csv_enabled": True}
    raise ValueError(f"Unknown measurement mode: {mode}")


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _dedupe_cases(*groups: tuple[str, ...]) -> list[str]:
    cases: list[str] = []
    seen: set[str] = set()
    for group in groups:
        for case_name in group:
            if case_name in seen:
                continue
            seen.add(case_name)
            cases.append(case_name)
    return cases


def ablation_cases_for_demo(demo: str) -> list[str]:
    return _dedupe_cases(
        READBACK_CASES[demo],
        STRUCTURAL_CASES[demo],
        MEMORY_CASES[demo],
    )


def _write_json_or_text(path: Path, text: str) -> None:
    stripped = text.strip()
    if not stripped:
        path.write_text("", encoding="utf-8")
        return
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        path.write_text(text, encoding="utf-8")
        return
    path.write_text(json.dumps(parsed, indent=2, sort_keys=True), encoding="utf-8")


def _json_from_stdout(text: str):
    stripped = text.strip()
    if not stripped:
        return None
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        return None


def _run_entries_from_summary(summary) -> list[tuple[str, list[dict]]]:
    if not isinstance(summary, dict):
        return []
    cases = summary.get("cases")
    if isinstance(cases, dict):
        entries = []
        for case_name, case_summary in cases.items():
            if isinstance(case_summary, dict) and isinstance(case_summary.get("runs"), list):
                entries.append((str(case_name), case_summary["runs"]))
        return entries
    if isinstance(summary.get("runs"), list):
        return [(str(summary.get("case", BASELINE_CASE)), summary["runs"])]
    return []


def _run_summary_path(out_dir: Path, run: dict, run_idx: int) -> Path:
    csv_path = run.get("csv_path") if isinstance(run, dict) else None
    if csv_path:
        csv_file = Path(csv_path)
        if not csv_file.is_absolute():
            csv_file = REPO_ROOT / csv_file
        return csv_file.parent / "summary.json"
    return out_dir / f"run_{run_idx + 1}" / "summary.json"


def write_per_run_summaries(out_dir: Path, summary) -> None:
    for case_name, runs in _run_entries_from_summary(summary):
        for run_idx, run in enumerate(runs):
            if not isinstance(run, dict):
                continue
            run_summary_path = _run_summary_path(out_dir, run, run_idx)
            _ensure_dir(run_summary_path.parent)
            payload = {
                "case": case_name,
                "run_index": run_idx + 1,
                "run": run,
            }
            run_summary_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def run_command(
    cmd: list[str],
    *,
    cwd: Path,
    out_dir: Path,
    continue_on_error: bool,
    write_stdout_log: bool = True,
) -> subprocess.CompletedProcess:
    _ensure_dir(out_dir)
    (out_dir / "command.txt").write_text(" ".join(cmd) + "\n", encoding="utf-8")
    print("+", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=cwd, check=False, text=True, capture_output=True)
    if write_stdout_log or proc.returncode != 0:
        (out_dir / "stdout.log").write_text(proc.stdout, encoding="utf-8")
    else:
        (out_dir / "stdout.log").write_text(
            "JSON stdout captured in summary.json.\n",
            encoding="utf-8",
        )
    (out_dir / "stderr.log").write_text(proc.stderr, encoding="utf-8")
    (out_dir / "returncode.txt").write_text(f"{proc.returncode}\n", encoding="utf-8")
    if proc.returncode != 0 and not continue_on_error:
        if proc.stdout:
            print(proc.stdout, file=sys.stderr, end="" if proc.stdout.endswith("\n") else "\n")
        if proc.stderr:
            print(proc.stderr, file=sys.stderr, end="" if proc.stderr.endswith("\n") else "\n")
        raise subprocess.CalledProcessError(proc.returncode, cmd, output=proc.stdout, stderr=proc.stderr)
    return proc


def run_json_command(
    cmd: list[str],
    *,
    cwd: Path,
    out_dir: Path,
    continue_on_error: bool,
    skip_existing: bool = False,
) -> None:
    if skip_existing and (out_dir / "summary.json").exists() and (out_dir / "returncode.txt").exists():
        if (out_dir / "returncode.txt").read_text(encoding="utf-8").strip() == "0":
            print(f"+ skip existing {out_dir}", flush=True)
            return
    proc = run_command(
        cmd,
        cwd=cwd,
        out_dir=out_dir,
        continue_on_error=continue_on_error,
        write_stdout_log=False,
    )
    if proc.returncode == 0:
        _write_json_or_text(out_dir / "summary.json", proc.stdout)
        write_per_run_summaries(out_dir, _json_from_stdout(proc.stdout))


def run_dsl_baseline(
    *,
    python_exe: str,
    results_dir: Path,
    repeat: int,
    continue_on_error: bool,
    skip_existing: bool,
    profile_runtime: bool,
    csv_enabled: bool,
    tower_defense_goal_escape_limit: int | None = None,
) -> None:
    for demo in DEMO_ORDER:
        out_dir = _ensure_dir(results_dir / demo / "dsl")
        cmd = [
            python_exe,
            BENCHMARK_SCRIPTS[demo],
            "--case",
            BASELINE_CASE,
            "--repeat",
            str(repeat),
            "--json",
        ]
        if profile_runtime:
            cmd.append("--profile-runtime")
        if csv_enabled:
            cmd.extend(["--csv-dir", str(out_dir / "csv")])
        if demo == "tower_defense" and tower_defense_goal_escape_limit is not None:
            cmd.extend(["--goal-escape-limit", str(int(tower_defense_goal_escape_limit))])
        run_json_command(
            cmd,
            cwd=REPO_ROOT,
            out_dir=out_dir,
            continue_on_error=continue_on_error,
            skip_existing=skip_existing,
        )


def run_handwritten_baseline(
    *,
    python_exe: str,
    results_dir: Path,
    repeat: int,
    continue_on_error: bool,
    skip_existing: bool,
    profile_runtime: bool,
    csv_enabled: bool,
    tower_defense_goal_escape_limit: int | None = None,
) -> None:
    for demo in DEMO_ORDER:
        out_dir = _ensure_dir(results_dir / demo / "handwritten")
        cmd = [
            python_exe,
            HANDWRITTEN_BENCHMARKS[demo],
            "--case",
            BASELINE_CASE,
            "--repeat",
            str(repeat),
            "--json",
        ]
        if profile_runtime:
            cmd.append("--profile-runtime")
        if csv_enabled:
            cmd.extend(["--csv-dir", str(out_dir / "csv")])
        if demo == "tower_defense" and tower_defense_goal_escape_limit is not None:
            cmd.extend(["--goal-escape-limit", str(int(tower_defense_goal_escape_limit))])
        run_json_command(
            cmd,
            cwd=REPO_ROOT,
            out_dir=out_dir,
            continue_on_error=continue_on_error,
            skip_existing=skip_existing,
        )


def run_ablation_suite(
    *,
    python_exe: str,
    results_dir: Path,
    repeat: int,
    continue_on_error: bool,
    skip_existing: bool,
    profile_runtime: bool,
    csv_enabled: bool,
    tower_defense_goal_escape_limit: int | None = None,
) -> None:
    for demo in DEMO_ORDER:
        for case_name in ablation_cases_for_demo(demo):
            out_dir = _ensure_dir(results_dir / demo / "ablation" / case_name)
            cmd = [
                python_exe,
                BENCHMARK_SCRIPTS[demo],
                "--case",
                case_name,
                "--repeat",
                str(repeat),
                "--json",
            ]
            if profile_runtime:
                cmd.append("--profile-runtime")
            if csv_enabled:
                cmd.extend(["--csv-dir", str(out_dir / "csv")])
            if demo == "tower_defense" and tower_defense_goal_escape_limit is not None:
                cmd.extend(["--goal-escape-limit", str(int(tower_defense_goal_escape_limit))])
            run_json_command(
                cmd,
                cwd=REPO_ROOT,
                out_dir=out_dir,
                continue_on_error=continue_on_error,
                skip_existing=skip_existing,
            )


def _load_json(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _first_run_config(summary) -> dict | None:
    if not isinstance(summary, dict):
        return None
    if isinstance(summary.get("runs"), list) and summary["runs"]:
        config = summary["runs"][0].get("config")
        return config if isinstance(config, dict) else None
    cases = summary.get("cases")
    if isinstance(cases, dict):
        for case_summary in cases.values():
            if not isinstance(case_summary, dict):
                continue
            runs = case_summary.get("runs")
            if isinstance(runs, list) and runs:
                config = runs[0].get("config")
                return config if isinstance(config, dict) else None
    return None


def _case_summary_config(summary, case_name: str) -> dict | None:
    if not isinstance(summary, dict):
        return None
    cases = summary.get("cases")
    if isinstance(cases, dict) and case_name in cases:
        return _first_run_config({"cases": {case_name: cases[case_name]}})
    if summary.get("case") == case_name:
        return _first_run_config(summary)
    return _first_run_config(summary)


def write_workload_configs(results_dir: Path) -> None:
    for demo in DEMO_ORDER:
        demo_dir = _ensure_dir(results_dir / demo)
        workload_config = {
            "demo": demo,
            "config_note": (
                "Configurations are extracted from benchmark summary.json files after successful runs. "
                "If a category was skipped or failed, its config may be null."
            ),
            "dsl": {
                BASELINE_CASE: _case_summary_config(
                    _load_json(demo_dir / "dsl" / "summary.json"),
                    BASELINE_CASE,
                )
            },
            "handwritten": {
                BASELINE_CASE: _case_summary_config(
                    _load_json(demo_dir / "handwritten" / "summary.json"),
                    BASELINE_CASE,
                )
            },
            "ablation": {},
        }
        for case_name in ablation_cases_for_demo(demo):
            workload_config["ablation"][case_name] = _case_summary_config(
                _load_json(demo_dir / "ablation" / case_name / "summary.json"),
                case_name,
            )
        (demo_dir / "workload_config.json").write_text(
            json.dumps(workload_config, indent=2, sort_keys=True),
            encoding="utf-8",
        )


def write_manifest(
    results_dir: Path,
    *,
    repeat: int,
    python_exe: str,
    measurement_mode: str,
    profile_runtime: bool,
    csv_enabled: bool,
    tower_defense_goal_escape_limit: int | None,
) -> None:
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "repeat": int(repeat),
        "csv_warmup_rows_dropped": 0,
        "measurement_mode": measurement_mode,
        "profile_runtime": bool(profile_runtime),
        "csv_enabled": bool(csv_enabled),
        "tower_defense_goal_escape_limit": (
            None if tower_defense_goal_escape_limit is None else int(tower_defense_goal_escape_limit)
        ),
        "python": python_exe,
        "layout": {
            "dsl": "Per-demo Strata DSL baseline for this measurement mode.",
            "handwritten": "Per-demo handwritten GPU baseline for this measurement mode.",
            "ablation": "Per-demo DSL ablation cases for this measurement mode.",
        },
        "demos": {
            demo: {
                "dsl_cases": [BASELINE_CASE],
                "handwritten_cases": [BASELINE_CASE],
                "ablation_cases": ablation_cases_for_demo(demo),
            }
            for demo in DEMO_ORDER
        },
    }
    (results_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run all Strata manuscript comparisons: DSL, handwritten, and ablations."
    )
    parser.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--repeat", type=int, default=DEFAULT_REPEAT)
    parser.add_argument("--python", default=sys.executable, help="Python executable to use for child runs.")
    parser.add_argument(
        "--category",
        choices=("all", "dsl", "handwritten", "ablation"),
        default="all",
        help="Limit execution to one category.",
    )
    parser.add_argument(
        "--measurement-mode",
        choices=MEASUREMENT_MODES,
        default="instrumented",
        help=(
            "Collection mode: instrumented preserves the historical profile+CSV layout; "
            "performance disables profiling and CSV; profiling enables profile+CSV; "
            "correctness writes CSV without profiling."
        ),
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Keep running remaining cases if one command fails.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip categories/cases with an existing successful summary.json and returncode.txt.",
    )
    parser.add_argument(
        "--tower-defense-goal-escape-limit",
        type=int,
        default=200,
        help="Override tower defense goal reached threshold for DSL, handwritten, and ablation runs.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if int(args.repeat) <= 0:
        raise ValueError("repeat must be positive")

    mode_settings = measurement_mode_settings(args.measurement_mode)
    requested_results_dir = (REPO_ROOT / args.results_dir).resolve()
    results_dir = _ensure_dir(
        requested_results_dir
        if args.measurement_mode == "instrumented"
        else requested_results_dir / args.measurement_mode
    )
    write_manifest(
        results_dir,
        repeat=int(args.repeat),
        python_exe=args.python,
        measurement_mode=args.measurement_mode,
        profile_runtime=mode_settings["profile_runtime"],
        csv_enabled=mode_settings["csv_enabled"],
        tower_defense_goal_escape_limit=args.tower_defense_goal_escape_limit,
    )

    if args.category in ("all", "dsl"):
        run_dsl_baseline(
            python_exe=args.python,
            results_dir=results_dir,
            repeat=int(args.repeat),
            continue_on_error=bool(args.continue_on_error),
            skip_existing=bool(args.skip_existing),
            profile_runtime=mode_settings["profile_runtime"],
            csv_enabled=mode_settings["csv_enabled"],
            tower_defense_goal_escape_limit=args.tower_defense_goal_escape_limit,
        )
    if args.category in ("all", "handwritten"):
        run_handwritten_baseline(
            python_exe=args.python,
            results_dir=results_dir,
            repeat=int(args.repeat),
            continue_on_error=bool(args.continue_on_error),
            skip_existing=bool(args.skip_existing),
            profile_runtime=mode_settings["profile_runtime"],
            csv_enabled=mode_settings["csv_enabled"],
            tower_defense_goal_escape_limit=args.tower_defense_goal_escape_limit,
        )
    if args.category in ("all", "ablation"):
        run_ablation_suite(
            python_exe=args.python,
            results_dir=results_dir,
            repeat=int(args.repeat),
            continue_on_error=bool(args.continue_on_error),
            skip_existing=bool(args.skip_existing),
            profile_runtime=mode_settings["profile_runtime"],
            csv_enabled=mode_settings["csv_enabled"],
            tower_defense_goal_escape_limit=args.tower_defense_goal_escape_limit,
        )

    write_workload_configs(results_dir)
    print(f"\nDone. Results written to: {results_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
