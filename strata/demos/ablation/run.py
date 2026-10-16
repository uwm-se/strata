"""Additive-from-baseline ablation driver.

Workload sizes, steps, and demo constants come from each demo's
`baseline_headless` config. plus_* turns on one mechanism; minus_residency
turns residency off. full is the combined stack.

  python strata/demos/ablation/run.py
  python strata/demos/ablation/run.py --demo particle_fountain --variant baseline_headless
  python strata/demos/ablation/run.py --demo particle_fountain --variant plus_paging
  python strata/demos/ablation/run.py --out-dir results/ablation_from_baseline --repeat 3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from strata.backends import gpu_ops
from strata.demos._shared.cli import add_quiet_argument, emit_report
from strata.demos._shared.eval_defaults import EVAL_SEED
from strata.demos.ablation.cases import DEMO_ORDER, VARIANTS, all_specs
from strata.demos.ablation.execute import run_spec


def _json_ready(value):
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except Exception:
            return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Run additive-from-baseline Strata runtime ablations.")
    parser.add_argument("--demo", action="append", choices=list(DEMO_ORDER), help="Demo(s) to run. Default: all.")
    parser.add_argument("--variant", action="append", choices=list(VARIANTS), help="Variant(s) to run. Default: all.")
    parser.add_argument("--repeat", type=int, default=1, help="Repeats per (demo, variant).")
    parser.add_argument("--out-dir", type=str, default="results/ablation_from_baseline")
    parser.add_argument("--profile-runtime", action="store_true")
    parser.add_argument("--json", action="store_true")
    add_quiet_argument(parser)
    return parser.parse_args(argv)


def main(argv):
    args = parse_args(argv)
    if args.repeat <= 0:
        raise ValueError("repeat must be positive")
    demos = tuple(args.demo) if args.demo else DEMO_ORDER
    variants = set(args.variant) if args.variant else set(VARIANTS)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    gpu_ops.stabilize_device()
    report = {
        "eval_seed": EVAL_SEED,
        "suite": "from_baseline",
        "variants": list(VARIANTS),
        "demos": list(demos),
        "repeat": args.repeat,
        "cases": {},
    }

    for spec in all_specs(demos):
        if spec.variant not in variants:
            continue
        case_id = f"{spec.demo}/{spec.variant}"
        case_dir = out_root / spec.demo / spec.variant
        case_dir.mkdir(parents=True, exist_ok=True)
        runs = []
        for run_idx in range(args.repeat):
            csv_path = None
            if not spec.skipped:
                run_dir = case_dir / f"run_{run_idx + 1}"
                run_dir.mkdir(parents=True, exist_ok=True)
                csv_path = str(run_dir / f"{spec.variant}.csv")
            result = run_spec(spec, csv_path=csv_path, profile_runtime=args.profile_runtime)
            runs.append(_json_ready(result))
            gpu_ops.stabilize_device()
        case_record = {
            "case": case_id,
            "runs": runs,
            "summary": _summarize(runs),
        }
        (case_dir / "summary.json").write_text(json.dumps(case_record, indent=2, sort_keys=True), encoding="utf-8")
        report["cases"][case_id] = case_record

    (out_root / "summary.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    emit_report(report, args=args)


def _summarize(runs: list[dict]) -> dict:
    if not runs:
        return {}
    if not runs[0].get("ran", True):
        return {"skipped": True, "skip_reason": runs[0].get("skip_reason", "")}

    def mean(key):
        values = [run[key] for run in runs if isinstance(run.get(key), (int, float))]
        return (sum(values) / len(values)) if values else None

    return {
        "repeat_count": len(runs),
        "simulation_fps_mean": mean("simulation_fps"),
        "step_fps_mean": mean("step_fps"),
        "simulation_wall_s_mean": mean("simulation_wall_s"),
        "compile_wall_s_mean": mean("compile_wall_s"),
        "host_materialization_s_mean": mean("host_materialization_s"),
        "steps_mean": mean("steps"),
    }


if __name__ == "__main__":
    main(sys.argv[1:])
