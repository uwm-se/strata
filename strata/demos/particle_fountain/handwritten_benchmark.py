import argparse
import sys
from pathlib import Path


# Allow the benchmark to be run directly via `python strata/demos/particle_fountain/handwritten_benchmark.py`.
if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from strata.demos._shared.cli import add_quiet_argument, emit_report
from strata.demos._shared.eval_defaults import EVAL_SEED
from strata.demos._shared.handwritten_runtime import release_device_memory
from strata.demos._shared.workload_seed import config_with_seed
from strata.demos.particle_fountain import benchmark as dsl_bench
from strata.demos.particle_fountain import handwritten as hw


_STRATA_ONLY_CASES = frozenset(
    {
        "non_gpu_resident",
        "storage_grow",
        "storage_preallocated",
        "paging_small_chunks",
    }
)

CASE_CONFIGS = {
    name: {"description": spec["description"], "config": spec["config"]}
    for name, spec in dsl_bench.CASE_CONFIGS.items()
    if name not in _STRATA_ONLY_CASES
}


def run_single_case(case_name, *, profile_runtime=False, csv_path=None):
    case = CASE_CONFIGS[case_name]
    config = config_with_seed(case["config"])
    result = hw.run_handwritten_particle_fountain(
        config,
        enable_profiling=profile_runtime,
        csv_path=csv_path,
    )
    result["case"] = case_name
    result["description"] = case["description"]
    result["csv_path"] = csv_path
    return result


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Benchmark the handwritten GPU particle fountain demo.")
    parser.add_argument("--case", choices=sorted(CASE_CONFIGS), action="append", help="Benchmark case(s) to run.")
    parser.add_argument("--repeat", type=int, default=1, help="How many times to run each selected case.")
    parser.add_argument("--profile-runtime", action="store_true", help="Enable runtime stage profiling for all runs.")
    parser.add_argument("--csv-dir", type=str, help="Directory for per-step CSV traces.")
    parser.add_argument("--json", action="store_true", help="Print compact JSON.")
    add_quiet_argument(parser)
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args(sys.argv[1:])
    if args.repeat <= 0:
        raise ValueError("repeat must be positive")

    selected_cases = args.case or list(CASE_CONFIGS)
    report = {"eval_seed": EVAL_SEED, "cases": {}}
    for case_name in selected_cases:
        runs = []
        for run_idx in range(args.repeat):
            csv_path = None
            if args.csv_dir:
                csv_path = str(Path(args.csv_dir) / f"{case_name}_run_{run_idx + 1}.csv")
            runs.append(
                run_single_case(
                    case_name,
                    profile_runtime=args.profile_runtime,
                    csv_path=csv_path,
                )
            )
            release_device_memory()
        report["cases"][case_name] = dsl_bench.summarize_case_runs(
            case_name,
            CASE_CONFIGS[case_name]["description"],
            runs,
        )

    emit_report(report, args=args)
