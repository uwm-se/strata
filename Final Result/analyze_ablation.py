"""Compare tower-defense ablation runs with the standard baseline.

The RTX 4060 baseline is ``Final Result/rtx4060/Ablation/Standard``
(``run_N/baseline_headless.csv``). Each variant in that Ablation folder is
divided by that standard step rate.

  python "Final Result/analyze_ablation.py"

Writes ``ablation_comparison.txt``, ``ablation_comparison.json``, and
``ablation_comparison.csv`` next to this script.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter
from pathlib import Path

WARMUP_STEPS = 10
SLOW_STEP_FACTOR = 2.0

VARIANT_ORDER = (
    "Standard",
    "baseline_headless",
    "plus_paging",
    "plus_grow",
    "plus_compaction",
    "plus_compaction_needed",
    "minus_residency",
    "full",
)

HERE = Path(__file__).resolve().parent
DEFAULT_GPUS = (("rtx4060", HERE / "rtx4060" / "Ablation"),)


def _mean(values):
    values = [value for value in values if value is not None]
    if not values:
        return None
    return statistics.fmean(values)


def _stdev(values):
    values = [value for value in values if value is not None]
    if len(values) < 2:
        return 0.0 if values else None
    return statistics.stdev(values)


def _percentile(values, pct):
    xs = sorted(values)
    if not xs:
        return None
    if len(xs) == 1:
        return xs[0]
    rank = (len(xs) - 1) * (pct / 100.0)
    lo = int(rank)
    hi = min(lo + 1, len(xs) - 1)
    frac = rank - lo
    return xs[lo] * (1.0 - frac) + xs[hi] * frac


def _unique(values):
    return sorted({value for value in values if value is not None})


def _fmt(value, digits=2):
    if value is None:
        return "-"
    return f"{value:.{digits}f}"


def _load_summary(variant_dir: Path) -> dict:
    summary_path = variant_dir / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(summary_path)
    return json.loads(summary_path.read_text(encoding="utf-8"))


def _csv_step_times(csv_path: Path) -> list[float]:
    times = []
    with csv_path.open(newline="", encoding="utf-8") as handle:
        for index, row in enumerate(csv.DictReader(handle)):
            if index < WARMUP_STEPS:
                continue
            raw = row.get("wall_step_s") or row.get("simulation_step_s")
            if raw in (None, ""):
                continue
            host = row.get("host_materialization_s")
            host_s = float(host) if host not in (None, "") else 0.0
            times.append(float(raw) + host_s)
    return times


def _slow_step_period(times: list[float]) -> dict:
    if not times:
        return {"slow_steps": 0, "slow_fraction": None, "slow_period_steps": None}
    median = statistics.median(times)
    threshold = SLOW_STEP_FACTOR * median
    slow_indexes = [index for index, value in enumerate(times) if value > threshold]
    period = None
    if len(slow_indexes) >= 3:
        gaps = [b - a for a, b in zip(slow_indexes, slow_indexes[1:])]
        period, _count = Counter(gaps).most_common(1)[0]
    return {
        "slow_steps": len(slow_indexes),
        "slow_fraction": len(slow_indexes) / len(times),
        "slow_period_steps": period,
    }


def _paging_engaged(run: dict) -> bool:
    if not run.get("paging_enabled"):
        return False
    workload = run.get("workload") or {}
    capacity = int(workload.get("enemy_capacity") or 0)
    chunk_rows = int(workload.get("paging_chunk_rows") or 0)
    if capacity > 0 and chunk_rows >= capacity:
        return False
    memory = run.get("memory_after_run") or {}
    chunks = memory.get("paging_row_chunks_on_device")
    if chunks == 0:
        return False
    return True


def load_variant(variant_dir: Path) -> dict:
    payload = _load_summary(variant_dir)
    runs = payload.get("runs") or []
    if not runs:
        raise ValueError(f"no runs in {variant_dir / 'summary.json'}")
    first = runs[0]
    workload = first.get("workload") or {}
    step_fps = [run.get("step_fps") for run in runs]
    simulation_fps = [run.get("simulation_fps") for run in runs]
    wall_s = [run.get("simulation_wall_s") for run in runs]
    host_s = [run.get("host_materialization_s") for run in runs]
    compile_s = [run.get("compile_wall_s") for run in runs]

    per_run_steps = []
    for run in runs:
        csv_path = variant_dir / f"run_{len(per_run_steps) + 1}" / f"{variant_dir.name}.csv"
        if not csv_path.is_file():
            recorded = run.get("csv_path")
            csv_path = Path(recorded) if recorded else csv_path
            if not csv_path.is_file():
                csv_path = variant_dir / f"run_{len(per_run_steps) + 1}" / f"{variant_dir.name}.csv"
        times = _csv_step_times(csv_path) if csv_path.is_file() else []
        if not times:
            per_run_steps.append(None)
            continue
        shape = _slow_step_period(times)
        per_run_steps.append(
            {
                "step_ms_mean": statistics.fmean(times) * 1000.0,
                "step_ms_p50": statistics.median(times) * 1000.0,
                "step_ms_p95": _percentile(times, 95) * 1000.0,
                **shape,
            }
        )

    present_steps = [item for item in per_run_steps if item is not None]
    return {
        "variant": variant_dir.name,
        "runs": len(runs),
        "description": first.get("description"),
        "simulation_fps_mean": _mean(simulation_fps),
        "simulation_fps_stdev": _stdev(simulation_fps),
        "step_fps_mean": _mean(step_fps),
        "step_fps_stdev": _stdev(step_fps),
        "simulation_wall_s_mean": _mean(wall_s),
        "host_materialization_s_mean": _mean(host_s),
        "compile_wall_s_mean": _mean(compile_s),
        "steps": _unique(run.get("steps") for run in runs),
        "spawned": _unique(run.get("spawned") for run in runs),
        "killed": _unique(run.get("killed") for run in runs),
        "escaped": _unique(run.get("escaped") for run in runs),
        "remaining": _unique(run.get("remaining") for run in runs),
        "paging_enabled": bool(first.get("paging_enabled")),
        "paging_engaged": all(_paging_engaged(run) for run in runs) if first.get("paging_enabled") else False,
        "paging_chunk_rows": workload.get("paging_chunk_rows"),
        "enemy_capacity": workload.get("enemy_capacity"),
        "enemy_initial_capacity": workload.get("enemy_initial_capacity"),
        "storage_grow_enabled": bool(first.get("storage_grow_enabled")),
        "compaction_every_n_steps": first.get("compaction_every_n_steps"),
        "compaction_if_holes": bool(first.get("compaction_if_holes")),
        "force_host_roundtrip": bool(first.get("force_host_roundtrip")),
        "paging_row_chunks_on_device": _unique(
            (run.get("memory_after_run") or {}).get("paging_row_chunks_on_device") for run in runs
        ),
        "step_ms_mean": _mean(item["step_ms_mean"] for item in present_steps),
        "step_ms_p50": _mean(item["step_ms_p50"] for item in present_steps),
        "step_ms_p95": _mean(item["step_ms_p95"] for item in present_steps),
        "slow_step_fraction": _mean(item["slow_fraction"] for item in present_steps),
        "slow_period_steps": _unique(item["slow_period_steps"] for item in present_steps),
        "run_step_fps": step_fps,
        "baseline_step_fps_ratio": None,
    }


def _last_csv_row(csv_path: Path) -> dict:
    last = None
    with csv_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            last = row
    if last is None:
        raise ValueError(f"empty csv: {csv_path}")
    return last


def _float_field(row: dict, name: str) -> float:
    raw = row.get(name)
    if raw in (None, ""):
        return 0.0
    return float(raw)


def _int_field(row: dict, name: str) -> int:
    raw = row.get(name)
    if raw in (None, ""):
        return 0
    return int(float(raw))


def load_standard_baseline(standard_dir: Path) -> dict:
    """Baseline CSVs live in Ablation/Standard/run_N/baseline_headless.csv, with no summary.json."""
    csv_paths = sorted(standard_dir.glob("run_*/baseline_headless.csv"))
    if not csv_paths:
        raise FileNotFoundError(standard_dir / "run_*/baseline_headless.csv")
    step_fps = []
    simulation_fps = []
    wall_s = []
    host_s = []
    spawned = []
    killed = []
    escaped = []
    remaining = []
    steps = []
    per_run_steps = []
    for csv_path in csv_paths:
        last = _last_csv_row(csv_path)
        frames = _int_field(last, "frame")
        wall = _float_field(last, "cumulative_wall_time_s")
        host_total = 0.0
        with csv_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                host_total += _float_field(row, "host_materialization_s")
        step_fps.append(frames / wall if wall > 0 else None)
        simulation_fps.append((frames * _float_field(last, "sim_step_seconds")) / wall if wall > 0 else None)
        wall_s.append(wall)
        host_s.append(host_total)
        spawned.append(_int_field(last, "entity_spawned"))
        killed.append(_int_field(last, "entity_killed"))
        escaped.append(_int_field(last, "escaped"))
        remaining.append(_int_field(last, "active_enemies"))
        steps.append(frames)
        times = _csv_step_times(csv_path)
        if not times:
            per_run_steps.append(None)
            continue
        shape = _slow_step_period(times)
        per_run_steps.append(
            {
                "step_ms_mean": statistics.fmean(times) * 1000.0,
                "step_ms_p50": statistics.median(times) * 1000.0,
                "step_ms_p95": _percentile(times, 95) * 1000.0,
                **shape,
            }
        )
    present_steps = [item for item in per_run_steps if item is not None]
    return {
        "variant": "Standard",
        "runs": len(csv_paths),
        "description": "RTX 4060 standard Strata baseline from Ablation/Standard.",
        "simulation_fps_mean": _mean(simulation_fps),
        "simulation_fps_stdev": _stdev(simulation_fps),
        "step_fps_mean": _mean(step_fps),
        "step_fps_stdev": _stdev(step_fps),
        "simulation_wall_s_mean": _mean(wall_s),
        "host_materialization_s_mean": _mean(host_s),
        "compile_wall_s_mean": None,
        "steps": _unique(steps),
        "spawned": _unique(spawned),
        "killed": _unique(killed),
        "escaped": _unique(escaped),
        "remaining": _unique(remaining),
        "paging_enabled": False,
        "paging_engaged": False,
        "paging_chunk_rows": None,
        "enemy_capacity": None,
        "enemy_initial_capacity": None,
        "storage_grow_enabled": False,
        "compaction_every_n_steps": 0,
        "compaction_if_holes": False,
        "force_host_roundtrip": False,
        "paging_row_chunks_on_device": [],
        "step_ms_mean": _mean(item["step_ms_mean"] for item in present_steps),
        "step_ms_p50": _mean(item["step_ms_p50"] for item in present_steps),
        "step_ms_p95": _mean(item["step_ms_p95"] for item in present_steps),
        "slow_step_fraction": _mean(item["slow_fraction"] for item in present_steps),
        "slow_period_steps": _unique(item["slow_period_steps"] for item in present_steps),
        "run_step_fps": step_fps,
        "baseline_step_fps_ratio": 1.0,
    }


def _baseline_record(variants: dict) -> dict | None:
    return variants.get("Standard") or variants.get("baseline_headless")


def load_gpu(name: str, root: Path) -> dict:
    if not root.is_dir():
        raise FileNotFoundError(root)
    variants = {}
    standard_dir = root / "Standard"
    if standard_dir.is_dir() and any(standard_dir.glob("run_*/baseline_headless.csv")):
        variants["Standard"] = load_standard_baseline(standard_dir)
    for variant_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        if variant_dir.name == "Standard":
            continue
        if not (variant_dir / "summary.json").is_file():
            continue
        record = load_variant(variant_dir)
        variants[record["variant"]] = record
    baseline = _baseline_record(variants)
    baseline_fps = baseline["step_fps_mean"] if baseline else None
    baseline_name = baseline["variant"] if baseline else None
    if baseline_fps:
        for record in variants.values():
            record["baseline_step_fps_ratio"] = record["step_fps_mean"] / baseline_fps
    return {
        "gpu": name,
        "root": str(root),
        "variants": variants,
        "baseline_variant": baseline_name,
    }


def _outcome_key(record: dict) -> tuple:
    return (tuple(record["spawned"]), tuple(record["killed"]), tuple(record["escaped"]), tuple(record["steps"]))


def warnings_for(gpus: list[dict]) -> list[str]:
    notes = []
    by_name = {gpu["gpu"]: gpu for gpu in gpus}
    for gpu in gpus:
        if not gpu.get("baseline_variant"):
            notes.append(
                f"{gpu['gpu']} has no Standard or baseline_headless run, so variant/baseline ratios are omitted."
            )
        baseline = _baseline_record(gpu["variants"])
        if baseline is None:
            continue
        baseline_outcome = _outcome_key(baseline)
        for name, record in gpu["variants"].items():
            if name == gpu.get("baseline_variant"):
                continue
            if _outcome_key(record) != baseline_outcome:
                notes.append(
                    f"{gpu['gpu']} {name} did not match baseline outcome: "
                    f"spawned {record['spawned']} killed {record['killed']} escaped {record['escaped']} "
                    f"steps {record['steps']} "
                    f"(baseline spawned {baseline['spawned']} killed {baseline['killed']} "
                    f"escaped {baseline['escaped']} steps {baseline['steps']})."
                )
    names = [gpu["gpu"] for gpu in gpus]
    if len(names) >= 2:
        shared = set(by_name[names[0]]["variants"])
        for name in names[1:]:
            shared &= set(by_name[name]["variants"])
        for variant in shared:
            outcomes = {_outcome_key(by_name[name]["variants"][variant]) for name in names}
            if len(outcomes) > 1:
                detail = ", ".join(
                    f"{name} spawned {by_name[name]['variants'][variant]['spawned']}"
                    for name in names
                )
                notes.append(f"{variant} is not the same workload across GPUs: {detail}.")
        for variant in shared:
            records = [by_name[name]["variants"][variant] for name in names]
            if any(record["paging_enabled"] and not record["paging_engaged"] for record in records):
                chunk = records[0]["paging_chunk_rows"]
                capacity = records[0]["enemy_capacity"]
                notes.append(
                    f"{variant} has paging enabled but it did not engage "
                    f"(chunk_rows={chunk}, enemy_capacity={capacity}, "
                    f"row chunks on device={records[0]['paging_row_chunks_on_device']})."
                )
    else:
        for gpu in gpus:
            for name, record in gpu["variants"].items():
                if record["paging_enabled"] and not record["paging_engaged"]:
                    notes.append(
                        f"{gpu['gpu']} {name} has paging enabled but it did not engage "
                        f"(chunk_rows={record['paging_chunk_rows']}, enemy_capacity={record['enemy_capacity']}, "
                        f"row chunks on device={record['paging_row_chunks_on_device']})."
                    )
    return notes


def _variant_rows(gpu: dict) -> list[dict]:
    present = gpu["variants"]
    ordered = [name for name in VARIANT_ORDER if name in present]
    ordered.extend(name for name in present if name not in ordered)
    return [present[name] for name in ordered]


def _text_table(gpu: dict) -> list[str]:
    lines = [
        f"{gpu['gpu']}  ({gpu['root']})",
        (
            f"{'variant':24} {'runs':>4} {'step_fps':>14} {'sim_fps':>10} "
            f"{'wall_s':>10} {'host_s':>10} {'spawned':>10} {'vs base':>8}"
        ),
    ]
    for record in _variant_rows(gpu):
        ratio = record.get("baseline_step_fps_ratio")
        lines.append(
            f"{record['variant']:24} {record['runs']:4d} "
            f"{_fmt(record['step_fps_mean']):>10} sd{_fmt(record['step_fps_stdev'], 1):>5} "
            f"{_fmt(record['simulation_fps_mean']):>10} "
            f"{_fmt(record['simulation_wall_s_mean']):>10} "
            f"{_fmt(record['host_materialization_s_mean']):>10} "
            f"{str(record['spawned']):>10} "
            f"{_fmt(ratio, 3):>8}"
        )
    lines.append(
        "step_fps is simulation steps per wall second. "
        "sim_fps is simulated seconds per wall second (0.01 s per step). "
        f"vs base is step_fps / {gpu.get('baseline_variant') or 'baseline'} step_fps on this GPU."
    )
    return lines


def _cross_lines(gpus: list[dict]) -> list[str]:
    if len(gpus) < 2:
        return []
    left, right = gpus[0], gpus[1]
    shared = [name for name in VARIANT_ORDER if name in left["variants"] and name in right["variants"]]
    lines = [
        f"Same-variant speedup: {right['gpu']} step_fps / {left['gpu']} step_fps",
        f"{'variant':24} {left['gpu'] + ' ratio':>16} {right['gpu'] + ' ratio':>16} {'speedup':>10}",
    ]
    for name in shared:
        a = left["variants"][name]
        b = right["variants"][name]
        speedup = (
            b["step_fps_mean"] / a["step_fps_mean"]
            if a["step_fps_mean"]
            else None
        )
        lines.append(
            f"{name:24} {_fmt(a.get('baseline_step_fps_ratio'), 3):>16} "
            f"{_fmt(b.get('baseline_step_fps_ratio'), 3):>16} {_fmt(speedup, 3):>10}"
        )
    lines.append(
        "The two ratio columns are the ablation result. "
        "Speedup is how many times faster the second GPU ran that same variant."
    )
    return lines


def _shape_lines(gpus: list[dict]) -> list[str]:
    lines = [
        f"Per-step shape after dropping the first {WARMUP_STEPS} steps. "
        f"Step time includes host_materialization_s. "
        f"A slow step is more than {SLOW_STEP_FACTOR:.0f}x that run's median step."
    ]
    lines.append(
        f"{'gpu':10} {'variant':24} {'mean_ms':>8} {'p50_ms':>8} {'p95_ms':>8} {'slow%':>8} {'period':>8}"
    )
    for gpu in gpus:
        for record in _variant_rows(gpu):
            period = record["slow_period_steps"]
            period_text = "-" if not period else ",".join(str(item) for item in period)
            slow = record["slow_step_fraction"]
            lines.append(
                f"{gpu['gpu']:10} {record['variant']:24} "
                f"{_fmt(record['step_ms_mean'], 3):>8} "
                f"{_fmt(record['step_ms_p50'], 3):>8} "
                f"{_fmt(record['step_ms_p95'], 3):>8} "
                f"{_fmt(None if slow is None else 100.0 * slow, 1):>8} "
                f"{period_text:>8}"
            )
    return lines


def render_report(gpus: list[dict], notes: list[str]) -> str:
    blocks = []
    for gpu in gpus:
        blocks.append("\n".join(_text_table(gpu)))
    if notes:
        blocks.append("Checks\n" + "\n".join(f"- {note}" for note in notes))
    cross = _cross_lines(gpus)
    if cross:
        blocks.append("\n".join(cross))
    blocks.append("\n".join(_shape_lines(gpus)))
    return "\n\n".join(blocks) + "\n"


def _flat_rows(gpus: list[dict]) -> list[dict]:
    rows = []
    for gpu in gpus:
        for record in _variant_rows(gpu):
            row = {"gpu": gpu["gpu"], **record}
            row["run_step_fps"] = json.dumps(row["run_step_fps"])
            for key in ("steps", "spawned", "killed", "escaped", "remaining", "paging_row_chunks_on_device", "slow_period_steps"):
                row[key] = json.dumps(row[key])
            rows.append(row)
    return rows


def write_outputs(gpus: list[dict], notes: list[str], out_dir: Path) -> tuple[Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    report = render_report(gpus, notes)
    text_path = out_dir / "ablation_comparison.txt"
    json_path = out_dir / "ablation_comparison.json"
    csv_path = out_dir / "ablation_comparison.csv"
    text_path.write_text(report, encoding="utf-8")
    json_path.write_text(
        json.dumps({"gpus": gpus, "checks": notes}, indent=2),
        encoding="utf-8",
    )
    rows = _flat_rows(gpus)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return text_path, json_path, csv_path


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Compare tower-defense ablation folders across GPUs.")
    parser.add_argument(
        "--gpu",
        action="append",
        nargs=2,
        metavar=("NAME", "DIR"),
        help="GPU label and ablation directory. Repeat for each machine. Defaults to the RTX 4060 and H100 folders.",
    )
    parser.add_argument("--out-dir", type=Path, default=HERE, help="Directory for the report files.")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    selected = args.gpu if args.gpu else DEFAULT_GPUS
    gpus = [load_gpu(name, Path(root)) for name, root in selected]
    notes = warnings_for(gpus)
    text_path, json_path, csv_path = write_outputs(gpus, notes, args.out_dir)
    print(render_report(gpus, notes))
    print(f"wrote {text_path}")
    print(f"wrote {json_path}")
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()
