"""Per-run FPS after 10 warmup steps, then mean over runs (not over pooled steps)."""

import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from strata.demos.ablation.cases import DEMO_ORDER

ROOT = Path(__file__).resolve().parents[3] / "results" / "ablation_from_baseline"
WARMUP = 10


def _step_stats(csv_path: Path):
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    steps = []
    observed = []
    for row in rows[WARMUP:]:
        raw = row.get("simulation_step_s") or row.get("wall_step_s")
        if raw in (None, ""):
            continue
        steps.append(float(raw))
        obs = row.get("frame_total_observed_s")
        if obs not in (None, ""):
            observed.append(float(obs))
    if not steps:
        return None
    mean_s = statistics.fmean(steps)
    return {
        "n_steps": len(steps),
        "mean_step_s": mean_s,
        "fps": (1.0 / mean_s) if mean_s else None,
        "mean_observed_s": statistics.fmean(observed) if observed else None,
    }


def main():
    grouped = defaultdict(list)
    for csv_path in sorted(ROOT.rglob("*.csv")):
        demo = csv_path.parts[-4]
        variant = csv_path.parts[-3]
        if demo not in DEMO_ORDER:
            continue
        stats = _step_stats(csv_path)
        if stats is None:
            continue
        grouped[(demo, variant)].append((csv_path, stats))

    for demo in DEMO_ORDER:
        keys = sorted(key for key in grouped if key[0] == demo)
        for demo_name, variant in keys:
            runs = grouped[(demo_name, variant)]
            fps_vals = [item[1]["fps"] for item in runs if item[1]["fps"] is not None]
            step_ms = [item[1]["mean_step_s"] * 1000.0 for item in runs]
            obs = [item[1]["mean_observed_s"] for item in runs if item[1]["mean_observed_s"] is not None]
            mean_fps = statistics.fmean(fps_vals) if fps_vals else None
            extra = ""
            if len(fps_vals) > 1:
                extra = f"  run_fps=[{', '.join(f'{v:.2f}' for v in fps_vals)}]"
            print(
                f"{demo_name:22} {variant:22} runs={len(runs)} "
                f"mean_fps={mean_fps:.2f} "
                f"mean_step_ms={statistics.fmean(step_ms):.4f} "
                f"mean_observed_s={statistics.fmean(obs) if obs else None}"
                f"{extra}"
            )


if __name__ == "__main__":
    main()
