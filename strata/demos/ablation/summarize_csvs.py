import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / "results" / "ablation_from_baseline"
FOCUS_COLS = (
    "simulation_fps",
    "step_fps",
    "wall_fps",
    "wall_step_s",
    "simulation_time_s",
    "cumulative_wall_time_s",
    "host_materialization_s",
)


def stats(vals, skip=0):
    xs = vals[skip:] if skip else vals
    if not xs:
        return None
    mean = statistics.fmean(xs)
    stdev = statistics.stdev(xs) if len(xs) > 1 else 0.0
    return {
        "n": len(xs),
        "mean": mean,
        "stdev": stdev,
        "cv_pct": (100.0 * stdev / mean) if mean else None,
        "min": min(xs),
        "max": max(xs),
        "p50": statistics.median(xs),
    }


def main():
    out = []
    for csv_path in sorted(ROOT.rglob("*.csv")):
        demo = csv_path.parts[-4]
        variant = csv_path.parts[-3]
        with csv_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            continue
        numeric = {}
        for col in rows[0].keys():
            vals = []
            ok = True
            for row in rows:
                value = row.get(col, "")
                if value is None or value == "":
                    continue
                try:
                    vals.append(float(value))
                except ValueError:
                    ok = False
                    break
            if ok and vals:
                numeric[col] = vals
        key_focus = {}
        for col in FOCUS_COLS:
            if col in numeric:
                key_focus[col] = {
                    "all_steps": stats(numeric[col], 0),
                    "skip_first_10": stats(numeric[col], 10),
                }
        col_means = {}
        for col, vals in numeric.items():
            if col == "frame":
                continue
            summary = stats(vals, 0)
            col_means[col] = {
                "mean": summary["mean"],
                "stdev": summary["stdev"],
                "cv_pct": summary["cv_pct"],
            }
        last = rows[-1]
        rec = {
            "demo": demo,
            "variant": variant,
            "n_steps": len(rows),
            "final_simulation_time_s": float(last.get("simulation_time_s") or 0),
            "final_cumulative_wall_s": float(last.get("cumulative_wall_time_s") or 0),
            "focus": key_focus,
            "column_means": col_means,
        }
        summary_path = csv_path.parents[1] / "summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            rec["run_simulation_wall_s"] = summary.get("summary", {}).get("simulation_wall_s_mean")
            rec["run_simulation_fps"] = summary.get("summary", {}).get("simulation_fps_mean")
        out.append(rec)
        fps = key_focus.get("simulation_fps", {}).get("all_steps", {})
        wall = key_focus.get("wall_step_s", {}).get("all_steps", {})
        print(
            f"{demo:22} {variant:18} steps={len(rows):5} "
            f"fps_mean={fps.get('mean')} fps_stdev={fps.get('stdev')} "
            f"wall_step_mean={wall.get('mean')} wall_total={rec['final_cumulative_wall_s']}"
        )
    dest = ROOT / "column_averages.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", dest)


if __name__ == "__main__":
    main()
