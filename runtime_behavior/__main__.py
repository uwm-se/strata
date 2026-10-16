"""Run the paging and growth behavior logs.

Examples:
  python -m runtime_behavior paging --steps 400
  python -m runtime_behavior growth --steps 400
  python -m runtime_behavior plot
"""

from __future__ import annotations

import argparse
import json


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Paging and growable-table behavior logs.")
    sub = parser.add_subparsers(dest="command", required=True)

    paging = sub.add_parser("paging", help="Log tower-defense demand paging.")
    paging.add_argument("--steps", type=int, default=400)
    paging.add_argument("--csv", type=str, default=None)
    paging.add_argument("--chunk-rows", type=int, default=2048)
    paging.add_argument("--resident-frames", type=int, default=8)
    paging.add_argument("--budget-bytes", type=int, default=None)
    paging.add_argument("--enemy-capacity", type=int, default=None)

    growth = sub.add_parser("growth", help="Log combat table growth.")
    growth.add_argument("--steps", type=int, default=400)
    growth.add_argument("--csv", type=str, default=None)
    growth.add_argument("--attacker-initial", type=int, default=None)
    growth.add_argument("--unit-initial", type=int, default=None)

    plot = sub.add_parser("plot", help="Plot logs that are already written.")
    plot.add_argument("--paging-csv", type=str, default=None)
    plot.add_argument("--growth-csv", type=str, default=None)

    both = sub.add_parser("all", help="Run both logs, then plot them.")
    both.add_argument("--steps", type=int, default=400)
    both.add_argument("--chunk-rows", type=int, default=2048)
    both.add_argument("--resident-frames", type=int, default=8)
    both.add_argument("--budget-bytes", type=int, default=None)

    args = parser.parse_args(argv)
    if args.command == "paging":
        from runtime_behavior.paging_tower_defense import DEFAULT_CSV, run

        report = run(
            args.steps,
            DEFAULT_CSV if args.csv is None else args.csv,
            chunk_rows=args.chunk_rows,
            budget_bytes=args.budget_bytes,
            resident_frames=args.resident_frames,
            enemy_capacity=args.enemy_capacity,
        )
        print(json.dumps(report, indent=2))
        return
    if args.command == "growth":
        from pathlib import Path

        from runtime_behavior.grow_combat import DEFAULT_CSV, run

        report = run(
            args.steps,
            DEFAULT_CSV if args.csv is None else Path(args.csv),
            attacker_initial=args.attacker_initial,
            unit_initial=args.unit_initial,
        )
        print(json.dumps(report, indent=2))
        return
    if args.command == "plot":
        from pathlib import Path

        from runtime_behavior.grow_combat import DEFAULT_CSV as growth_csv
        from runtime_behavior.paging_tower_defense import DEFAULT_CSV as paging_csv
        from runtime_behavior.plot import plot_growth, plot_paging

        paging_path = paging_csv if args.paging_csv is None else Path(args.paging_csv)
        growth_path = growth_csv if args.growth_csv is None else Path(args.growth_csv)
        written = []
        if paging_path.is_file():
            written.append(str(plot_paging(paging_path)))
        if growth_path.is_file():
            written.append(str(plot_growth(growth_path)))
        if not written:
            raise SystemExit(f"no logs found at {paging_path} or {growth_path}")
        print("\n".join(written))
        return
    if args.command == "all":
        from runtime_behavior.grow_combat import run as run_growth
        from runtime_behavior.paging_tower_defense import run as run_paging
        from runtime_behavior.plot import plot_growth, plot_paging

        paging_report = run_paging(
            args.steps,
            chunk_rows=args.chunk_rows,
            budget_bytes=args.budget_bytes,
            resident_frames=args.resident_frames,
        )
        growth_report = run_growth(args.steps)
        paging_png = plot_paging(paging_report["csv_path"])
        growth_png = plot_growth(growth_report["csv_path"])
        print(json.dumps({"paging": paging_report, "growth": growth_report, "plots": [str(paging_png), str(growth_png)]}, indent=2))


if __name__ == "__main__":
    main()
