"""Figures for the paging and growable-table logs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from runtime_behavior.grow_combat import DEFAULT_CSV as DEFAULT_GROWTH_CSV
from runtime_behavior.paging_tower_defense import DEFAULT_CSV as DEFAULT_PAGING_CSV


def plot_paging(csv_path: Path, out: Path | None = None) -> Path:
    df = pd.read_csv(csv_path)
    out = Path(out) if out is not None else Path(csv_path).with_suffix(".png")
    step = df["frame"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(step, df["enemy_resident_pages"], label="resident pages")
    if "enemy_total_pages" in df.columns:
        axes[0].plot(step, df["enemy_total_pages"], color="0.6", ls=":", label="full table pages")
    if "resident_frame_limit" in df.columns and int(df["resident_frame_limit"].max()) > 0:
        limit = int(df["resident_frame_limit"].iloc[0])
        axes[0].axhline(limit, color="tab:green", ls="--", label=f"frame limit ({limit})")
    twin = axes[0].twinx()
    twin.plot(step, df["active_enemies"], color="tab:orange", label="active enemies")
    axes[0].set_xlabel("step")
    axes[0].set_ylabel("enemy-table pages")
    twin.set_ylabel("active enemies")
    axes[0].set_title("Tower defense paging")
    lines, labels = axes[0].get_legend_handles_labels()
    lines2, labels2 = twin.get_legend_handles_labels()
    axes[0].legend(lines + lines2, labels + labels2, loc="lower right")

    axes[1].scatter(df["pages_transferred"], df["wall_step_s"], s=8, alpha=0.6)
    axes[1].set_xlabel("pages transferred this step")
    axes[1].set_ylabel("step time (s)")
    axes[1].set_title("Cost of paging")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _typical_step_s(step_s: pd.Series, jumps: pd.Series, window: int = 21) -> pd.Series:
    """Centered median of steps that did not grow the table.

    One stalled step would otherwise set the axis. Capacity increases stay
    marked by the dashed lines.
    """
    baseline = step_s.mask(jumps)
    return baseline.rolling(window, center=True, min_periods=1).median()


def _growth_panel(ax, step, count, capacity, step_s, title: str) -> None:
    count_line, = ax.plot(step, count, color="tab:blue", label="entity count")
    capacity_line, = ax.plot(step, capacity, color="tab:orange", drawstyle="steps-post", label="allocated capacity")
    jumps = capacity.diff().fillna(0) > 0
    for frame in step[jumps]:
        ax.axvline(frame, color="0.55", ls="--", lw=0.8)
    ax.set_xlabel("step")
    ax.set_ylabel("entity count")
    ax.set_title(title)
    twin = ax.twinx()
    typical = _typical_step_s(step_s, jumps)
    time_band = twin.fill_between(step, typical, color="tab:red", alpha=0.35, label="typical step time")
    twin.set_ylabel("step time (s)")
    ax.legend(
        [count_line, capacity_line, time_band],
        ["entity count", "allocated capacity", "typical step time"],
        loc="upper right",
    )


# without rolling median

# def _growth_panel(ax, step, count, capacity, step_s, title: str) -> None:
#     count_line, = ax.plot(step, count, color="tab:blue", label="entity count")
#     capacity_line, = ax.plot(step, capacity, color="tab:orange", drawstyle="steps-post", label="allocated capacity")
#     jumps = capacity.diff().fillna(0) > 0
#     for frame in step[jumps]:
#         ax.axvline(frame, color="0.55", ls="--", lw=0.8)
#     ax.set_xlabel("step")
#     ax.set_ylabel("entity count")
#     ax.set_title(title)
#     twin = ax.twinx()
#     time_band = twin.fill_between(step, step_s, color="tab:red", alpha=0.35, label="step time")
#     twin.set_ylabel("step time (s)")
#     ax.legend(
#         [count_line, capacity_line, time_band],
#         ["entity count", "allocated capacity", "step time"],
#         loc="upper right",
#     )


def plot_growth(csv_path: Path, out: Path | None = None) -> Path:
    df = pd.read_csv(csv_path)
    out = Path(out) if out is not None else Path(csv_path).with_suffix(".png")
    step = df["frame"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    _growth_panel(
        axes[0],
        step,
        df["attacker_count"],
        df["attacker_capacity"],
        df["wall_step_s"],
        "Combat attackers",
    )
    _growth_panel(
        axes[1],
        step,
        df["unit_count"],
        df["unit_capacity"],
        df["wall_step_s"],
        "Combat units",
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main(argv=None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Plot paging and growth logs.")
    parser.add_argument("--paging-csv", type=Path, default=DEFAULT_PAGING_CSV)
    parser.add_argument("--growth-csv", type=Path, default=DEFAULT_GROWTH_CSV)
    parser.add_argument("--paging-out", type=Path, default=None)
    parser.add_argument("--growth-out", type=Path, default=None)
    args = parser.parse_args(argv)
    written = []
    if args.paging_csv.is_file():
        written.append(str(plot_paging(args.paging_csv, args.paging_out)))
    if args.growth_csv.is_file():
        written.append(str(plot_growth(args.growth_csv, args.growth_out)))
    if not written:
        raise SystemExit(f"no logs found at {args.paging_csv} or {args.growth_csv}")
    print("\n".join(written))


if __name__ == "__main__":
    main()


