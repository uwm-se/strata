"""Smoke test for automatic (implicit) archetype paging."""

import argparse
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from strata import Simulation
from strata.backends import gpu_ops
from strata.demos._shared.eval_defaults import GPU_STRUCTURAL_ALLOCATION
from strata.demos.ecs_lifecycle import Health, Position, damage, promote, replicate

# Host SoA for both archetypes at the same capacity (declare_archetype).
_BYTES_PER_ROW_HOST = 20
# GPU footprint for one Position table (columns + entity_ids).
_BYTES_PER_ROW_POSITION_GPU = 12


def _resident_summary(paging, world) -> dict:
    resident = getattr(paging, "is_archetype_resident", paging.is_archetype_columns_resident)
    return {arch.signature: resident(arch) for arch in world.archetypes.values()}


def _chunk0_resident_summary(paging, world) -> dict:
    """Chunk 0 residency (for sequential-pressure; live rows may be 0 on some archetypes)."""
    out = {}
    for arch in world.archetypes.values():
        if paging is not None and paging.chunk_rows_for(arch) is not None:
            out[arch.signature] = paging.is_row_chunk_resident(arch, 0)
        else:
            out[arch.signature] = paging.is_archetype_resident(arch)
    return out


def _max_chunk_upload_bytes(world, *, chunk_rows: int) -> int:
    from strata.backends.cupy_backend.row_chunk_paging import row_bytes_for_archetype

    return max(
        int(chunk_rows) * row_bytes_for_archetype(arch, world)
        for arch in world.archetypes.values()
    )


def _apply_force_eviction_headroom(paging, world, *, chunk_rows: int) -> None:
    """Tighten headroom so ~one row-chunk fits in free VRAM; a second chunk should LRU-evict."""
    free_now, _ = gpu_ops.mem_get_info()
    chunk_bytes = _max_chunk_upload_bytes(world, chunk_rows=chunk_rows)
    paging.headroom_bytes = max(0, int(free_now) - int(chunk_bytes))
    print(
        f"force-eviction: headroom={paging.headroom_bytes} "
        f"(gpu free={free_now}, one chunk ~{chunk_bytes} bytes)"
    )


def _paging_line(stats: dict) -> str:
    return (
        f"automatic={stats.get('paging_automatic')} "
        f"budget={stats.get('paging_device_budget_bytes')} "
        f"tracked={stats.get('paging_device_bytes_tracked')} "
        f"tables_on_device={stats.get('paging_archetypes_on_device')} "
        f"row_chunks_on_device={stats.get('paging_row_chunks_on_device')} "
        f"chunk_rows={stats.get('paging_chunk_rows')} "
        f"evictions={stats.get('paging_eviction_count')} "
        f"headroom={stats.get('paging_headroom_bytes')}"
    )


def _auto_capacity(
    free_bytes: int,
    host_cap_bytes: int,
    *,
    chunk_rows: int = 262144,
    gpu_fraction: float = 0.46,
) -> int:
    """Rows per table: host budget caps SoA size; GPU only needs ~one row-chunk resident at a time."""
    cap_host = int(host_cap_bytes / _BYTES_PER_ROW_HOST)
    bytes_per_chunk = int(chunk_rows) * _BYTES_PER_ROW_POSITION_GPU
    # Two archetype tables × one chunk each is enough to stress LRU without full-table GPU upload.
    cap_pressure = int(free_bytes * gpu_fraction / max(bytes_per_chunk * 2, 1)) * int(chunk_rows)
    return max(4096, min(cap_host, cap_pressure if cap_pressure > 0 else cap_host))


def _host_bytes_estimate(capacity: int) -> int:
    return capacity * _BYTES_PER_ROW_HOST


def build_sim(*, capacity: int, headroom_bytes: int):
    sim = Simulation("paging_auto")
    sim.register(Position, Health)
    sim.configure_paging(
        enabled=True,
        automatic=True,
        headroom_bytes=headroom_bytes,
        pin_host=False,
    )
    w = sim.world()
    w.declare_archetype((Position,), capacity=capacity)
    w.declare_archetype((Position, Health), capacity=capacity)
    w.enable_gpu_archetype_mutation(
        entity_capacity=64,
        command_capacity=256,
        allocation=GPU_STRUCTURAL_ALLOCATION,
    )
    for fn in (promote, damage, replicate):
        sim.add_system(fn)
    for i in range(8):
        w.spawn(Position(x=float(i), y=0.0))
    return sim


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Verify automatic archetype paging.")
    parser.add_argument(
        "--force-eviction",
        action="store_true",
        help="Set headroom ~= gpu_free so uploads trigger LRU eviction (needs large enough tables).",
    )
    parser.add_argument(
        "--auto-pressure",
        action="store_true",
        help="Pick capacity from min(GPU VRAM, host budget).",
    )
    parser.add_argument("--headroom-bytes", type=int, default=None)
    parser.add_argument("--capacity", type=int, default=None, help="Rows per archetype table.")
    parser.add_argument(
        "--max-host-gib",
        type=float,
        default=4.0,
        help="Max host SoA for both tables combined (default 4 GiB).",
    )
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument(
        "--sequential-pressure-test",
        action="store_true",
        help="Load table 0 then table 1 so LRU must evict the first.",
    )
    args = parser.parse_args(argv)

    free_before, _ = gpu_ops.mem_get_info()
    host_cap_bytes = int(args.max_host_gib * (1024**3))
    capacity = args.capacity

    if args.sequential_pressure_test:
        args.force_eviction = True

    if args.auto_pressure or (args.force_eviction and capacity is None):
        chunk_rows = 262144
        capacity = _auto_capacity(free_before, host_cap_bytes, chunk_rows=chunk_rows)
        print(
            f"auto-pressure: capacity={capacity} rows "
            f"(~{_host_bytes_estimate(capacity) / (1024**3):.2f} GiB host SoA, "
            f"~{chunk_rows * _BYTES_PER_ROW_POSITION_GPU / (1024**2):.0f} MiB per row-chunk on GPU)"
        )

    if capacity is None:
        capacity = 4096

    if _host_bytes_estimate(capacity) > host_cap_bytes:
        capacity = max(4096, host_cap_bytes // _BYTES_PER_ROW_HOST)
        print(f"capacity reduced to {capacity} rows to respect --max-host-gib={args.max_host_gib}")

    headroom = args.headroom_bytes if args.headroom_bytes is not None else 0
    sim = build_sim(capacity=capacity, headroom_bytes=headroom)
    exe = sim.compile()
    paging = exe.world.paging

    chunk_rows = int(getattr(exe.world.paging_config, "chunk_rows", None) or 262144)
    if args.force_eviction and paging is not None:
        _apply_force_eviction_headroom(paging, exe.world, chunk_rows=chunk_rows)

    compile_stats = exe.memory_stats()
    print("after compile:", _paging_line(compile_stats))
    print("resident:", _resident_summary(paging, exe.world))

    if args.sequential_pressure_test and paging is not None:
        arch_list = sorted(exe.world.archetypes.values(), key=lambda a: a.id)
        if len(arch_list) >= 2:
            print("sequential-pressure-test:")
            ev0 = int(exe.memory_stats().get("paging_eviction_count", 0))

            def _load_chunk0(arch):
                if paging.chunk_rows_for(arch) is not None:
                    paging.ensure_row_chunk_resident(arch, 0, step=0, stream=paging.copy_stream)
                else:
                    paging.ensure_archetypes_resident([arch], step=0, stream=paging.copy_stream)

            _load_chunk0(arch_list[0])
            paging.copy_stream.synchronize()
            print(
                "  after table 0:",
                _paging_line(exe.memory_stats()),
                _chunk0_resident_summary(paging, exe.world),
            )
            _load_chunk0(arch_list[1])
            paging.copy_stream.synchronize()
            ev1 = int(exe.memory_stats().get("paging_eviction_count", 0))
            print(
                "  after table 1:",
                _paging_line(exe.memory_stats()),
                _chunk0_resident_summary(paging, exe.world),
                f"(+{ev1 - ev0} evictions)",
            )

    evictions_before = 0
    saw_partial_residency = False
    peak_tracked = 0
    stats = compile_stats
    for step in range(1, args.steps + 1):
        before = _resident_summary(paging, exe.world)
        evictions_before = int(exe.memory_stats().get("paging_eviction_count", 0))
        exe.run(1)
        after = _resident_summary(paging, exe.world)
        stats = exe.memory_stats()
        peak_tracked = max(peak_tracked, int(stats.get("paging_device_bytes_tracked", 0)))
        evictions_delta = int(stats.get("paging_eviction_count", 0)) - evictions_before
        print(f"step {step}:", _paging_line(stats), "resident:", after, f"(+{evictions_delta} evictions)")
        if sum(after.values()) < len(after):
            saw_partial_residency = True
        if before != after:
            print(f"         residency changed: {before} -> {after}")

    print()
    print("Checks:")
    print("  lazy upload at compile:", "OK" if compile_stats.get("paging_archetypes_on_device") == 0 else "FAIL")
    on_demand_ok = peak_tracked > 0 or int(stats.get("paging_eviction_count", 0)) > 0
    print("  on-demand after run:", "OK" if on_demand_ok else "FAIL")
    if args.force_eviction or args.auto_pressure:
        evict_ok = int(stats.get("paging_eviction_count", 0)) > 0
        print("  LRU evictions (counter):", "OK" if evict_ok else "not seen — try --sequential-pressure-test")
        print(
            "  partial residency at once:",
            "OK" if saw_partial_residency else "optional (batch structural may load both)",
        )
    if args.sequential_pressure_test:
        print("  peak GPU tracked during steps:", f"{peak_tracked} bytes")


if __name__ == "__main__":
    main()
