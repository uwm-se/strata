"""Ablation variants on each demo's workload.

`baseline_headless` is the original performance-table config (fixed resident
tables; paging/grow/compaction off unless a demo already enables paging).

Category cases are additive from that baseline: exactly one mechanism is turned
on (`plus_paging`, `plus_grow`, `plus_compaction`). GPU residency is already on
in baseline, so that category is `minus_residency`. `full` is the all-on stack
and is not the comparison parent for plus/minus cases.

Grow starts the table at max/4 (at least 2048 rows) so growth can fire; other
cases preallocate max. `plus_compaction` runs every 10 steps. `plus_compaction_needed`
checks every step and compacts only when live < capacity. Grow/compaction are
omitted on fixed-population / buffer-grid demos.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from strata.demos._shared.eval_defaults import EVAL_SEED
from strata.demos.ant_colony.dsl import AntColonyConfig
from strata.demos.particle_fountain.dsl import DEFAULT_DT, ParticleFountainConfig
from strata.demos.reaction_diffusion.dsl import ReactionDiffusionConfig
from strata.demos.tower_defense import dsl as td
from strata.demos.tower_defense.benchmark import CASE_CONFIGS as TD_CASES
from strata.demos.traffic_ring.dsl import TrafficRingConfig

# Same objects as each demo's `baseline_headless` case.
FOUNTAIN_BASE = ParticleFountainConfig(delay_window=0.0, emitter_interval=DEFAULT_DT * 4.0)
TRAFFIC_BASE = TrafficRingConfig()
ANT_BASE = AntColonyConfig()
RD_BASE = ReactionDiffusionConfig()

COMPACTION_EVERY_N_STEPS = 10
COMPACTION_NEEDED_EVERY_N_STEPS = 1
GROW_INITIAL_DIVISOR = 4
GROW_INITIAL_FLOOR = 2048
# The tower-defense enemy table is 100000 rows, but the ablation keeps one
# spawn command per step, so only a few hundred enemies are live. The demo
# default chunk (262144) is larger than the table, so paging never starts.
# A 2048-row chunk still holds the whole live prefix and is never evicted.
# 64-row chunks with one resident frame make that prefix span several pages:
# a kernel uploads the page it needs and evicts the one that does not fit.
TOWER_PAGING_CHUNK_ROWS = 64
TOWER_PAGING_RESIDENT_FRAMES = 1

VARIANTS = (
    "baseline_headless",
    "full",
    "plus_grow",
    "plus_compaction",
    "plus_compaction_needed",
    "minus_residency",
    "plus_paging",
)

DEMO_ORDER = (
    "tower_defense",
    "traffic_ring",
    "ant_colony",
    "reaction_diffusion",
    "particle_fountain",
)


@dataclass(frozen=True)
class AblationSpec:
    variant: str
    demo: str
    description: str
    skipped: bool = False
    skip_reason: str = ""
    paging_enabled: bool = False
    storage_grow_enabled: bool = False
    compaction_every_n_steps: int = 0
    compaction_if_holes: bool = False
    force_host_roundtrip: bool = False
    residency_mode: str = "gpu_resident"
    fountain_config: object | None = None
    traffic_config: object | None = None
    ant_config: object | None = None
    rd_config: object | None = None
    tower_kwargs: dict | None = None


def _grow_initial(max_capacity: int, floor: int) -> int:
    return max(int(floor), int(GROW_INITIAL_FLOOR), max(1, int(max_capacity) // GROW_INITIAL_DIVISOR))


def _grow_initial_particles(max_particles: int) -> int:
    return _grow_initial(max_particles, int(FOUNTAIN_BASE.emitter_count))


def _policy(variant: str) -> tuple[bool, bool, int, bool, bool]:
    """Paging, grow, compact N, compact-if-holes, GPU residency."""
    if variant == "baseline_headless":
        return False, False, 0, False, True
    if variant == "full":
        return True, True, COMPACTION_EVERY_N_STEPS, False, True
    if variant == "plus_paging":
        return True, False, 0, False, True
    if variant == "plus_grow":
        return False, True, 0, False, True
    if variant == "plus_compaction":
        return False, False, COMPACTION_EVERY_N_STEPS, False, True
    if variant == "plus_compaction_needed":
        return False, False, COMPACTION_NEEDED_EVERY_N_STEPS, True, True
    if variant == "minus_residency":
        return False, False, 0, False, False
    raise ValueError(f"Unknown variant: {variant}")


def _fountain_workload():
    config = replace(FOUNTAIN_BASE, seed=int(EVAL_SEED))
    max_particles = int(config.particle_count)
    return config, max_particles, _grow_initial_particles(max_particles)


def _tower_workload():
    base = TD_CASES["baseline_headless"]
    max_enemies = int(base["enemy_capacity"])
    grow_initial = _grow_initial(max_enemies, 4096)
    return base, max_enemies, grow_initial


def fountain_spec(variant: str) -> AblationSpec:
    workload, max_particles, grow_initial = _fountain_workload()
    paging, grow, compact, compact_holes, resident = _policy(variant)
    initial_particles = grow_initial if grow else max_particles
    config = replace(
        workload,
        paging_enabled=paging,
        storage_grow_enabled=grow,
        particle_count=initial_particles,
        particle_max_capacity=max_particles,
        storage_growth_factor=2.0,
        compaction_every_n_steps=compact,
        compaction_if_holes=compact_holes,
        snapshot_every=0,
    )
    return AblationSpec(
        variant=variant,
        demo="particle_fountain",
        description=_describe(variant, "particle fountain archetype table"),
        paging_enabled=paging,
        storage_grow_enabled=grow,
        compaction_every_n_steps=compact,
        compaction_if_holes=compact_holes,
        force_host_roundtrip=not resident,
        residency_mode="gpu_resident" if resident else "per_step_host_synchronization",
        fountain_config=config,
    )


def tower_spec(variant: str) -> AblationSpec:
    base, max_enemies, grow_initial = _tower_workload()
    paging, grow, compact, compact_holes, resident = _policy(variant)
    initial_enemies = grow_initial if grow else max_enemies
    # Paging transfers only when the chunk is smaller than the table and the
    # resident-frame cap is smaller than the live chunk count.
    chunk_rows = TOWER_PAGING_CHUNK_ROWS if paging else int(base.get("paging_chunk_rows", 262144))
    if paging and int(chunk_rows) >= int(max_enemies):
        raise ValueError("tower paging chunk_rows must be smaller than enemy capacity")
    kwargs = {
        "enemy_capacity": max_enemies,
        "total_enemies": int(base.get("total_enemies", td.TOTAL_ENEMIES)),
        "enemy_initial_capacity": initial_enemies,
        "paging_enabled": paging,
        "paging_automatic": True,
        "paging_chunk_rows": int(chunk_rows),
        "paging_resident_frames": TOWER_PAGING_RESIDENT_FRAMES if paging else None,
        "compaction_every_n_steps": compact,
        "compaction_if_holes": compact_holes,
        "storage_grow_enabled": grow,
        "attack_mode": base.get("attack_mode", "path_index"),
        "tower_bullet_storage": base.get("tower_bullet_storage", "buffer"),
        "stop_on_goal": bool(base.get("stop_on_goal", False)),
        "disable_goal_game_over": bool(base.get("disable_goal_game_over", False)),
    }
    return AblationSpec(
        variant=variant,
        demo="tower_defense",
        paging_enabled=paging,
        storage_grow_enabled=grow,
        compaction_every_n_steps=compact,
        compaction_if_holes=compact_holes,
        force_host_roundtrip=not resident,
        residency_mode="gpu_resident" if resident else "per_step_host_synchronization",
        tower_kwargs=kwargs,
        description=(
            f"{_describe(variant, 'tower-defense enemy table')} "
            f"Paging uses {int(chunk_rows)}-row chunks with "
            f"{TOWER_PAGING_RESIDENT_FRAMES} resident frames."
            if paging
            else _describe(variant, "tower-defense enemy table")
        ),
    )


def traffic_spec(variant: str) -> AblationSpec:
    if variant in {"plus_grow", "plus_compaction", "plus_compaction_needed"}:
        return AblationSpec(
            variant=variant,
            demo="traffic_ring",
            description=f"{variant} is not applicable: cars are a fixed population on a ring.",
            skipped=True,
            skip_reason="Traffic ring does not grow tables or destroy entities, so there is nothing to grow or compact.",
        )
    paging, _grow, _compact, _holes, resident = _policy(variant)
    if variant == "baseline_headless":
        paging = bool(TRAFFIC_BASE.paging_enabled)
    elif variant == "plus_paging" and TRAFFIC_BASE.paging_enabled:
        return AblationSpec(
            variant=variant,
            demo="traffic_ring",
            description="plus_paging is not applicable: traffic baseline already enables paging.",
            skipped=True,
            skip_reason="Traffic ring performance-table config already has paging on.",
        )
    elif variant == "full":
        paging = True
    config = replace(TRAFFIC_BASE, seed=int(EVAL_SEED), paging_enabled=paging)
    return AblationSpec(
        variant=variant,
        demo="traffic_ring",
        description=_describe(variant, "traffic-ring car table"),
        paging_enabled=paging,
        force_host_roundtrip=not resident,
        residency_mode="gpu_resident" if resident else "per_step_host_synchronization",
        traffic_config=config,
    )


def _buffer_demo_spec(demo: str, variant: str, config) -> AblationSpec:
    if variant in {"plus_paging", "plus_grow", "plus_compaction", "plus_compaction_needed"}:
        return AblationSpec(
            variant=variant,
            demo=demo,
            description=f"{variant} is not applicable: this demo stores state in dense buffers, not growable/paged archetype occupancy.",
            skipped=True,
            skip_reason="Buffer/grid workload has no holes to compact and no paging/grow path on the demo config.",
        )
    _paging, _grow, _compact, _holes, resident = _policy(variant)
    return AblationSpec(
        variant=variant,
        demo=demo,
        description=_describe(variant, f"{demo.replace('_', ' ')} buffers"),
        force_host_roundtrip=not resident,
        residency_mode="gpu_resident" if resident else "per_step_host_synchronization",
        ant_config=config if demo == "ant_colony" else None,
        rd_config=config if demo == "reaction_diffusion" else None,
    )


def ant_spec(variant: str) -> AblationSpec:
    return _buffer_demo_spec("ant_colony", variant, replace(ANT_BASE, seed=int(EVAL_SEED)))


def rd_spec(variant: str) -> AblationSpec:
    return _buffer_demo_spec("reaction_diffusion", variant, RD_BASE)


def _describe(variant: str, subject: str) -> str:
    labels = {
        "baseline_headless": f"Original performance-table config for {subject} (demo defaults).",
        "full": f"All mechanisms on; {subject}; same demo workload.",
        "plus_paging": f"Baseline plus paging; {subject} otherwise unchanged.",
        "plus_grow": f"Baseline plus table growth from cap/{GROW_INITIAL_DIVISOR} (min {GROW_INITIAL_FLOOR}); {subject} otherwise unchanged.",
        "plus_compaction": f"Baseline plus compaction every {COMPACTION_EVERY_N_STEPS} steps; {subject} otherwise unchanged.",
        "plus_compaction_needed": f"Baseline plus compaction when tables have holes (checked every step); {subject} otherwise unchanged.",
        "minus_residency": f"Baseline with host sync and re-upload every step.",
    }
    return labels[variant]


_BUILDERS = {
    "particle_fountain": fountain_spec,
    "tower_defense": tower_spec,
    "traffic_ring": traffic_spec,
    "ant_colony": ant_spec,
    "reaction_diffusion": rd_spec,
}


def ablation_cases_for_demo(demo: str) -> list[AblationSpec]:
    if demo not in _BUILDERS:
        raise ValueError(f"Unknown demo: {demo}")
    return [_BUILDERS[demo](variant) for variant in VARIANTS]


def all_specs(demos=None) -> list[AblationSpec]:
    selected = DEMO_ORDER if demos is None else demos
    specs = []
    for demo in selected:
        specs.extend(ablation_cases_for_demo(demo))
    return specs
