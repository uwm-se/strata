# Strata demos

Each demo lives in its own folder with a shared Strata benchmark layout:

| Demo | Folder | DSL | Handwritten | Benchmark | Handwritten benchmark | Compare |
|------|--------|-----|-------------|-----------|----------------------|---------|
| Particle fountain | `particle_fountain/` | `dsl.py` | `handwritten.py` | `benchmark.py` | `handwritten_benchmark.py` | `compare.py` |
| Reaction diffusion | `reaction_diffusion/` | `dsl.py` | `handwritten.py` | `benchmark.py` | `handwritten_benchmark.py` | `compare.py` |
| Traffic ring | `traffic_ring/` | `dsl.py` | `handwritten.py` | `benchmark.py` | `handwritten_benchmark.py` | `compare.py` |
| Tower defense | `tower_defense/` | `dsl.py` | `handwritten.py` | `benchmark.py` | `handwritten_benchmark.py` | `compare.py` |
| Ant colony | `ant_colony/` | `dsl.py` | `handwritten.py` | `benchmark.py` | `handwritten_benchmark.py` | `compare.py` |

Benchmark defaults (shared by each `dsl.py` and its `handwritten.py` via the same config constants):

| Demo | Key parameters |
|------|----------------|
| Particle fountain | 300k particles, 1024 emitters, gravity −9.80, vx ∈ [−6, 6], vy ∈ [18, 34], lifetime ∈ [1.6, 3.2] |
| Tower defense | 80k enemies to spawn, spawn interval 0.005, speed 0.7, HP 100, turret interval 0.01, damage 1.0, range 5 |
| Traffic ring | road 50000, density 0.85 (42500 cars), vmax 5, slow prob 0.3 |
| Reaction–diffusion | 256×256, Da 1.0, Db 0.5, feed 0.055, kill 0.062 |
| Ant colony | 256×256, 50k ants, food 60000, deposits 0.60 / 0.25, evaporation 0.985 |

## Metrics

- `simulation_fps = simulated_seconds / simulation_wall_s`
- `kernel_stage_fps = steps / sum(stage_time_s)` when profiling is enabled
- Per-step CSV: `simulation_fps = simulation_time_s / cumulative_wall_time_s`
- `total_wall_s = compile_wall_s + simulation_wall_s + final_snapshot_s + full_download_s`

## Examples

```bash
# From repo root, with PYTHONPATH including strata parent or installed package
python strata/demos/particle_fountain/dsl.py --json
python strata/demos/particle_fountain/benchmark.py --case baseline_headless --json
python strata/demos/particle_fountain/compare.py --json

python strata/demos/particle_fountain/dsl.py --backend cuda --compare-backends --json
```

Shared helpers live under `strata/demos/_shared/`.

**Evaluation CSVs (seed 13):** see [`EVALUATION.md`](EVALUATION.md) or run:

```bash
python strata/demos/run_evaluations.py --section all
```
