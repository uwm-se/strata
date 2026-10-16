# Strata evaluation commands

All evaluation runs use **hard-coded defaults** from `strata/demos/_shared/eval_defaults.py`:

- **`EVAL_SEED = 13`** — particle fountain, traffic ring, ant colony (RNG)
- **`GPU_STRUCTURAL_ALLOCATION = "block"`** — GPU ECS demos (fountain, tower defense, lifecycle)
- **`EVAL_SEED_SIZE = 16`** — reaction–diffusion centered initial patch
- **Tower defense** — deterministic map (no RNG); reports still record `eval_seed` for suite metadata

There is no `--seed` or `--seed-size` CLI flag. Edit `eval_defaults.py` to change evaluation reproducibility.

## CSV behavior (important)

- **No per-step disk I/O.** Each run appends rows to an in-memory `per_frame_metrics` list during the simulation, then calls `write_trace_csv()` **once** at the end.
- **`--csv` / `--csv-dir` does not enable stage profiling** unless you also pass **`--profile-runtime`**. Without it, CSV rows contain step timing and demo-specific counts only (fair for performance).
- Add **`--profile-runtime`** when you need stage columns (`emit_kernel_s`, `spawn_kernel_s`, etc.) in the CSV.
- CSV writers keep **all rows** by default, including the first measured steps.

## Correctness tolerance

Correctness compares **close** end states, not bit-exact equality:

| Setting | Default | Meaning |
|---------|---------|---------|
| `CORRECTNESS_REL_TOL` | `1%` | Relative tolerance on numeric fields |
| `CORRECTNESS_ABS_TOL` | `0.01` | Absolute tolerance on floats |
| `CORRECTNESS_INT_ABS_TOL` | `2` | Minimum absolute tolerance on integer counts |

Only **`steps`** (and run-config metadata like `snapshot_interval`) must match exactly. Counts, means, and per-slot arrays use tolerance. Tower defense **`final_result`** (win/lose) is informational only.

Override per run: `--rel-tol 0.05 --abs-tol 0.05 --int-abs-tol 5`

## One command (recommended)

From repo root, in your **GPU conda env** (`dsl_gpu`):

```powershell
cd c:\Users\tasni\Downloads\UWM\Research\Strata
conda activate dsl_gpu
python strata/demos/run_evaluations.py --section all
```

Outputs: `results/eval/` with per-step CSV traces. Manuscript benchmark sections also save captured benchmark reports as `summary.json` beside each case's CSV traces. A small `manifest.json` records seed and repeat counts.

Run one block only:

```powershell
python strata/demos/run_evaluations.py --section correctness
python strata/demos/run_evaluations.py --section performance
python strata/demos/run_evaluations.py --section stratair
python strata/demos/run_evaluations.py --section ablation
python strata/demos/run_evaluations.py --section readback
python strata/demos/run_evaluations.py --section structural
python strata/demos/run_evaluations.py --section memory
```

Run the full manuscript comparison collection with 3 repeats, profiling, CSV,
DSL baselines, handwritten baselines, and all ablation cases:

```powershell
python strata/demos/run_manuscript_comparisons.py
```

Output layout:

```text
results/manuscript_comparisons/<demo>/dsl/
results/manuscript_comparisons/<demo>/handwritten/
results/manuscript_comparisons/<demo>/ablation/<case>/
results/manuscript_comparisons/<demo>/workload_config.json
```

Each category also has an aggregate `summary.json`; each run folder gets its own
`summary.json` beside the run CSV.

---

## Which command → which evaluation?

| Evaluation type | What it tests | Command / script |
|-----------------|---------------|------------------|
| **Correctness** | Strata vs handwritten final state (same config + seed) | `*/compare.py` or `run_evaluations.py --section correctness` |
| **Performance (Strata)** | DSL FPS, GPU-resident headless | `*/benchmark.py --case baseline_headless` or `run_evaluations.py --section performance` |
| **Performance (handwritten)** | CuPy baseline FPS | `*/handwritten*.py` or same performance section |
| **strataIR (L2 paging)** | Paging counters + IR prefetch | `paging_verify.py`, `ir_dump_all.py` or `--section stratair` |
| **Readback ablation** | Host sync / snapshot cost across all workloads | `*/benchmark.py --case non_gpu_resident` or `--section readback` |
| **Structural pressure** | ECS mutation pressure plus fixed/buffer controls | `--section structural` |
| **Memory pressure** | ECS archetype paging where applicable, buffer scale otherwise | `--section memory` |
| **Ablation** | All manuscript ablation suites | `--section ablation` |
| **Structural semantics** | ECS migrate/spawn trace | `ecs_lifecycle.py --trace` |

Tower defense uses an **8,000-step** upper bound in benchmarks and stops early when an enemy reaches the goal.

---

## Manual commands (CSV only, no JSON)

### Correctness (per-step CSV where supported)

```powershell
python strata/demos/particle_fountain/compare.py --repeat 3 --delay-window 0 --csv-dir results/eval/correctness/particle_fountain --quiet
python strata/demos/tower_defense/compare.py --repeat 3 --quiet
python strata/demos/traffic_ring/compare.py --repeat 3 --quiet
python strata/demos/ant_colony/compare.py --repeat 3 --csv-dir results/eval/correctness/ant_colony --quiet
python strata/demos/reaction_diffusion/compare.py --repeat 3 --csv-dir results/eval/correctness/reaction_diffusion --quiet
python strata/demos/ecs_lifecycle.py --steps 6 --trace
```

### Performance — Strata (`baseline_headless`, fair CSV: no `--profile-runtime`)

```powershell
python strata/demos/particle_fountain/benchmark.py --case baseline_headless --repeat 3 --csv-dir results/eval/performance/strata/particle_fountain --quiet
python strata/demos/tower_defense/benchmark.py --case baseline_headless --repeat 3 --csv-dir results/eval/performance/strata/tower_defense --quiet
python strata/demos/traffic_ring/benchmark.py --case baseline_headless --repeat 3 --csv-dir results/eval/performance/strata/traffic_ring --quiet
python strata/demos/reaction_diffusion/benchmark.py --case baseline_headless --repeat 3 --csv-dir results/eval/performance/strata/reaction_diffusion --quiet
python strata/demos/ant_colony/benchmark.py --case baseline_headless --repeat 3 --csv-dir results/eval/performance/strata/ant_colony --quiet
```

### Performance — handwritten (same config; fixed seed where applicable)

```powershell
python strata/demos/particle_fountain/handwritten_benchmark.py --case baseline_headless --repeat 3 --csv-dir results/eval/performance/handwritten/particle_fountain --quiet
python strata/demos/tower_defense/handwritten_benchmark.py --case baseline_headless --repeat 3 --csv-dir results/eval/performance/handwritten/tower_defense --quiet
python strata/demos/traffic_ring/handwritten_benchmark.py --case baseline_headless --repeat 3 --csv-dir results/eval/performance/handwritten/traffic_ring --quiet
python strata/demos/reaction_diffusion/handwritten_benchmark.py --case baseline_headless --repeat 3 --csv-dir results/eval/performance/handwritten/reaction_diffusion --quiet
python strata/demos/ant_colony/handwritten_benchmark.py --case baseline_headless --repeat 3 --csv-dir results/eval/performance/handwritten/ant_colony --quiet
```

*(Optional stage breakdown: add `--profile-runtime` to any benchmark command above.)*

### strataIR validation

```powershell
python strata/demos/paging_verify.py --steps 4 --explicit-budget --budget-bytes 2048
python strata/demos/ir_dump_all.py --out-dir results/eval/stratair/ir_dump --skip-cuda
```

### Readback ablation (all workloads)

```powershell
python strata/demos/run_evaluations.py --section readback
```

This runs `baseline_headless`, `snapshot_every_60`, `snapshot_every_1`, and `non_gpu_resident` for particle fountain, tower defense, traffic ring, reaction-diffusion, and ant colony.

Manual single-workload example:

```powershell
python strata/demos/particle_fountain/benchmark.py --case non_gpu_resident --repeat 3 --csv-dir results/eval/readback/particle_fountain/non_gpu_resident --quiet
```

### Structural pressure

```powershell
python strata/demos/run_evaluations.py --section structural
```

This runs true runtime ECS structural pressure for particle fountain and tower defense, plus fixed-entity or buffer controls for the other workloads:

| Workload | Cases |
|----------|-------|
| Particle fountain | `baseline_headless`, `high_emitters`, `high_churn` |
| Tower defense | `baseline_headless`, `tight_capacity`, `spawn_flood` |
| Traffic ring | `baseline_headless`, `near_jam` |
| Reaction-diffusion | `baseline_headless`, `high_res` |
| Ant colony | `baseline_headless`, `high_ant_count` |

### Paging / memory pressure

```powershell
python strata/demos/run_evaluations.py --section memory
```

Paging applies directly to ECS archetype tables in particle fountain, tower defense, and traffic ring. Ant colony and reaction-diffusion are buffer/grid workloads, so their memory-pressure cases scale dense buffers instead.

| Workload | Cases |
|----------|-------|
| Particle fountain | `baseline_headless`, `high_capacity`, `paging_small_chunks` |
| Tower defense | `baseline_headless`, `paging_small_chunks` |
| Traffic ring | `baseline_headless`, `near_jam`, `paging_small_chunks` |
| Reaction-diffusion | `baseline_headless`, `high_res`, `ultra_res` |
| Ant colony | `baseline_headless`, `high_ant_count`, `large_grid` |

---

## CSV types

| File | Contents |
|------|----------|
| Per-step `*.csv` | One row per simulation step: `simulation_fps`, counts, optional stage times |
| Case `summary.json` | Benchmark summary, memory counters, and paging counters where applicable |
| `manifest.json` | Seed, repeat counts, sections run (orchestrator metadata only) |

---

## Seed notes

| Demo | Eval constant | Value | Notes |
|------|---------------|-------|-------|
| Particle fountain | `EVAL_SEED` | 13 | RNG for emitters |
| Traffic ring | `EVAL_SEED` | 13 | RNG for placement / slowdown |
| Ant colony | `EVAL_SEED` | 13 | RNG for ant placement / directions |
| Tower defense | `EVAL_SEED` | 13 | Report metadata only (deterministic map) |
| Reaction–diffusion | `EVAL_SEED_SIZE` | 16 | Centered initial patch (not RNG) |

All benchmark and compare JSON reports include `"eval_seed": 13`. GPU structural demos use `allocation="block"` via `GPU_STRUCTURAL_ALLOCATION`. Change values in `strata/demos/_shared/eval_defaults.py`.
