# StrataIR: An Intermediate Representation for GPU-Resident, Archetype-Based Entity Component System Simulation

StrataIR is an intermidiate representation for GPU-accelerated Archetype-based Entity Component System (ECS) for large-scale simulations. It lets simulation authors write a constrained Python DSL with decorators such as `@component`, `@resource`, and `@system`, then lowers those systems into CUDA kernels.

It aims at simulations with tens of thousands to hundreds of thousands of entities, where data should stay resident on the GPU across steps and where ECS-style structural changes, table growth, paging, and compaction are part of the runtime model.

## Highlights

- Python-native ECS DSL using dataclass-like components and resources.
- AST-based compiler pipeline from Python systems to ECS semantics, CUDA IR, and CUDA source.
- Archetype tables for GPU-friendly memory access.
- Staged execution schedule.
- Dense buffers for non-ECS data such as grids, occupancy arrays, counters, and traces.
- GPU structural mutation support for spawning, destroying, adding, and removing components from kernels.
- Dynamic table growth, paging, and table compaction policies.

## Architecture

### StrataIR

```text
Python @system function
        |
        v
SystemIR
  - source AST
  - query metadata
  - component/resource/buffer params
  - read/write sets
        |
        v
Strata ECS IR
  - high-level opcodes such as store, binop, atomic.add, emit.spawn
        |
        v
Strata CUDA IR
  - kernel-level CUDA representation
        |
        v
CUDA source
```

### Execution Model

| Concept | Description |
| --- | --- |
| `Simulation` | Top-level builder that registers types, accepts systems, owns the world, and compiles an executable. |
| `World` | Runtime data container for archetypes, resources, named buffers, grids, structural state, paging, and compaction config. |
| Archetype | Table of entities with an identical component signature. Component fields are stored as SoA columns. |
| Component | User-defined data record declared with `@component`. Supported scalar annotations are currently `f32`, `i32`, and `u8`. |
| Resource | Singleton data record declared with `@resource` and accessed by systems as a parameter. |
| Buffer | Named dense array declared with `buffer("name", type, ndim=...)` and populated through `world.create_buffer(...)`. |
| System | Decorated Python function compiled to a device kernel. Systems must declare a `group=` or compatible `stage=`. |
| Query | Entity-row systems match archetypes with `all(...)`, `exact(...)`|
| Structural ops |`spawn_entity`, `destroy_entity`, `add_component`, and `remove_component` queue commands that are applied at synchronization point. |

## Installation

### Requirements

- Python 3.10+
- CUDA 12.x
- NVIDIA GPU

### Install Dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r strata/requirements.txt
```

## Demos and Evaluation Scripts

Demos in `strata/demos/`. Each primary demo has a DSL implementation, and a handwritten reference.

| Demo | Description |
| --- | --- |
| `particle_fountain/` | Particle emitter workload that stresses GPU structural spawn/destroy. |
| `tower_defense/` | Tower-defense style simulation with enemies, towers, bullets, targeting, and slot management. |
| `traffic_ring/` | Nagel-Schreckenberg style ring-road traffic model. |
| `reaction_diffusion/` | Dense grid reaction-diffusion solver using buffers and ecs indexing. |
| `ant_colony/` | Ant movement and pheromone-field simulation using dense buffers and atomics. |

Example commands from the repository root:

```bash
python strata/demos/particle_fountain/benchmark.py --case baseline_headless --repeat 1 --profile-runtime --csv-dir results/strata/particle_fountain
python strata/demos/particle_fountain/handwritten_benchmark.py --case baseline_headless --repeat 1 --profile-runtime --csv-dir results/handwritten/particle_fountain


python strata/demos/tower_defense/benchmark.py --case baseline_headless --repeat 1 --profile-runtime --csv-dir results/strata/tower_defense
python strata/demos/tower_defense/handwritten_benchmark.py --case baseline_headless --repeat 1 --profile-runtime --csv-dir results/handwritten/tower_defense


python strata/demos/traffic_ring/benchmark.py --case baseline_headless --repeat 1 --profile-runtime --csv-dir results/strata/traffic_ring
python strata/demos/traffic_ring/handwritten_benchmark.py --case baseline_headless --repeat 1 --profile-runtime --csv-dir results/handwritten/traffic_ring


python strata/demos/ant_colony/benchmark.py --case baseline_headless --repeat 1 --profile-runtime --csv-dir results/strata/ant_colony/
python strata/demos/ant_colony/handwritten_benchmark.py --case baseline_headless --repeat 1 --profile-runtime --csv-dir results/handwritten/ant_colony


python strata/demos/reaction_diffusion/benchmark.py --case baseline_headless --repeat 1 --profile-runtime --csv-dir results/strata/reaction_diffusion
python strata/demos/reaction_diffusion/handwritten_benchmark.py --case baseline_headless --repeat 1 --profile-runtime --csv-dir results/handwritten/reaction_diffusion

```

## Repository Layout

```text
.
|-- strata/
|   |-- __init__.py                 # Public API re-exports
|   |-- sim.py                      # Simulation builder and compile entry point
|   |-- requirements.txt            # Runtime/test dependencies
|   |-- frontend/                   # User-facing DSL decorators, types, queries, intrinsics
|   |-- ecs/                        # World, archetypes, components, entity index, paging config
|   |-- core/                       # Column and compaction primitives
|   |-- ir/                         # SystemIR, Strata IL, CUDA IL, planners, serializers
|   |-- backends/                   # GPU backend abstraction and CuPy/cuda-python execution
|   |-- demos/                      # Simulation demos, benchmarks, comparisons, evaluation scripts
```

