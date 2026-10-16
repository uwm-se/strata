"""Shared defaults for reproducible evaluation runs."""

from __future__ import annotations

# Fixed evaluation constants for all demos. Not exposed on the CLI; edit here to change.
EVAL_SEED = 13
DEFAULT_SEED = EVAL_SEED

# GPU structural command queue allocator for ECS demos (atomic | warp | block).
GPU_STRUCTURAL_ALLOCATION = "block"

# Reaction–diffusion centered initial patch size (geometry, not RNG).
EVAL_SEED_SIZE = 16

# Headless GPU-resident performance case name (shared across benchmark drivers).
BASELINE_CASE = "baseline_headless"

# Repeat counts for evaluation tables.
CORRECTNESS_REPEATS = 5
PERFORMANCE_REPEATS = 5

# Correctness: Strata vs handwritten end-state (close match, not bit-exact).
CORRECTNESS_REL_TOL = 1.0e-2
CORRECTNESS_ABS_TOL = 1.0e-2
CORRECTNESS_INT_ABS_TOL = 2.0

# Relative path from repo root for all evaluation artifacts.
EVAL_RESULTS_DIR = "results/eval"
