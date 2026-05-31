"""Apply hard-coded evaluation defaults to demo workload configs."""

from __future__ import annotations

from dataclasses import replace

from strata.demos._shared.eval_defaults import EVAL_SEED

ALL_DEMO_NAMES = frozenset(
    {
        "particle_fountain",
        "tower_defense",
        "traffic_ring",
        "reaction_diffusion",
        "ant_colony",
    }
)

STOCHASTIC_DEMO_NAMES = frozenset({"particle_fountain", "traffic_ring", "ant_colony"})


def config_with_seed(config):
    """Return a config copy with the fixed evaluation RNG ``seed`` when supported."""
    if hasattr(config, "seed"):
        return replace(config, seed=int(EVAL_SEED))
    return config
