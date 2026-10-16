"""Leave-one-out runtime ablations on each demo's baseline workload."""

from .cases import VARIANTS, ablation_cases_for_demo

__all__ = ["VARIANTS", "ablation_cases_for_demo"]
