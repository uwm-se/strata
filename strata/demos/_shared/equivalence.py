"""Tolerance-based correctness checks for Strata vs handwritten compare scripts."""

from __future__ import annotations

import argparse
import math
from typing import Any, Iterable, Mapping, Sequence

from strata.demos._shared.eval_defaults import (
    CORRECTNESS_ABS_TOL,
    CORRECTNESS_INT_ABS_TOL,
    CORRECTNESS_REL_TOL,
)


def numeric_close(
    left: Any,
    right: Any,
    *,
    rel_tol: float = CORRECTNESS_REL_TOL,
    abs_tol: float = CORRECTNESS_ABS_TOL,
) -> bool:
    """Return True when two numeric values are close enough for correctness."""
    if left is None or right is None:
        return left is right
    return math.isclose(float(left), float(right), rel_tol=rel_tol, abs_tol=abs_tol)


def sequences_numeric_close(
    left: Sequence[Any],
    right: Sequence[Any],
    *,
    rel_tol: float = CORRECTNESS_REL_TOL,
    abs_tol: float = CORRECTNESS_ABS_TOL,
) -> bool:
    if len(left) != len(right):
        return False
    return all(numeric_close(a, b, rel_tol=rel_tol, abs_tol=abs_tol) for a, b in zip(left, right))


def _mismatch(dsl_value: Any, handwritten_value: Any) -> dict[str, Any]:
    row: dict[str, Any] = {"dsl": dsl_value, "handwritten": handwritten_value}
    try:
        row["delta"] = float(dsl_value) - float(handwritten_value)
    except (TypeError, ValueError):
        pass
    return row


def compare_field_groups(
    dsl_run: Mapping[str, Any],
    handwritten_run: Mapping[str, Any],
    *,
    exact: Iterable[str] = (),
    numeric: Iterable[str] = (),
    rel_tol: float = CORRECTNESS_REL_TOL,
    abs_tol: float = CORRECTNESS_ABS_TOL,
    int_abs_tol: float = CORRECTNESS_INT_ABS_TOL,
) -> dict[str, Any]:
    """Compare selected fields; numeric fields use relative/absolute tolerance."""
    mismatches: dict[str, Any] = {}
    numeric_abs_tol = max(abs_tol, int_abs_tol)

    for field in exact:
        if dsl_run[field] != handwritten_run[field]:
            mismatches[field] = _mismatch(dsl_run[field], handwritten_run[field])

    for field in numeric:
        dsl_value = dsl_run[field]
        hw_value = handwritten_run[field]
        if not numeric_close(dsl_value, hw_value, rel_tol=rel_tol, abs_tol=numeric_abs_tol):
            mismatches[field] = _mismatch(dsl_value, hw_value)

    return {
        "matches": not mismatches,
        "mismatches": mismatches,
        "tolerance": {
            "rel_tol": rel_tol,
            "abs_tol": abs_tol,
            "int_abs_tol": int_abs_tol,
        },
    }


def compare_nested_field_groups(
    dsl_run: Mapping[str, Any],
    handwritten_run: Mapping[str, Any],
    *,
    exact: Iterable[tuple[str, str]] = (),
    numeric: Iterable[tuple[str, str]] = (),
    sequences: Iterable[tuple[str, str]] = (),
    rel_tol: float = CORRECTNESS_REL_TOL,
    abs_tol: float = CORRECTNESS_ABS_TOL,
    int_abs_tol: float = CORRECTNESS_INT_ABS_TOL,
) -> dict[str, Any]:
    """Compare fields addressed as (container_key, field_name)."""
    mismatches: dict[str, Any] = {}
    numeric_abs_tol = max(abs_tol, int_abs_tol)

    for container_key, field in exact:
        dsl_value = dsl_run[container_key][field]
        hw_value = handwritten_run[container_key][field]
        if dsl_value != hw_value:
            mismatches[field] = _mismatch(dsl_value, hw_value)

    for container_key, field in numeric:
        dsl_value = dsl_run[container_key][field]
        hw_value = handwritten_run[container_key][field]
        if not numeric_close(dsl_value, hw_value, rel_tol=rel_tol, abs_tol=numeric_abs_tol):
            mismatches[field] = _mismatch(dsl_value, hw_value)

    for container_key, field in sequences:
        dsl_value = dsl_run[container_key][field]
        hw_value = handwritten_run[container_key][field]
        if not sequences_numeric_close(dsl_value, hw_value, rel_tol=rel_tol, abs_tol=numeric_abs_tol):
            mismatches[field] = {
                "dsl": dsl_value,
                "handwritten": hw_value,
                "length_dsl": len(dsl_value),
                "length_handwritten": len(hw_value),
            }

    return {
        "matches": not mismatches,
        "mismatches": mismatches,
        "tolerance": {
            "rel_tol": rel_tol,
            "abs_tol": abs_tol,
            "int_abs_tol": int_abs_tol,
        },
    }


def add_tolerance_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--rel-tol",
        type=float,
        default=CORRECTNESS_REL_TOL,
        help="Relative tolerance for numeric correctness (default: eval_defaults.CORRECTNESS_REL_TOL).",
    )
    parser.add_argument(
        "--abs-tol",
        type=float,
        default=CORRECTNESS_ABS_TOL,
        help="Absolute tolerance for numeric correctness (default: eval_defaults.CORRECTNESS_ABS_TOL).",
    )
    parser.add_argument(
        "--int-abs-tol",
        type=float,
        default=CORRECTNESS_INT_ABS_TOL,
        help="Minimum absolute tolerance for integer counts (default: eval_defaults.CORRECTNESS_INT_ABS_TOL).",
    )


def tolerance_kwargs(args: Any) -> dict[str, float]:
    return {
        "rel_tol": float(getattr(args, "rel_tol", CORRECTNESS_REL_TOL)),
        "abs_tol": float(getattr(args, "abs_tol", CORRECTNESS_ABS_TOL)),
        "int_abs_tol": float(getattr(args, "int_abs_tol", CORRECTNESS_INT_ABS_TOL)),
    }
