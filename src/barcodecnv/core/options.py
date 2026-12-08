"""Shared validation and stage-merging helpers for frozen option dataclasses."""

from __future__ import annotations

import math
from dataclasses import replace
from numbers import Real


def require_finite_real(name: str, value) -> None:
    """Validate that ``value`` is a finite real number (excluding booleans)."""
    if (
        isinstance(value, bool)
        or type(value).__name__ == "bool_"
        or not isinstance(value, Real)
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"{name} must be a finite real number")


def require_int(name: str, value, minimum: int) -> None:
    """Validate that ``value`` is a non-boolean int >= ``minimum``."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def merge_stage_options(owner, stage_obj, stage_cls, attr_name: str, mappings):
    """Merge non-``None`` flat alias fields on ``owner`` into a nested ``stage_cls`` config."""
    defaults = stage_cls()
    if not isinstance(stage_obj, stage_cls):
        raise TypeError(f"{attr_name} must be {stage_cls.__name__}")
    updates: dict[str, object] = {}
    for entry in mappings:
        top_name, stage_name = entry[:2]
        top_val = getattr(owner, top_name)
        if top_val is None:
            continue
        stage_val = getattr(stage_obj, stage_name)
        stage_default = getattr(defaults, stage_name)
        if stage_val != stage_default and top_val != stage_val:
            raise ValueError(
                f"Conflicting {top_name!r} ({top_val!r}) and "
                f"{attr_name}.{stage_name} ({stage_val!r}); "
                "set only one or pass matching values."
            )
        if stage_val != top_val:
            updates[stage_name] = top_val
    return replace(stage_obj, **updates) if updates else stage_obj
