"""Shared validation and explicit-field tracking helpers for frozen option dataclasses."""

from __future__ import annotations

import functools
import inspect
import math
from dataclasses import MISSING, Field, fields, replace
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


def _differs_from_default(field: Field, value) -> bool:
    if field.default is not MISSING:
        default = field.default
    elif field.default_factory is not MISSING:
        default = field.default_factory()
    else:
        return True
    if isinstance(value, bool) != isinstance(default, bool):
        return True
    return bool(value != default)


def track_explicit_fields(cls):
    """Decorate a frozen dataclass to record which init arguments were explicitly passed."""
    init_fields = tuple(f for f in fields(cls) if f.init)
    field_names = tuple(f.name for f in init_fields)
    field_set = frozenset(field_names)
    orig_init = cls.__init__
    sig = inspect.signature(orig_init)

    @functools.wraps(orig_init)
    def __init__(self, *args, **kwargs):
        if "_explicit_fields" not in self.__dict__:
            passed = frozenset(field_names[: len(args)]) | (
                frozenset(kwargs) & field_set
            )
            if len(passed) < len(init_fields):
                explicit = passed
            else:
                bound = dict(zip(field_names, args)) | kwargs
                explicit = frozenset(
                    f.name
                    for f in init_fields
                    if _differs_from_default(f, bound[f.name])
                )
            object.__setattr__(self, "_explicit_fields", explicit)
        orig_init(self, *args, **kwargs)

    __init__.__signature__ = sig

    def __replace__(self, /, **changes):
        for f in fields(cls):
            if not f.init and f.name in changes:
                raise TypeError(
                    f"field {f.name} is declared with init=False, "
                    "it cannot be specified with replace()"
                )
        base_explicit = getattr(self, "_explicit_fields", frozenset())
        new_explicit = base_explicit | (frozenset(changes) & field_set)
        merged = {
            f.name: changes[f.name] if f.name in changes else getattr(self, f.name)
            for f in init_fields
        }
        for key, value in changes.items():
            if key not in field_set:
                merged[key] = value
        obj = cls.__new__(cls)
        object.__setattr__(obj, "_explicit_fields", new_explicit)
        cls.__init__(obj, **merged)
        return obj

    cls.__init__ = __init__
    cls.__replace__ = __replace__
    return cls


def merge_stage_options(owner, stage_obj, stage_cls, attr_name: str, mappings):
    """Merge flat fields on ``owner`` into a nested ``stage_cls`` config."""
    defaults = stage_cls()
    if not isinstance(stage_obj, stage_cls):
        raise TypeError(f"{attr_name} must be {stage_cls.__name__}")
    owner_explicit = getattr(owner, "_explicit_fields", None)
    stage_explicit_set = getattr(stage_obj, "_explicit_fields", None)
    updates: dict[str, object] = {}
    for entry in mappings:
        if len(entry) == 2:
            top_name, stage_name = entry
            top_default = getattr(defaults, stage_name)
        else:
            top_name, stage_name, top_default = entry
        top_val = getattr(owner, top_name)
        stage_val = getattr(stage_obj, stage_name)
        top_explicit = (
            (top_name in owner_explicit)
            if owner_explicit is not None
            else (top_val != top_default)
        )
        stage_explicit = (
            (stage_name in stage_explicit_set)
            if stage_explicit_set is not None
            else (stage_val != getattr(defaults, stage_name))
        )
        if top_explicit and stage_explicit and top_val != stage_val:
            raise ValueError(
                f"Conflicting {top_name!r} ({top_val!r}) and "
                f"{attr_name}.{stage_name} ({stage_val!r}); "
                "set only one or pass matching values."
            )
        if top_explicit and not stage_explicit:
            updates[stage_name] = top_val
    return replace(stage_obj, **updates) if updates else stage_obj
