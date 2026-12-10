"""Canonical copy-number state label parsing, formatting, and predicates.

Dependency-free leaf module (stdlib + NumPy only) shared by ``prep``,
``calling``, ``grouping``, and ``plotting`` so haplotype/total-CN state
labels have a single authoritative parser and formatter across the package.
"""

from __future__ import annotations

import math

import numpy as np


def format_haplotype_label(h1: int, h2: int) -> str:
    """Canonical unordered haplotype label ``major+minor`` (e.g. ``2+1``)."""
    a, b = int(h1), int(h2)
    return f"{max(a, b)}+{min(a, b)}"


def state_label(state, *, dual: bool) -> str:
    """Canonical unordered label for a model state object."""
    return format_haplotype_label(state.h1, state.h2) if dual else str(state.total_cn)


def baseline_state_label(baseline_ploidy: int, *, dual: bool) -> str:
    """Canonical baseline state label for integer ``baseline_ploidy``."""
    p = int(baseline_ploidy)
    if dual:
        return f"{(p + 1) // 2}+{p // 2}"
    return str(p)


def parse_haplotype_pair(label) -> tuple[int, int] | None:
    """Parse an ``a+b`` haplotype state label into ``(major, minor)``, else ``None``."""
    if label is None:
        return None
    if isinstance(label, (float, np.floating)) and math.isnan(float(label)):
        return None
    text = str(label).strip()
    if "+" not in text:
        return None
    parts = text.split("+")
    if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
        return None
    a, b = int(parts[0]), int(parts[1])
    return (max(a, b), min(a, b))


def minor_allele_fraction(label) -> float | None:
    """Return minor allele fraction ``min(a, b) / (a + b)`` for an ``a+b`` label."""
    pair = parse_haplotype_pair(label)
    if pair is None:
        return None
    major, minor = pair
    total = major + minor
    return 0.5 if total == 0 else minor / total


def is_loh_label(label) -> bool:
    """True for allelic LOH states ``a+0`` with ``a > 0`` (excludes ``0+0``)."""
    pair = parse_haplotype_pair(label)
    if pair is None:
        return False
    major, minor = pair
    return major > 0 and minor == 0


def parse_cn_state(
    label,
    *,
    baseline_ploidy: int = 2,
    is_dual: bool = True,
    loh_min_cn: int = 2,
) -> tuple[int | None, bool]:
    """Parse any CN state label (``a+b``, integer/float, or symbolic) into ``(total_cn, is_loh)``.

    ``loh_min_cn=2`` (default) flags neutral/amplified LOH (e.g. ``2+0``, ``3+0``,
    ``cn-loh``) for visual LOH hatching without hatching hemizygous ``1+0`` losses;
    pass ``loh_min_cn=1`` to include hemizygous ``1+0`` LOH as well.
    """
    if label is None:
        return None, False
    if isinstance(label, (float, np.floating)) and math.isnan(float(label)):
        return None, False
    text = str(label).strip()
    low = text.lower()
    if not text or low in ("nan", "none", "<na>"):
        return None, False
    symbolic = {
        "loss": max(0, int(baseline_ploidy) - 1),
        "neutral": int(baseline_ploidy),
        "diploid": 2,
        "gain": int(baseline_ploidy) + 1,
        "amp": int(baseline_ploidy) * 3,
        "cn-loh": int(baseline_ploidy),
    }
    if low in symbolic:
        return symbolic[low], (low == "cn-loh")
    pair = parse_haplotype_pair(text)
    if pair is not None:
        major, minor = pair
        total = major + minor
        is_loh = bool(is_dual and minor == 0 and total >= loh_min_cn and major > 0)
        return total, is_loh
    try:
        val = float(text)
        if not math.isfinite(val):
            return None, False
        return int(val), False
    except ValueError:
        return None, False


def state_configuration_groups(model, dual: bool):
    """Group model states by unordered ``a+b`` or total-CN label."""
    keys = [
        (max(s.h1, s.h2), min(s.h1, s.h2)) if dual else (s.total_cn,)
        for s in model.states
    ]
    unique = list(dict.fromkeys(keys))
    labels = tuple("+".join(map(str, k)) for k in unique)
    indices = [np.flatnonzero([k == v for k in keys]) for v in unique]
    return labels, indices


def parse_total_cn(label, *, baseline_ploidy: int = 2) -> int:
    """Strictly parse a CN state label into integer total CN (raises ValueError if invalid)."""
    total, _ = parse_cn_state(label, baseline_ploidy=baseline_ploidy)
    if total is None:
        raise ValueError(f"cannot parse total copy number from {label!r}")
    return total
