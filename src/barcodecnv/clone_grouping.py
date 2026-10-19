"""Interchangeable regional groupers, with method-owned inputs and settings."""

from dataclasses import asdict, dataclass
from functools import partial

import numpy as np

from .grouping_distance import group_distance
from .grouping_wgec import WGECOptions, group_wgec
from .region_states import validate_region_filter
from .stages import (
    CountsCloneGroupingResult,
    DualCloneGroupingResult,
    RegionalCallResult,
)


def _integer(name, value, minimum):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True)
class HierarchicalOptions:
    max_groups: int | None = None

    def __post_init__(self):
        if self.max_groups is not None:
            _integer("max_groups", self.max_groups, 2)


@dataclass(frozen=True)
class SpectralOptions:
    """The depth-spectral method currently has no public tuning settings."""


@dataclass(frozen=True)
class CloneProfileOptions:
    """MAP partition search; conditional membership is not bootstrap stability.

    The partition prior contributes log(alpha) per clone and
    size_prior_weight * logGamma(n) for a clone of n barcodes. The default
    half-strength size reward reduces merging pressure; weight 1 recovers the
    CRP prior. More groups are permitted without
    specifying K, including singleton clones. Search is bounded, not exhaustive.
    """

    alpha: float = 1.0
    size_prior_weight: float = 0.5
    seed: int = 7311
    restarts: int = 3
    max_passes: int = 100
    max_rounds: int = 30
    random_splits: int = 5
    tolerance: float = 1e-7
    cache_size: int = 100_000

    def __post_init__(self):
        for name in ("alpha", "tolerance"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not np.isfinite(self.size_prior_weight) or self.size_prior_weight < 0:
            raise ValueError("size_prior_weight must be finite and nonnegative")
        for name in ("seed", "restarts", "random_splits"):
            _integer(name, getattr(self, name), 0)
        for name in ("max_passes", "max_rounds", "cache_size"):
            _integer(name, getattr(self, name), 1)


def _profile(calls, selected, options):
    from .grouping_profile import fit

    evidence = calls.assess_regions()
    keep = np.array(
        [
            selected[a:z].all()
            for a, z in zip(evidence.marker_starts, evidence.marker_stops)
        ],
        dtype=bool,
    )
    n = len(evidence.barcodes)
    if not keep.any() or n == 0:
        return np.zeros(n, int), {"status": "no_selected_regions"}
    # Integrate homolog orientation, retaining distinct total-CN and LOH states.
    labels = [
        f"{max(s.h1, s.h2)}+{min(s.h1, s.h2)}"
        if calls.kind == "dual"
        else str(s.total_cn)
        for s in calls.model.states
    ]
    prior = np.array(
        [
            sum(p for label, p in zip(labels, calls.model.initial) if label == target)
            for target in evidence.state_labels
        ]
    )
    initial, _ = group_distance(
        calls, selected, HierarchicalOptions(), method="hierarchical"
    )
    fitted = fit(evidence.log_likelihoods[:, keep], prior, options, initial=initial)
    z = fitted["z"]
    # Only the assigned conditional score is exposed, so final group renumbering
    # cannot mislabel membership columns. This is deliberately NOT result.support.
    return z + 1, {
        "status": "complete",
        "objective": float(fitted["score"]),
        "search_budget_exhausted": bool(fitted["budget_exhausted"]),
        "trace": fitted["trace"],
        "selected_regions": np.flatnonzero(keep).tolist(),
        "state_labels": list(evidence.state_labels),
        "state_prior": prior.tolist(),
        "input": "regional_state_log_likelihoods",
        "assigned_conditional_probability": fitted["conditional"][
            np.arange(n), z
        ].tolist(),
        "conditional_on": "other barcode assignments in the fitted MAP partition; not partition uncertainty",
    }


# One place to register a method, its configuration type, and implementation.
_GROUPERS = {
    "hierarchical": (
        HierarchicalOptions,
        partial(group_distance, method="hierarchical"),
    ),
    "depth_spectral": (
        SpectralOptions,
        partial(group_distance, method="depth_spectral"),
    ),
    "clone_profile": (CloneProfileOptions, _profile),
    "wgec_allow1bcclone": (WGECOptions, group_wgec),
}
GROUPING_METHODS = tuple(_GROUPERS)


def grouping_options(method, options=None, *, max_groups=None):
    if method not in _GROUPERS:
        raise ValueError(
            f"unknown clone_method {method!r}; choose from {GROUPING_METHODS}"
        )
    cls = _GROUPERS[method][0]
    if max_groups is not None:
        if method != "hierarchical" or options is not None:
            raise ValueError(
                "max_groups requires hierarchical grouping without explicit options"
            )
        options = HierarchicalOptions(max_groups=max_groups)
    if options is None:
        options = cls()
    if not isinstance(options, cls):
        raise TypeError(f"{method} requires {cls.__name__}")
    return options


def group_clones(
    calls,
    *,
    method="hierarchical",
    options=None,
    region_filter="supported",
    max_groups=None,
    out=None,
):
    """Group regional calls using an interchangeable method.

    Selection precedes calling. region_filter instead controls the post-calling
    shared-state/difference diagnostic: supported (default), nonclonal, or all.
    wgec_allow1bcclone instead uses whole-genome self-centred expression, ignoring
    event selection, HMM states and region_filter for grouping. Regional calls
    remain available for reporting.
    No input evidence leaves barcodes unresolved. Support is unavailable unless
    a method supplies a calibrated stability assessment; MAP conditional scores
    are recorded separately as diagnostics.
    """
    if not isinstance(calls, RegionalCallResult):
        raise TypeError("group_clones requires regional calls")
    options = grouping_options(method, options, max_groups=max_groups)
    validate_region_filter(region_filter)
    whole_genome = method == "wgec_allow1bcclone"
    selected = (
        np.ones(len(calls.assessed), dtype=bool)
        if whole_genome
        else calls.region_mask(region_filter=region_filter)
    )
    groups, metadata = _GROUPERS[method][1](calls, selected, options)
    labels = sorted(set(groups) - {0}, key=lambda g: (-sum(groups == g), g))
    mapping = {g: i + 1 for i, g in enumerate(labels)}
    groups = np.array([mapping.get(g, 0) for g in groups], dtype=int)
    if whole_genome:
        metadata["diagnostic_group_ids"] = "internal before output renumbering"
        metadata["output_group_mapping"] = {int(k): int(v) for k, v in mapping.items()}
    metadata.update(
        method=method,
        method_options=asdict(options),
        region_filter=region_filter,
        grouping_scope="whole_genome" if whole_genome else "filtered_regions",
        selected_markers=int(selected.sum()),
        support_kind="unavailable",
    )
    cls = (
        CountsCloneGroupingResult if calls.kind == "counts" else DualCloneGroupingResult
    )
    result = cls(
        calls=calls,
        groups=groups,
        method=method,
        support=np.full(len(groups), np.nan),
        metadata=metadata,
    )
    if out is not None:
        result.save(out)
    return result
