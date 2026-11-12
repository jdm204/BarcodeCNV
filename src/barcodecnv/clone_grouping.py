"""Interchangeable regional groupers, with method-owned inputs and settings."""

from dataclasses import asdict, dataclass

import numpy as np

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


@dataclass(frozen=True)
class GenomicProfileOptions(CloneProfileOptions):
    """Opt-in genomic CN continuity and reciprocal local expression safeguards.

    Local thresholds are exploratory. Full-data candidate selection and
    calibration remain fixed during cell-half validation.
    """

    continuity_bp: float = 30_000_000.0
    proposal_window_bp: int = 5_000_000
    local_contrasts: bool = True
    # "all" tests all called intervals, including unresolved absolute CN.
    # Selection is upstream of calling; the global region_filter is unchanged.
    local_region_filter: str = "grouping"
    local_threshold: float = 5.0
    local_overlap: float = 0.5
    local_seed: int = 41001
    local_outlier_probability: float = 0.05
    local_outlier_log_sd: float = 3.0
    shared_gene_sd: float = 1.0
    integration_step: float = 0.04
    max_local_rounds: int = 5
    max_exhaustive_barcodes: int = 12
    local_expression_tree: bool = True
    local_tree_window_genes: int = 101
    threads: int = 1

    def __post_init__(self):
        super().__post_init__()
        for name in (
            "continuity_bp",
            "local_threshold",
            "local_outlier_log_sd",
            "shared_gene_sd",
            "integration_step",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("proposal_window_bp", "max_local_rounds", "threads"):
            _integer(name, getattr(self, name), 1)
        _integer("max_exhaustive_barcodes", self.max_exhaustive_barcodes, 2)
        _integer("local_tree_window_genes", self.local_tree_window_genes, 1)
        if self.local_tree_window_genes % 2 != 1:
            raise ValueError("local_tree_window_genes must be odd")
        if not isinstance(self.local_expression_tree, bool):
            raise ValueError("local_expression_tree must be boolean")
        _integer("local_seed", self.local_seed, 0)
        if not 0 < self.local_outlier_probability < 1:
            raise ValueError("local_outlier_probability must be in (0,1)")
        if not 0 < self.local_overlap <= 1:
            raise ValueError("local_overlap must be in (0,1]")
        if not isinstance(self.local_contrasts, bool):
            raise ValueError("local_contrasts must be boolean")
        if self.local_region_filter not in ("grouping", "all"):
            raise ValueError("local_region_filter must be 'grouping' or 'all'")


def _genomic(calls, selected, options):
    from .grouping_genomic import group_genomic

    return group_genomic(calls, selected, options)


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
    fitted = fit(evidence.log_likelihoods[:, keep], prior, options)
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
    "clone_profile": (CloneProfileOptions, _profile),
    "genomic_profile": (GenomicProfileOptions, _genomic),
    "wgec_allow1bcclone": (WGECOptions, group_wgec),
}
GROUPING_METHODS = tuple(_GROUPERS)


def grouping_options(method, options=None):
    if method not in _GROUPERS:
        raise ValueError(
            f"unknown clone_method {method!r}; choose from {GROUPING_METHODS}"
        )
    cls = _GROUPERS[method][0]
    if options is None:
        options = cls()
    if not isinstance(options, cls):
        raise TypeError(f"{method} requires {cls.__name__}")
    return options


def group_clones(
    calls,
    *,
    method="clone_profile",
    options=None,
    region_filter="supported",
    out=None,
):
    """Group regional calls using an interchangeable method.

    Selection precedes calling. region_filter instead controls the post-calling
    shared-state/difference diagnostic: supported (default), nonclonal, or all.
    wgec_allow1bcclone instead uses whole-genome self-centred expression, ignoring
    event selection, HMM states and region_filter for grouping. The experimental\n    genomic_profile method uses physical-distance CN continuity and optional\n    reciprocal local expression constraints; it requires GenomicProfileOptions.\n    Regional calls
    remain available for reporting.
    No input evidence leaves barcodes unresolved. Support is unavailable unless
    a method supplies a calibrated stability assessment; MAP conditional scores
    are recorded separately as diagnostics.
    """
    if not isinstance(calls, RegionalCallResult):
        raise TypeError("group_clones requires regional calls")
    options = grouping_options(method, options)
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
    if whole_genome or method == "genomic_profile":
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
