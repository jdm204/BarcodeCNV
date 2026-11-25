"""Clone grouping over shared-boundary segment likelihoods."""

from dataclasses import asdict, dataclass

import numpy as np

from .region_states import validate_region_filter
from .shared_boundary_result import SharedBoundaryResult
from .stages import CountsCloneGroupingResult, DualCloneGroupingResult
from .subclonal_mixture import SubclonalMixtureOptions, group_subclonal_mixture


def _integer(name, value, minimum):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True)
class CloneProfileOptions:
    """MAP partition search; conditional membership is not bootstrap stability.

    The partition prior contributes log(alpha) per clone and
    size_prior_weight * logGamma(n) for a clone of n barcodes. The default
    half-strength size reward reduces merging pressure; weight 1 recovers the
    CRP prior. More groups are permitted without specifying K, including
    singleton clones. Search is bounded, not exhaustive.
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
    root_divergence: float | None = None

    def __post_init__(self):
        eta = self.root_divergence
        if eta is not None and (
            isinstance(eta, (bool, np.bool_))
            or not isinstance(eta, (int, float, np.integer, np.floating))
            or not np.isfinite(eta)
            or not 0 <= eta <= 1
        ):
            raise ValueError("root_divergence must be a probability or None")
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
            selected[np.asarray(seg.marker_indices, dtype=int)].all()
            for seg in calls.segments.itertuples()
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
    values = evidence.log_likelihoods[:, keep]
    # A barcode with equal likelihood under every genotype supplies no
    # membership evidence. Leaving it in the partition would still change
    # the size prior for every other barcode. Compare within each region so
    # state-independent observation constants have no effect.
    informative = np.any(np.ptp(values, axis=2) > 1e-12, axis=1)
    groups = np.zeros(n, dtype=int)
    metadata = {
        "unresolved_barcodes": [
            b for b, ok in zip(evidence.barcodes, informative) if not ok
        ],
        "selected_regions": np.flatnonzero(keep).tolist(),
        "state_labels": list(evidence.state_labels),
        "state_prior": prior.tolist(),
        "input": "regional_state_log_likelihoods",
    }
    if not informative.any():
        return groups, {
            **metadata,
            "status": "no_informative_barcodes",
            "assigned_conditional_probability": [None] * n,
        }
    fitted = fit(values[informative], prior, options)
    z = fitted["z"]
    groups[informative] = z + 1
    conditional = [None] * n
    for row, barcode in enumerate(np.flatnonzero(informative)):
        conditional[barcode] = float(fitted["conditional"][row, z[row]])
    return groups, {
        **metadata,
        "status": "complete",
        "objective": float(fitted["score"]),
        "search_budget_exhausted": bool(fitted["budget_exhausted"]),
        "trace": fitted["trace"],
        "assigned_conditional_probability": conditional,
        "conditional_on": "other barcode assignments in the fitted MAP partition; not partition uncertainty",
    }


def _subclonal_mixture(calls, selected, options, *, genes=None):
    result = group_subclonal_mixture(calls, genes=genes, options=options)
    return result.grouping.groups, result.grouping.metadata


_GROUPERS = {
    "subclonal_mixture": (SubclonalMixtureOptions, _subclonal_mixture),
    "clone_profile": (CloneProfileOptions, _profile),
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
    method="subclonal_mixture",
    options=None,
    region_filter="supported",
    genes=None,
    out=None,
):
    """Group shared-boundary calls into CN-consistent clones.

    Default ``subclonal_mixture`` evaluates all nuclear segments directly with
    nuisance marginalization, a clonal/subclonal switch, and prior-free
    leave-one-out abstention. Legacy ``clone_profile`` filters segments by
    ``region_filter`` (supported differences, nonclonal, or all assessed).
    Group 0 denotes abstained or unresolved barcodes.
    """
    if not isinstance(calls, SharedBoundaryResult):
        raise TypeError("group_clones requires SharedBoundaryResult")
    options = grouping_options(method, options)
    validate_region_filter(region_filter)
    selected = calls.region_mask(region_filter=region_filter)
    if method == "subclonal_mixture":
        groups, metadata = _subclonal_mixture(calls, selected, options, genes=genes)
        metadata.update(
            method=method,
            method_options=asdict(options),
            region_filter="all",
            grouping_scope="all_nuclear_segments",
            support_kind="unavailable",
        )
    else:
        groups, metadata = _GROUPERS[method][1](calls, selected, options)
        labels = sorted(set(groups) - {0}, key=lambda g: (-sum(groups == g), g))
        mapping = {g: i + 1 for i, g in enumerate(labels)}
        groups = np.array([mapping.get(g, 0) for g in groups], dtype=int)
        metadata.update(
            method=method,
            method_options=asdict(options),
            region_filter=region_filter,
            grouping_scope="filtered_regions",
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
