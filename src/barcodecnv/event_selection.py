"""Optional event selectors that preserve their source assessment."""

from dataclasses import asdict, dataclass

import numpy as np

from .event_evidence import EventEvidenceResult
from .selection_mixture import select_mixture


@dataclass(frozen=True)
class MetricMixtureOptions:
    """Feature choice is explicit: auto uses dual metrics when available."""

    features: str = "auto"
    max_components: int = 3
    starts: int = 10
    seed: int = 0
    max_iterations: int = 200

    def __post_init__(self):
        if self.features not in ("auto", "expression", "expression_shuffle", "dual"):
            raise ValueError("unknown metric mixture features")
        for name in ("max_components", "starts", "seed", "max_iterations"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < (0 if name == "seed" else 1)
            ):
                raise ValueError(f"invalid {name}")


@dataclass(frozen=True)
class HFSelectionOptions:
    min_score: float = 10.0
    min_spatial_cosine: float = 0.2
    single_bin_multiplier: float = 2.0
    sparse_multiplier: float = 2.0
    min_effective_barcodes: float = 2.0

    def __post_init__(self):
        for name in (
            "min_score",
            "single_bin_multiplier",
            "sparse_multiplier",
            "min_effective_barcodes",
        ):
            v = getattr(self, name)
            if not np.isfinite(v) or v <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if (
            not np.isfinite(self.min_spatial_cosine)
            or not -1 <= self.min_spatial_cosine <= 1
        ):
            raise ValueError("min_spatial_cosine must be between -1 and 1")


@dataclass(frozen=True)
class DualRouteSelectionOptions:
    """Require robust expression support, then add independent HF-only hits."""

    mixture: MetricMixtureOptions = MetricMixtureOptions(features="expression_shuffle")
    hf: HFSelectionOptions = HFSelectionOptions()

    def __post_init__(self):
        if not isinstance(self.mixture, MetricMixtureOptions) or not isinstance(
            self.hf, HFSelectionOptions
        ):
            raise TypeError(
                "dual route requires MetricMixtureOptions and HFSelectionOptions"
            )


@dataclass(frozen=True)
class EventFilterOptions:
    """Experimental event-local gates; no candidate-population fitting.

    Expression scores must strictly exceed min_expression_score in both
    directions, with defined non-negative top-two-gene retention and at least
    min_top3_retention after removing the top three genes. The provisional
    retention threshold is configurable. HF rescue is independent.
    """

    min_expression_score: float = 0.0
    min_top3_retention: float = 0.25
    include_hf: bool = True
    hf: HFSelectionOptions = HFSelectionOptions()

    def __post_init__(self):
        for name in ("min_expression_score", "min_top3_retention"):
            value = getattr(self, name)
            if isinstance(value, bool) or not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if not isinstance(self.include_hf, bool):
            raise TypeError("include_hf must be boolean")
        if not isinstance(self.hf, HFSelectionOptions):
            raise TypeError("hf must be HFSelectionOptions")


def _event_filters(d, options, kind):
    hf_ids = (
        _hf(d, options.hf, kind)[0] if kind == "dual" and options.include_hf else set()
    )
    ids, decisions = set(), {}
    for region_id, row in d.iterrows():
        criteria = {}
        for column, threshold, inclusive in [
            ("expression_ab", options.min_expression_score, False),
            ("expression_ba", options.min_expression_score, False),
            ("expression_remove_top2_retention", 0.0, True),
            ("expression_remove_top3_retention", options.min_top3_retention, True),
        ]:
            value = row.get(column, np.nan)
            finite = bool(np.isfinite(value))
            passed = finite and (value >= threshold if inclusive else value > threshold)
            criteria[column] = dict(
                status="pass" if passed else ("fail" if finite else "unassessable"),
                value=float(value) if finite else None,
                threshold=float(threshold),
                operator=">=" if inclusive else ">",
            )
        expression = all(v["status"] == "pass" for v in criteria.values())
        hf = region_id in hf_ids
        if expression or hf:
            ids.add(region_id)
        decisions[region_id] = dict(
            criteria=criteria,
            expression_pass=expression,
            hf_pass=hf,
            selected=expression or hf,
            expression_reasons=[
                f"{k}:{v['status']}"
                for k, v in criteria.items()
                if v["status"] != "pass"
            ],
            hf_status="pass"
            if hf
            else (
                "fail"
                if kind == "dual" and options.include_hf
                else "unavailable_or_disabled"
            ),
        )
    return ids, {
        "status": "experimental",
        "decisions": decisions,
        "hf_selected": sorted(hf_ids),
    }


def _hf(d, options, kind):
    if kind != "dual":
        raise ValueError("hf_only selection requires dual evidence")
    replicated = (d.hf_bins == 1) | ((d.hf_bins > 1) & (d.hf_shuffle_drop_q05 > 0))
    penalty = np.where(d.hf_bins == 1, options.single_bin_multiplier, 1.0) * np.where(
        d.hf_effective_barcodes < options.min_effective_barcodes,
        options.sparse_multiplier,
        1.0,
    )
    selected = (
        np.isfinite(d.hf_score)
        & np.isfinite(d.hf_spatial_cosine)
        & np.isfinite(d.hf_effective_barcodes)
        & (d.hf_score >= options.min_score * penalty)
        & (d.hf_spatial_cosine >= options.min_spatial_cosine)
        & replicated
    )
    return set(d.index[selected]), {"status": "complete"}


def _expression(d, options, kind):
    # Fit the same candidate pool before applying the robustness requirement:
    # rejected events must not change the mixture fitted to all other events.
    ids, mixture = select_mixture(d, options, kind)
    column = "expression_remove_top2_retention"
    rejected = {}
    for region_id in sorted(ids):
        value = d.loc[region_id, column] if column in d else np.nan
        if not np.isfinite(value):
            rejected[region_id] = "undefined_two_gene_retention"
        elif value < 0:
            rejected[region_id] = "negative_two_gene_retention"
    return ids - set(rejected), {
        **mixture,
        "selected_before_robustness": sorted(ids),
        "two_gene_requirement": "finite retention >= 0 in both held-out directions (minimum reported)",
        "robustness_rejected": rejected,
        "retention_metric_available": column in d,
    }


def _combined(d, options, kind):
    ids, mixture = _expression(d, options.mixture, kind)
    hf_ids, hf = (
        _hf(d, options.hf, kind)
        if kind == "dual"
        else (set(), {"status": "unavailable_in_counts"})
    )
    return ids | hf_ids, {
        "mixture": mixture,
        "hf": hf,
        "mixture_selected": sorted(ids),
        "hf_selected": sorted(hf_ids),
    }


_SELECTORS = {
    "all": (type(None), None),
    "event_filters": (EventFilterOptions, _event_filters),
    "metric_mixture": (MetricMixtureOptions, _expression),
    "expression_plus_hf": (DualRouteSelectionOptions, _combined),
    "hf_only": (HFSelectionOptions, _hf),
}
SELECTION_METHODS = tuple(_SELECTORS)


def selection_options(method, options=None):
    if method not in _SELECTORS:
        raise ValueError(
            f"unknown selection method {method!r}; choose from {SELECTION_METHODS}"
        )
    cls = _SELECTORS[method][0]
    if options is None:
        options = cls()
    if not isinstance(options, cls):
        raise TypeError(f"{method} requires {cls.__name__}")
    return options


def select_events(assessment, *, method="all", options=None, out=None):
    """Return a typed selection retaining assessment, decisions and configuration.

    event_filters evaluates every candidate independently, including overlapping
    extents; no population-dependent family prefilter is applied.
    Mixture selectors use one representative per extent family. All deliberately
    retains every candidate. expression_plus_hf never requires expression for HF
    rescue; mixture.features='dual' uses the earlier dual-metric feature set.
    These selectors remain experimental opt-in choices.
    Expression mixture hits require defined, non-negative top-two-gene removal
    retention. Older assessments without that metric must be reassessed to enter
    through expression; missing diagnostics fail closed. HF-only hits and explicit
    ``all`` selection remain independent of this expression requirement.
    """
    if not isinstance(assessment, EventEvidenceResult):
        raise TypeError("select_events requires EventEvidenceResult")
    options = selection_options(method, options)
    d = assessment.metrics_table().set_index("region_id", drop=False)
    details = {}
    if method == "all":
        ids = set(d.index)
    else:
        families = assessment.metadata.get("extent_families", [])
        if families and method != "event_filters":
            d = d.loc[list(dict.fromkeys(f["representative"] for f in families))]
        ids, details = _SELECTORS[method][1](d, options, assessment.kind)
    # Stable source order, irrespective of internal set/cluster label ordering.
    ids = tuple(i for i in assessment.metrics.region_id if i in ids)
    result = assessment.select_events(
        ids,
        metadata={
            "method": method,
            "method_options": asdict(options) if options is not None else {},
            "diagnostics": details,
            "representative_policy": "all"
            if method in ("all", "event_filters")
            else "extent_family",
        },
    )
    if out is not None:
        result.save(out)
    return result
