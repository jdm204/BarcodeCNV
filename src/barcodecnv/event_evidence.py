"""Explicit, reference-free event assessment; scores do not select events."""

from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import ClassVar

import numpy as np
import pandas as pd

from .stage_io import LoadableStage, write_snapshot
from .stages import SubclonalDiscoveryResult, _directory, _json


@dataclass(frozen=True)
class EventAssessmentOptions:
    """Whole-cell sampling settings for conditional predictive diagnostics.

    The Gaussian effect priors are fixed at 0.2 log2 expression and 1.5 logit HF.
    Local shared phase and candidate selection remain conditional on discovery.
    """

    bootstraps: int = 128
    shuffles: int = 32
    seed: int = 41001
    min_genes: int = 10
    min_alleles: int = 10

    def __post_init__(self):
        for name, minimum in (
            ("bootstraps", 2),
            ("shuffles", 2),
            ("seed", 0),
            ("min_genes", 1),
            ("min_alleles", 1),
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                or value < minimum
            ):
                raise ValueError(f"{name} must be an integer >= {minimum}")
            object.__setattr__(self, name, int(value))


@dataclass(kw_only=True)
class EventEvidenceResult(LoadableStage):
    """Candidate-aligned diagnostics, never a CNA probability or selection.

    The discovery owns source evidence and candidate intervals. This object owns
    computed metrics, fitted barcode patterns, and reproducibility metadata.
    Missing channel or single-bin shuffle metrics are NaN, not negative evidence.
    """

    discovery: SubclonalDiscoveryResult
    metrics: pd.DataFrame
    templates: np.ndarray
    barcodes: tuple[str, ...]
    metadata: dict
    kind: ClassVar[str]

    def __post_init__(self):
        if (
            not isinstance(self.discovery, SubclonalDiscoveryResult)
            or self.discovery.kind != self.kind
        ):
            raise TypeError(
                f"{self.kind} event evidence requires {self.kind} discovery"
            )
        self.metrics = deepcopy(self.metrics)
        self.metadata = deepcopy(self.metadata)
        self.barcodes = tuple(self.barcodes)
        self.templates = np.array(self.templates, dtype=float, copy=True)
        if self.templates.shape != (len(self.metrics), 2 * len(self.barcodes)):
            raise ValueError("event patterns must match metrics and barcode axes")
        self.templates.flags.writeable = False

    def metrics_table(self):
        """One row per candidate, including candidates with insufficient evidence."""
        return deepcopy(self.metrics)

    def patterns_table(self, channel="expression"):
        """Fitted barcode contrasts in log2 expression or logit HF units."""
        if channel not in {"expression", "hf"}:
            raise ValueError("channel must be expression or hf")
        n = len(self.barcodes)
        offset, scale = (0, 0.2) if channel == "expression" else (n, 1.5)
        values = self.templates[:, offset : offset + n].copy() * scale
        values[~np.isfinite(self.metrics[f"{channel}_score"])] = np.nan
        return pd.DataFrame(values, index=self.metrics.region_id, columns=self.barcodes)

    def select_events(self, region_ids, *, metadata=None):
        """Record explicit selection decisions; no filtering algorithm is implied."""
        cls = (
            CountsEventSelectionResult
            if self.kind == "counts"
            else DualEventSelectionResult
        )
        return cls(assessment=self, region_ids=region_ids, metadata=metadata or {})

    def plot_ranked(self, metric="expression_score"):
        from .event_plotting import plot_metrics

        return plot_metrics(self, x=metric, ranked=True)

    def plot_metrics(self, x="expression_score", y=None):
        from .event_plotting import plot_metrics

        return plot_metrics(
            self,
            x=x,
            y=y or ("hf_score" if self.kind == "dual" else "expression_spatial_cosine"),
        )

    def plot_predictive_scores(self, *, region_ids=None, representatives=True):
        """Ranked expression, HF and joint predictive gains, highlighting selection."""
        from .event_plotting import plot_diagnostics

        return plot_diagnostics(
            self,
            (),
            kind="predictive",
            region_ids=region_ids,
            representatives=representatives,
        )

    def plot_pattern_controls(
        self, channel="expression", *, region_ids=None, representatives=True
    ):
        """Shared versus bin-specific patterns, shuffles, and spatial coherence."""
        from .event_plotting import plot_diagnostics

        return plot_diagnostics(
            self,
            (),
            kind="controls",
            channel=channel,
            region_ids=region_ids,
            representatives=representatives,
        )

    def plot_shuffle_loss(self, *, region_ids=None, representatives=True):
        """Expression/HF score losses with repeated-shuffle diagnostic envelopes."""
        from .event_plotting import plot_diagnostics

        return plot_diagnostics(
            self,
            (),
            kind="shuffle",
            region_ids=region_ids,
            representatives=representatives,
        )

    def plot_region(
        self, region_id, *, flank_bp=None, barcode_labels=None, hf_palette="signed"
    ):
        """Plot region evidence with signed (default) or symmetric HF colours."""
        from .event_plotting import plot_region

        return plot_region(
            self,
            region_id,
            flank_bp=flank_bp,
            barcode_labels=barcode_labels,
            hf_palette=hf_palette,
        )

    def save(self, out):
        """Write the diagnostics and their source discovery only when requested."""
        out = _directory(out)
        self.discovery.save(out / "discovery")
        self.metrics.to_csv(out / "event_metrics.tsv", sep="\t", index=False)
        np.savez_compressed(
            out / "event_patterns.npz",
            templates=self.templates,
            region_ids=self.metrics.region_id.to_numpy(dtype=str),
            barcodes=np.asarray(self.barcodes, dtype=str),
        )
        _json(
            out / "event_evidence.json", {"kind": self.kind, "metadata": self.metadata}
        )
        write_snapshot(self, out, "assessment")
        return out


@dataclass(kw_only=True)
class CountsEventEvidenceResult(EventEvidenceResult):
    kind: ClassVar[str] = "counts"


@dataclass(kw_only=True)
class DualEventEvidenceResult(EventEvidenceResult):
    kind: ClassVar[str] = "dual"


@dataclass(kw_only=True)
class EventSelectionResult(LoadableStage):
    """Explicit selected candidate IDs, source diagnostics and decision provenance."""

    assessment: EventEvidenceResult
    region_ids: tuple[str, ...]
    metadata: dict
    kind: ClassVar[str]

    def __post_init__(self):
        if (
            not isinstance(self.assessment, EventEvidenceResult)
            or self.assessment.kind != self.kind
        ):
            raise TypeError("selection and assessment evidence kinds must agree")
        if isinstance(self.region_ids, str):
            raise TypeError("region_ids must be a collection of candidate IDs")
        self.region_ids = tuple(self.region_ids)
        if len(set(self.region_ids)) != len(self.region_ids):
            raise ValueError("selected region IDs must be unique")
        unknown = set(self.region_ids) - set(self.assessment.metrics.region_id)
        if unknown:
            raise ValueError(f"unknown region IDs: {sorted(unknown)}")
        self.metadata = deepcopy(self.metadata)

    def metrics_table(self):
        frame = self.assessment.metrics_table()
        frame["selected"] = frame.region_id.isin(self.region_ids)
        return frame

    @property
    def discovery(self):
        """Selected discovery, ready for api.call_regions; source stays intact."""
        from dataclasses import replace

        source = self.assessment.discovery
        selected = set(self.region_ids)
        return replace(
            source,
            regions=tuple(
                r
                for r, rid in zip(source.regions, self.assessment.metrics.region_id)
                if rid in selected
            ),
            metadata={
                **source.metadata,
                "event_selection": {
                    **deepcopy(self.metadata),
                    "region_ids": list(self.region_ids),
                },
            },
        )

    def plot_ranked(self, metric="expression_score"):
        from .event_plotting import plot_metrics

        return plot_metrics(self.assessment, self.region_ids, x=metric, ranked=True)

    def plot_metrics(self, x="expression_score", y=None):
        from .event_plotting import plot_metrics

        return plot_metrics(
            self.assessment,
            self.region_ids,
            x=x,
            y=y or ("hf_score" if self.kind == "dual" else "expression_spatial_cosine"),
        )

    def plot_predictive_scores(self, *, region_ids=None, representatives=True):
        """Ranked expression, HF and joint predictive gains, highlighting selection."""
        from .event_plotting import plot_diagnostics

        return plot_diagnostics(
            self.assessment,
            self.region_ids,
            kind="predictive",
            region_ids=region_ids,
            representatives=representatives,
        )

    def plot_pattern_controls(
        self, channel="expression", *, region_ids=None, representatives=True
    ):
        """Shared versus bin-specific patterns, shuffles, and spatial coherence."""
        from .event_plotting import plot_diagnostics

        return plot_diagnostics(
            self.assessment,
            self.region_ids,
            kind="controls",
            channel=channel,
            region_ids=region_ids,
            representatives=representatives,
        )

    def plot_shuffle_loss(self, *, region_ids=None, representatives=True):
        """Expression/HF score losses with repeated-shuffle diagnostic envelopes."""
        from .event_plotting import plot_diagnostics

        return plot_diagnostics(
            self.assessment,
            self.region_ids,
            kind="shuffle",
            region_ids=region_ids,
            representatives=representatives,
        )

    def plot_region(
        self, region_id, *, flank_bp=None, barcode_labels=None, hf_palette="signed"
    ):
        """Plot region evidence with signed (default) or symmetric HF colours."""
        from .event_plotting import plot_region

        return plot_region(
            self.assessment,
            region_id,
            self.region_ids,
            flank_bp=flank_bp,
            barcode_labels=barcode_labels,
            hf_palette=hf_palette,
        )

    def save(self, out):
        out = _directory(out)
        self.assessment.save(out / "assessment")
        self.metrics_table().to_csv(out / "selection.tsv", sep="\t", index=False)
        _json(
            out / "selection.json",
            {
                "kind": self.kind,
                "region_ids": list(self.region_ids),
                "metadata": self.metadata,
            },
        )
        write_snapshot(self, out, "selection")
        return out


@dataclass(kw_only=True)
class CountsEventSelectionResult(EventSelectionResult):
    kind: ClassVar[str] = "counts"


@dataclass(kw_only=True)
class DualEventSelectionResult(EventSelectionResult):
    kind: ClassVar[str] = "dual"


def assess_events(discovery, *, options=None):
    """Assess all discovered/extended events in memory, without selecting them.

    Uses same-sample counts, optional shared-phase alleles, correlated whole-cell
    resampling and spatial permutations. Cost grows with event width and barcode
    count. Does not run implicitly inside inference or change clone grouping.
    """
    from .event_assessment import BASE_METRICS, score_events
    from .event_observations import collect_observations

    if not isinstance(discovery, SubclonalDiscoveryResult):
        raise TypeError("assess_events requires a SubclonalDiscoveryResult")
    options = EventAssessmentOptions() if options is None else options
    if not isinstance(options, EventAssessmentOptions):
        raise TypeError("options must be EventAssessmentOptions")
    regions = discovery.regions_table()
    regions.insert(0, "region_id", [f"R{i + 1:03d}" for i in range(len(regions))])
    w = discovery.windows
    if len(regions):
        if not {"chrom", "start", "end"} <= set(w.columns) or w.empty:
            raise ValueError(
                "event assessment requires the genome-wide discovery windows"
            )
        for _, rows in w.groupby("chrom", sort=False):
            a = rows.sort_values("start")
            if (a.end <= a.start).any() or np.any(
                a.start.to_numpy()[1:] < a.end.to_numpy()[:-1]
            ):
                raise ValueError(
                    "discovery windows must be non-overlapping valid intervals"
                )
    sizes = np.bincount(discovery.prepared.bundle.membership)
    if len(regions) and np.count_nonzero(sizes >= 2) >= 2:
        observations = collect_observations(discovery, options, regions)
        frame, templates, families, lines = score_events(observations, regions, options)
        barcodes, excluded = observations.barcodes, observations.excluded
    else:
        # Preserve every candidate even when no barcode contrast can be assessed.
        from .event_metrics import add_comparison_metrics, add_regression_diagnostics

        frame = regions.rename(columns={"chromosome": "chrom"})[
            ["region_id", "chrom", "start", "end"]
        ].copy()
        frame["length_mb"] = (frame.end - frame.start) / 1e6
        for name in ("bins", "expression_bins", "hf_bins"):
            frame[name] = 0
        frame["status"] = "insufficient_evidence"
        for name in BASE_METRICS:
            frame[name] = np.nan
        frame["shuffle_repeats"] = 0
        frame["hf_shuffle_repeats"] = 0
        frame = add_comparison_metrics(frame)
        frame, lines = add_regression_diagnostics(frame.set_index("region_id"))
        frame = frame.reset_index()
        barcodes = ()
        excluded = tuple(discovery.prepared.bundle.barcodes)
        templates = np.zeros((len(frame), 0))
        families = []
    cls = (
        CountsEventEvidenceResult
        if discovery.kind == "counts"
        else DualEventEvidenceResult
    )
    return cls(
        discovery=discovery,
        metrics=frame,
        templates=templates,
        barcodes=barcodes,
        metadata={
            "options": asdict(options),
            "excluded_barcodes": list(excluded),
            "extent_families": families,
            "regression_lines": lines,
            "hf_available": discovery.kind == "dual"
            and getattr(discovery, "shared_phase", None) is not None,
            "expression_prior_sd": 0.2,
            "hf_prior_sd": 1.5,
            "score_units": "natural-log predictive density gain",
            "shuffle_seed_policy": "event-shuffle-v1: SHA-256 of configured seed, chromosome, start, end and channel; genomic bin order",
            "conditional_on": "full-data candidate selection and saved shared phase",
            "cumulative_gene_removal": "Rank genes by individual projection loss in training cells; delete the same top 1/2/3 jointly in held-out cells. Freeze the pattern, libraries and global centring. Record both directions and minimum finite retention only when both baselines are positive. Expression mixture selection requires finite non-negative top-two retention; top-one and top-three remain diagnostics.",
            "schema_version": 3,
        },
    )
