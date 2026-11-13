"""Typed multistage results. Unknown genomic positions are never diploid calls."""

import json
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import pandas as pd

from .evidence import PreparedCountsEvidence, PreparedDualEvidence
from .model import class_probabilities, copy_number_probabilities
from .phase_paths import PhasePathPosterior
from .region_states import (
    RegionStateEvidence,
    assess_region_states,
    validate_region_filter,
)
from .stage_io import LoadableStage, write_snapshot

if TYPE_CHECKING:
    from .event_evidence import EventSelectionResult


def _array(value, dtype=None):
    result = np.array(value, dtype=dtype, copy=True)
    result.flags.writeable = False
    return result


@dataclass(frozen=True)
class SubclonalRegion:
    """Half-open genomic candidate, with channel support and endpoint uncertainty.

    Endpoint ranges describe localisation uncertainty, not posterior intervals.
    Overlapping candidates retain their individual boundaries during calling.
    """

    chromosome: str
    start: int
    end: int
    channels: tuple[str, ...] = ("expression",)
    start_range: tuple[int, int] | None = None
    end_range: tuple[int, int] | None = None

    def __post_init__(self):
        if (
            not isinstance(self.chromosome, str)
            or not self.chromosome
            or any(
                isinstance(x, bool) or not isinstance(x, (int, np.integer))
                for x in (self.start, self.end)
            )
            or not 0 <= self.start < self.end
        ):
            raise ValueError(
                "region requires a chromosome and integer 0 <= start < end"
            )
        object.__setattr__(self, "start", int(self.start))
        object.__setattr__(self, "end", int(self.end))
        object.__setattr__(self, "channels", tuple(self.channels))
        if (
            not self.channels
            or len(set(self.channels)) != len(self.channels)
            or set(self.channels) - {"expression", "allele"}
        ):
            raise ValueError("region channels must be expression and/or allele")
        for name, position in (("start_range", self.start), ("end_range", self.end)):
            interval = getattr(self, name)
            if interval is not None:
                interval = tuple(interval)
                if (
                    len(interval) != 2
                    or not 0 <= interval[0] <= position <= interval[1]
                    or not all(
                        isinstance(x, (int, np.integer)) and not isinstance(x, bool)
                        for x in interval
                    )
                ):
                    raise ValueError("endpoint uncertainty must contain the endpoint")
                object.__setattr__(self, name, tuple(map(int, interval)))


@dataclass(kw_only=True)
class SubclonalDiscoveryResult(LoadableStage):
    """Reference-free detection output; absolute-state models are not owned here."""

    prepared: object
    regions: tuple[SubclonalRegion, ...]
    metadata: dict = field(default_factory=dict)
    windows: pd.DataFrame = field(default_factory=pd.DataFrame)
    expression_sampling: pd.DataFrame = field(default_factory=pd.DataFrame)
    extensions: pd.DataFrame = field(default_factory=pd.DataFrame)
    extension_profiles: pd.DataFrame = field(default_factory=pd.DataFrame)
    kind: ClassVar[str]

    def __post_init__(self):
        expected = (
            PreparedCountsEvidence if self.kind == "counts" else PreparedDualEvidence
        )
        if not isinstance(self.prepared, expected):
            raise TypeError(f"{self.kind} discovery requires {expected.__name__}")
        self.regions = tuple(self.regions)
        b = self.prepared.bundle
        chrom = np.asarray(b.grid.chrom)
        position = (b.grid.start.astype(float) + b.grid.end) / 2
        for r in self.regions:
            if not isinstance(r, SubclonalRegion):
                raise TypeError("regions must contain SubclonalRegion objects")
            if self.kind == "counts" and "allele" in r.channels:
                raise ValueError("counts discovery cannot claim allele support")
            if not np.any(
                (chrom == r.chromosome) & (position >= r.start) & (position < r.end)
            ):
                raise ValueError("region has no observed genomic markers")
        self.metadata = deepcopy(self.metadata)
        for name in (
            "windows",
            "expression_sampling",
            "extensions",
            "extension_profiles",
        ):
            value = getattr(self, name)
            if not isinstance(value, pd.DataFrame):
                raise TypeError(f"{name} must be a DataFrame")
            setattr(self, name, deepcopy(value))

    def assess_events(self, *, options=None):
        """Return event evidence diagnostics without selecting or calling regions."""
        from .event_evidence import assess_events

        return assess_events(self, options=options)

    def windows_table(self):
        """Reciprocal discovery scores and channel support; not p-values."""
        return deepcopy(self.windows)

    def expression_sampling_table(self):
        """Per-barcode half contrasts and within-half bootstrap SD, not error bars."""
        return deepcopy(self.expression_sampling)

    def extensions_table(self):
        """Fitted extent, bootstrap ranges and failed-extension diagnostics."""
        return deepcopy(self.extensions)

    def regions_table(self):
        return pd.DataFrame(
            [asdict(r) for r in self.regions],
            columns=[
                "chromosome",
                "start",
                "end",
                "channels",
                "start_range",
                "end_range",
            ],
        )

    def save(self, out):
        out = _directory(out)
        self.prepared.write(out / "prepared.h5")
        self.regions_table().to_csv(out / "regions.tsv", sep="\t", index=False)
        for name in (
            "windows",
            "expression_sampling",
            "extensions",
            "extension_profiles",
        ):
            getattr(self, name).to_csv(out / f"{name}.tsv", sep="\t", index=False)
        _json(
            out / "discovery.json",
            {
                "kind": self.kind,
                "regions": [asdict(r) for r in self.regions],
                "metadata": self.metadata,
            },
        )
        if self.kind == "counts":
            write_snapshot(self, out, "discovery")
        return out


@dataclass(kw_only=True)
class CountsSubclonalDiscoveryResult(SubclonalDiscoveryResult):
    kind: ClassVar[str] = "counts"


@dataclass(kw_only=True)
class DualSubclonalDiscoveryResult(SubclonalDiscoveryResult):
    kind: ClassVar[str] = "dual"
    shared_phase: np.ndarray | None = None
    phase_paths: PhasePathPosterior | None = None
    hf_confirmation: pd.DataFrame = field(default_factory=pd.DataFrame)
    hf_partitions: pd.DataFrame = field(default_factory=pd.DataFrame)

    def hf_confirmation_table(self):
        """Expression-guided HF scores; broad support does not locate breakpoints."""
        return deepcopy(self.hf_confirmation)

    def __post_init__(self):
        super().__post_init__()
        if self.phase_paths is not None:
            b = self.prepared.bundle
            if not isinstance(self.phase_paths, PhasePathPosterior) or len(
                self.phase_paths.log_marginals
            ) != len(b.loci):
                raise ValueError("phase paths must match the prepared SNP axis")
            linked = ~np.isnan(self.phase_paths.log_transitions).any((1, 2))
            chrom = np.asarray(b.grid.chrom)[b.loci.marker]
            if np.any(linked & (chrom[:-1] != chrom[1:])):
                raise ValueError("phase paths cannot link different chromosomes")
            q = self.phase_paths.probabilities
            if self.shared_phase is not None and not np.allclose(
                self.shared_phase, q, atol=1e-10, equal_nan=True
            ):
                raise ValueError("shared phase disagrees with phase-path marginals")
            self.shared_phase = q
        for name in ("hf_confirmation", "hf_partitions"):
            if not isinstance(getattr(self, name), pd.DataFrame):
                raise TypeError(f"{name} must be a DataFrame")
            setattr(self, name, deepcopy(getattr(self, name)))
        if self.shared_phase is not None:
            phase = _array(self.shared_phase, float)
            if (
                phase.shape != (len(self.prepared.bundle.loci),)
                or np.isinf(phase).any()
                or np.any((phase < 0) | (phase > 1))
            ):
                raise ValueError(
                    "shared phase must give a probability per allele locus"
                )
            self.shared_phase = phase

    def save(self, out):
        out = super().save(out)
        self.hf_confirmation.to_csv(out / "hf_confirmation.tsv", sep="\t", index=False)
        self.hf_partitions.to_csv(out / "hf_partitions.tsv", sep="\t", index=False)
        if self.shared_phase is not None:
            np.save(out / "shared_phase.npy", self.shared_phase)
        if self.phase_paths is not None:
            self.phase_paths.save(out / "phase_paths.npz")
        write_snapshot(self, out, "discovery")
        return out


@dataclass(kw_only=True)
class RegionalCallResult(LoadableStage):
    """State marginals on the full marker axis with explicit assessed coverage."""

    discovery: SubclonalDiscoveryResult
    model: object
    parameters: object
    probabilities: np.ndarray
    assessed: np.ndarray
    state_evidence: RegionStateEvidence | None = None
    metadata: dict = field(default_factory=dict)
    kind: ClassVar[str]

    def __post_init__(self):
        expected = (
            CountsSubclonalDiscoveryResult
            if self.kind == "counts"
            else DualSubclonalDiscoveryResult
        )
        if (
            not isinstance(self.discovery, expected)
            or self.model.evidence_kind != self.kind
        ):
            raise TypeError(
                "regional result, discovery and model evidence kinds disagree"
            )
        b = self.discovery.prepared.bundle
        self.assessed = _array(self.assessed, bool)
        self.probabilities = _array(self.probabilities, float)
        if self.assessed.shape != (len(b.grid),) or self.probabilities.shape != (
            len(b.barcodes),
            len(b.grid),
            len(self.model.states),
        ):
            raise ValueError("regional posterior axes disagree with evidence/model")
        p = self.probabilities[:, self.assessed]
        if not np.isfinite(p).all() or np.any(p < 0) or not np.allclose(p.sum(-1), 1):
            raise ValueError("assessed state probabilities must be normalized")
        if not np.isnan(self.probabilities[:, ~self.assessed]).all():
            raise ValueError("unassessed positions must have NaN probabilities")
        if self.state_evidence is not None:
            if not isinstance(
                self.state_evidence, RegionStateEvidence
            ) or self.state_evidence.barcodes != tuple(b.barcodes):
                raise ValueError("regional state evidence disagrees with barcode axis")
            labels = tuple(
                dict.fromkeys(
                    f"{max(s.h1, s.h2)}+{min(s.h1, s.h2)}"
                    if self.kind == "dual"
                    else str(s.total_cn)
                    for s in self.model.states
                )
            )
            if self.state_evidence.state_labels != labels:
                raise ValueError("regional state evidence disagrees with model states")
            evidence_mask = self.state_evidence.marker_mask(
                len(b.grid), region_filter="all"
            )
            if not np.array_equal(evidence_mask, self.assessed):
                raise ValueError(
                    "regional state evidence disagrees with assessed coverage"
                )
        self.metadata = deepcopy(self.metadata)

    @property
    def barcodes(self):
        return self.discovery.prepared.bundle.barcodes

    @property
    def classes(self):
        return class_probabilities(self.probabilities, self.model)

    @property
    def copy_number_probabilities(self):
        return copy_number_probabilities(self.probabilities, self.model)

    def barcode_cn_table(self):
        b = self.discovery.prepared.bundle
        ix = b.gene_markers
        cn = self.copy_number_probabilities[:, ix] @ np.array(self.model.copy_numbers)
        statuses = np.full(len(b.grid), "unassessed", dtype=object)
        evidence = self.assess_regions()
        for status, a, z in zip(
            evidence.metrics_table().status,
            evidence.marker_starts,
            evidence.marker_stops,
        ):
            statuses[a:z] = status
        return pd.DataFrame(
            {
                "barcode": np.repeat(b.barcodes, len(ix)),
                "gene": np.tile(b.gene_ids, len(b.barcodes)),
                "region_status": np.tile(statuses[ix], len(b.barcodes)),
                "assessed": np.tile(self.assessed[ix], len(b.barcodes)),
                "expected_total_cn": cn.ravel(),
                "region_informativeness": evidence.marker_informativeness(
                    len(b.grid), markers=ix
                ).ravel(),
            }
        )

    def region_genes_table(self, genes, *, region_filter="all"):
        """Overlap assessed intervals with a full GTF, annotation table or Resources."""
        from .gene_annotation import region_genes

        return region_genes(self, genes, region_filter=region_filter)

    def gene_cn_table(self, genes, *, region_filter="all"):
        """Regional state support for every overlapping gene, including unmeasured genes.

        Partial overlaps do not imply a whole-gene alteration. Original posterior
        summaries and likelihood informativeness remain separate.
        """
        mapping = self.region_genes_table(genes, region_filter=region_filter)
        table = self.informativeness_table()
        evidence = self.assess_regions()
        cn = np.asarray([state.total_cn for state in self.model.states])
        expected = np.empty((len(self.barcodes), len(evidence.starts)))
        for r, (a, z) in enumerate(zip(evidence.marker_starts, evidence.marker_stops)):
            expected[:, r] = self.probabilities[:, a:z].mean(axis=1) @ cn
        table["regional_expected_total_cn"] = expected.ravel()
        table["region_id"] = table.region_id.astype(object)
        return table.merge(
            mapping.drop(columns="chromosome"),
            on="region_id",
            how="inner",
            validate="many_to_many",
        )

    def assess_regions(self):
        """One shared state versus between-barcode differences, with full diagnostics."""
        if self.state_evidence is None:
            self.state_evidence = assess_region_states(self)
        return self.state_evidence

    def region_status_table(self):
        return self.assess_regions().metrics_table()

    def informativeness_table(self):
        """Regional data informativeness alongside the ordinary HMM posterior.

        Posterior support averages marker marginals within each reported interval.
        Likelihood support instead assumes a constant state and no baseline prior.
        """
        evidence = self.assess_regions()
        table = evidence.informativeness_table()
        keys = [
            f"{max(s.h1, s.h2)}+{min(s.h1, s.h2)}"
            if self.kind == "dual"
            else str(s.total_cn)
            for s in self.model.states
        ]
        posterior = np.empty(
            (len(self.barcodes), len(evidence.starts), len(evidence.state_labels))
        )
        for r, (a, z) in enumerate(zip(evidence.marker_starts, evidence.marker_stops)):
            p = self.probabilities[:, a:z].mean(axis=1)
            for s, label in enumerate(evidence.state_labels):
                posterior[:, r, s] = p[:, np.asarray(keys) == label].sum(-1)
        table["posterior_state"] = np.asarray(evidence.state_labels)[
            posterior.argmax(-1)
        ].ravel()
        table["posterior_support"] = posterior.max(-1).ravel()
        return table

    def plot_informativeness(self):
        from .informativeness_plotting import plot_informativeness

        return plot_informativeness(self.assess_regions(), calls=self)

    def region_mask(self, *, region_filter="supported"):
        validate_region_filter(region_filter)
        if region_filter == "all":
            return self.assessed.copy()
        return self.assessed & self.assess_regions().marker_mask(
            len(self.assessed), region_filter=region_filter
        )

    def plot_summary(
        self,
        *,
        region_filter="supported",
        cn_palette="simple",
        cn_opacity="posterior",
        regions_only=True,
    ):
        """Plot calls, fading by posterior support or regional informativeness."""
        return _plot(
            self,
            region_filter=region_filter,
            cn_palette=cn_palette,
            cn_opacity=cn_opacity,
            regions_only=regions_only,
        )

    def save(self, out):
        out = _directory(out)
        self.discovery.save(out / "discovery")
        self.assess_regions().save(out / "region_evidence")
        np.savez_compressed(
            out / "posterior.npz",
            probabilities=self.probabilities,
            assessed=self.assessed,
            barcodes=self.barcodes,
        )
        _json(
            out / "calling.json",
            {
                "kind": self.kind,
                "model": self.model.metadata(),
                "parameters": asdict(self.parameters)
                if self.parameters is not None
                else None,
                "metadata": self.metadata,
            },
        )
        self.barcode_cn_table().to_csv(out / "barcode_cn.tsv", sep="\t", index=False)
        self.informativeness_table().to_csv(
            out / "informativeness.tsv", sep="\t", index=False
        )
        write_snapshot(self, out, "calling")
        return out


@dataclass(kw_only=True)
class CountsRegionalCallResult(RegionalCallResult):
    kind: ClassVar[str] = "counts"


@dataclass(kw_only=True)
class DualRegionalCallResult(RegionalCallResult):
    kind: ClassVar[str] = "dual"

    @property
    def haplotype_copy_numbers(self):
        """State labels; homolog orientation is local, not a cross-region identity."""
        return tuple((state.h1, state.h2) for state in self.model.states)


@dataclass(kw_only=True)
class CloneGroupingResult(LoadableStage):
    calls: RegionalCallResult
    groups: np.ndarray
    method: str
    support: np.ndarray
    metadata: dict = field(default_factory=dict)
    selection: "EventSelectionResult | None" = None
    kind: ClassVar[str]

    def __post_init__(self):
        if self.selection is not None:
            from .event_evidence import EventSelectionResult

            if (
                not isinstance(self.selection, EventSelectionResult)
                or self.selection.kind != self.kind
            ):
                raise TypeError("selection and grouping evidence kinds disagree")
        expected = (
            CountsRegionalCallResult
            if self.kind == "counts"
            else DualRegionalCallResult
        )
        if not isinstance(self.calls, expected):
            raise TypeError("grouping and regional call evidence kinds disagree")
        groups = np.asarray(self.groups)
        if (
            groups.shape != (len(self.calls.barcodes),)
            or not np.issubdtype(groups.dtype, np.integer)
            or np.any(groups < 0)
        ):
            raise ValueError("group IDs must be nonnegative integers, one per barcode")
        self.groups = _array(groups, int)
        self.support = _array(self.support, float)
        if (
            self.support.shape != groups.shape
            or np.isinf(self.support).any()
            or np.any((self.support < 0) | (self.support > 1))
        ):
            raise ValueError("membership support must be NaN or in [0, 1]")
        self.metadata = deepcopy(self.metadata)

    def call_clone_states(self, *, conflict_bf=10.0, out=None):
        """Conditional clone states and member conflicts from original likelihoods."""
        from .clone_states import call_clone_states

        return call_clone_states(self, conflict_bf=conflict_bf, out=out)

    def fit_cell_assigner(self, *, options=None, training_cells=None):
        """Fit empirical cell profiles conditional on these fixed clones/regions."""
        from .cell_assignment import prepare_cell_assignment

        return prepare_cell_assignment(self, options=options).fit(
            training_cells=training_cells
        )

    def assign_cells(
        self,
        evidence,
        *,
        options=None,
        calibration=None,
        cells=None,
        decision="selective",
        out=None,
    ):
        """Assign additional cells without changing this grouping.

        Default selective decisions need a held-out calibration policy to accept
        cells. Use decision="maximum_score" for full exploratory assignments.
        Cells overlapping the model's training set are rejected.
        """
        return self.fit_cell_assigner(options=options).predict(
            evidence, cells=cells, calibration=calibration, decision=decision, out=out
        )

    def summarize_clones(self):
        """Informativeness-weighted original likelihood votes, preserving exceptions."""
        from .clone_summary import CloneSummaryResult

        return CloneSummaryResult(original=self)

    def borrow_clone_states(
        self,
        *,
        deviation_probability=0.1,
        min_peers=2,
        min_peer_support=0.9,
        min_state_support=0.9,
        max_opposition_bf=10.0,
        membership_support=None,
        min_membership_support=0.9,
    ):
        """Optional clone-conditioned regional calls, preserving this result."""
        from .clone_borrowing import borrow_clone_states

        return borrow_clone_states(
            self,
            deviation_probability=deviation_probability,
            min_peers=min_peers,
            min_peer_support=min_peer_support,
            min_state_support=min_state_support,
            max_opposition_bf=max_opposition_bf,
            membership_support=membership_support,
            min_membership_support=min_membership_support,
        )

    def groups_table(self):
        b = self.calls.discovery.prepared.bundle
        return pd.DataFrame(
            {
                "barcode": b.barcodes,
                "group": self.groups,
                "cells": np.bincount(b.membership, minlength=len(b.barcodes)),
                "support": self.support,
            }
        )

    def local_contrasts_table(self):
        """Experimental local split proposals, including rejected validations.

        Left/right memberships are barcode IDs. Scores are conditional
        predictive diagnostics; accepted rows are not biological truth labels.
        Empty for groupers without local evidence safeguards.
        """
        table = pd.DataFrame(self.metadata.get("local_proposals", []))
        if table.empty:
            return table
        barcodes = self.metadata["diagnostic_barcode_order"]
        for side in ("left", "right"):
            table[side] = table[side].map(
                lambda members: tuple(barcodes[int(i)] for i in members)
            )
        return table

    def informativeness_table(self):
        return self.calls.informativeness_table().merge(
            self.groups_table(), on="barcode", how="left", validate="many_to_one"
        )

    def plot_informativeness(self):
        from .informativeness_plotting import plot_informativeness

        return plot_informativeness(
            self.calls.assess_regions(), calls=self.calls, groups=self.groups
        )

    def plot_summary(
        self,
        *,
        region_filter=None,
        cn_palette="simple",
        cn_opacity="posterior",
        regions_only=True,
    ):
        return _plot(
            self.calls,
            self.groups,
            cn_palette=cn_palette,
            cn_opacity=cn_opacity,
            regions_only=regions_only,
            region_filter=(
                self.metadata.get("region_filter", "supported")
                if region_filter is None
                else region_filter
            ),
        )

    def plot_signals(
        self,
        *,
        hf_palette="signed",
        region_filter=None,
        cn_palette="simple",
        cn_opacity="posterior",
        regions_only=True,
    ):
        """Plot evidence; choose signed HF (default) or symmetric allele-ratio colours."""
        from .stage_plotting import plot_signals

        return plot_signals(
            self,
            hf_palette=hf_palette,
            region_filter=region_filter,
            cn_palette=cn_palette,
            cn_opacity=cn_opacity,
            regions_only=regions_only,
        )

    def save(
        self,
        out,
        *,
        cn_palette="simple",
        cn_opacity="posterior",
        regions_only=True,
        plots=True,
    ):
        from .cn_plotting import validate_cn_opacity, validate_cn_palette

        validate_cn_palette(self.calls, cn_palette)
        validate_cn_opacity(cn_opacity)
        out = _directory(out)
        self.calls.save(out / "calls")
        if self.selection is not None:
            self.selection.save(out / "selection")
        self.groups_table().to_csv(out / "groups.tsv", sep="\t", index=False)
        local = self.local_contrasts_table()
        if not local.empty:
            local.to_csv(out / "local_contrasts.tsv", sep="\t", index=False)
        self.informativeness_table().to_csv(
            out / "informativeness.tsv", sep="\t", index=False
        )
        _json(
            out / "grouping.json",
            {
                "kind": self.kind,
                "method": self.method,
                "metadata": self.metadata,
                "plotting": {
                    "cn_palette": cn_palette,
                    "cn_opacity": cn_opacity,
                    "regions_only": regions_only,
                },
            },
        )
        if not plots:
            write_snapshot(self, out, "grouping")
            return out
        import matplotlib.pyplot as plt

        for name, plot in (
            ("calls", self.plot_summary),
            ("signals", self.plot_signals),
            ("informativeness", self.plot_informativeness),
        ):
            figure = (
                plot()
                if name == "informativeness"
                else plot(
                    cn_palette=cn_palette,
                    cn_opacity=cn_opacity,
                    regions_only=regions_only,
                )
            )
            try:
                figure.savefig(out / f"{name}.png", dpi=170)
                figure.savefig(out / f"{name}.pdf")
            finally:
                plt.close(figure)
        write_snapshot(self, out, "grouping")
        return out


@dataclass(kw_only=True)
class CountsCloneGroupingResult(CloneGroupingResult):
    kind: ClassVar[str] = "counts"


@dataclass(kw_only=True)
class DualCloneGroupingResult(CloneGroupingResult):
    kind: ClassVar[str] = "dual"


def _directory(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    return out


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _plot(
    calls,
    groups=None,
    *,
    region_filter="supported",
    cn_palette="simple",
    cn_opacity="posterior",
    regions_only=True,
):
    import matplotlib.pyplot as plt

    from .cn_plotting import draw_calls, validate_cn_opacity, validate_cn_palette
    from .genomic_plot import (
        RegionLayout,
        call_row_order,
        genome_layout,
        label_genome_axis,
    )

    validate_cn_palette(calls, cn_palette)
    validate_cn_opacity(cn_opacity)

    selected = calls.region_mask(region_filter=region_filter)
    b = calls.discovery.prepared.bundle
    cells = np.bincount(b.membership, minlength=len(b.barcodes))
    groups = np.zeros(len(cells), int) if groups is None else groups
    labels = sorted(set(groups) - {0}, key=lambda g: (-sum(groups == g), g)) + (
        [0] if 0 in groups else []
    )
    order = np.array(
        [
            i
            for g in labels
            for i in sorted(
                np.flatnonzero(groups == g), key=lambda i: (-cells[i], b.barcodes[i])
            )
        ],
        dtype=int,
    )
    if not np.any(groups):
        order = call_row_order(calls, mask=selected)
    fig, ax = plt.subplots(
        figsize=(
            16 if cn_palette == "simple" else 24,
            max(3 if cn_palette == "simple" else 5.5, len(cells) * 0.18),
        ),
        layout="constrained",
    )
    layout = RegionLayout(b.grid, selected) if regions_only else genome_layout(b.grid)
    handles, description = draw_calls(
        ax, calls, order, selected, layout, cn_palette=cn_palette, cn_opacity=cn_opacity
    )
    label_genome_axis(ax, layout)
    ax.set_title(
        ("Clone-conditioned · " if "clone_borrowing" in calls.metadata else "")
        + f"Regional calls · {region_filter} regions"
        + (f"\n{description}" if description else "")
    )
    ax.set_yticks(
        range(len(order)),
        [
            f"{b.barcodes[i]} | {'U' if groups[i] == 0 else 'G' + str(groups[i])} ({cells[i]})"
            for i in order
        ],
        fontsize=8,
    )
    for cut in np.cumsum([sum(groups == g) for g in labels])[:-1] - 0.5:
        ax.axhline(cut, color="black", lw=0.4)
    ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(1, 1),
    )
    return fig
