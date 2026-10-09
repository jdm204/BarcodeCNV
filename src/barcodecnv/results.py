"""Python inference results: inspect, plot interactively, or export without refitting."""

import hashlib
import json
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .bundle import CellBundle, write_bundle
from .clone_calling import CloneCalls
from .evidence import PreparedEvidence
from .fitting import BarcodeFit
from .group_calls import GroupCalls
from .grouping_stability import GroupingStability
from .reference import FittedReference, write_fit
from .workspaces import ModelFit


@dataclass(frozen=True)
class SignalScores:
    """Observed statistics; only joint receives a calibrated permutation p-value."""

    joint: float
    depth: float
    allele: float


@dataclass(repr=False)
class SignalResult:
    """Stored barcode association test, with inspectable fields, plot and save.

    null_scores columns are joint, depth, allele; null_table() labels them.
    pvalue is None when there is only one barcode and the test is unassessable.
    """

    status: str
    pvalue: float | None
    scores: SignalScores
    null_scores: np.ndarray
    excess_over_null_median: float | None
    bin_width_bp: int
    permutations: int
    seed: int
    barcode_sizes: list[int]
    metadata: dict = field(default_factory=dict)
    output_directory: Path | None = None

    def __post_init__(self):
        self.null_scores = np.array(self.null_scores, copy=True)
        self.null_scores.flags.writeable = False
        self.barcode_sizes = list(self.barcode_sizes)
        self.metadata = deepcopy(self.metadata)

    def __repr__(self):
        return f"SignalResult(status={self.status!r}, pvalue={self.pvalue!r}, permutations={self.permutations})"

    def to_dict(self):
        """Return a copy of diagnostic values for serialization."""
        values = asdict(self)
        values.pop("metadata")
        values.pop("output_directory")
        return values

    def null_table(self) -> pd.DataFrame:
        """Permutation statistics with named columns, in permutation order."""
        return pd.DataFrame(
            self.null_scores.copy(), columns=["joint", "depth", "allele"]
        )

    def plot(self):
        """Return an open diagnostic Figure without rerunning permutations."""
        from .plotting import plot_signal

        return plot_signal(self)

    def save(self, out) -> Path:
        """Save the diagnostic, null table and plot to a new directory."""
        from .reporting import write_signal

        out = Path(out)
        out.mkdir(parents=True, exist_ok=False)
        metadata = dict(self.metadata)
        try:
            write_signal(out, self)
            metadata["status"] = "complete"
        except Exception as error:
            metadata.update(status="failed", error=str(error))
            raise
        finally:
            (out / "run.json").write_text(
                json.dumps(metadata, indent=2, allow_nan=False) + "\n"
            )
        self.output_directory = out
        return out


@dataclass(repr=False)
class CountsResult:
    """Stored inference results with plotting and report-export methods.

    Access stored values through attributes such as result.fit. Plot methods create
    and return open Matplotlib Figures without writing files. No method refits
    the model or reruns permutations. Figures are not cached: edits to one do
    not affect later plots or exports.
    """

    bundle: CellBundle
    fit: BarcodeFit | ModelFit
    groups: np.ndarray
    expression_groups: np.ndarray
    order: np.ndarray
    cells: np.ndarray
    self_expression: np.ndarray
    external_expression: np.ndarray
    weighted: dict
    core: dict
    cn_audit: list
    clone_calls: CloneCalls | None
    distances: np.ndarray | None
    group_calls: GroupCalls
    signal: SignalResult | None = None
    output_directory: Path | None = None
    metadata: dict = field(default_factory=dict)
    reference_fit: FittedReference | None = None
    prepared: PreparedEvidence | None = None
    grouping_stability: GroupingStability | None = None

    def __repr__(self):
        return (
            f"{type(self).__name__}(barcodes={len(self.bundle.barcodes)}, "
            f"genes={len(self.bundle.gene_ids)}, "
            f"groups={len(self.group_calls.groups)}, "
            f"output_directory={self.output_directory!r})"
        )

    @property
    def probabilities(self):
        """Barcode × genomic marker × CN class probabilities."""
        return self.fit.classes

    @property
    def class_names(self) -> tuple[str, ...]:
        """Labels for the last axis of probabilities, in matching order."""
        return self.fit.posterior.model.class_names

    @property
    def baseline_ploidy(self):
        """Specified expression baseline; not an estimate of sample DNA content."""
        return self.fit.posterior.model.baseline_ploidy

    @property
    def copy_numbers(self):
        """Absolute total-copy labels matching copy_number_probabilities."""
        return self.fit.posterior.model.copy_numbers

    @property
    def copy_number_probabilities(self):
        """Barcode × marker × absolute total-CN probabilities over supported states."""
        return self.fit.posterior.copy_number_probabilities

    def marker_table(self) -> pd.DataFrame:
        """Coordinates in exactly the order of the probabilities marker axis."""
        grid = self.bundle.grid
        return pd.DataFrame(
            dict(chromosome=grid.chrom, start=grid.start.copy(), end=grid.end.copy())
        ).rename_axis("marker")

    def groups_table(self) -> pd.DataFrame:
        """Barcode membership and stability, in probabilities barcode-axis order."""
        table = pd.DataFrame(
            dict(
                barcode=self.bundle.barcodes,
                cells=self.cells,
                group=self.groups,
                expression_group=self.expression_groups,
                clone_membership_support=self.clone_calls.stability
                if self.clone_calls is not None
                else np.full(len(self.groups), np.nan),
                weighted_stability=self.weighted["stability"],
                core_stability=self.core["stability"],
            )
        )
        if self.grouping_stability is not None:
            stability = self.grouping_stability.table().drop(columns="group")
            table = table.merge(
                stability, on="barcode", validate="one_to_one", sort=False
            )
        return table

    def clone_membership_table(self) -> pd.DataFrame:
        """Pre-HF membership decisions; references index the barcode axis.

        Empty for the original expression-first method or disabled clone calling. Support measures
        relative group preference, not absolute compatibility or clone probability.
        """
        if self.clone_calls is None or not self.clone_calls.membership:
            return pd.DataFrame()
        table = pd.DataFrame(self.clone_calls.membership)
        table.insert(0, "barcode", self.bundle.barcodes)
        table.insert(1, "clone_group", self.clone_calls.groups)
        return table

    def barcode_cn_table(self, barcode=None) -> pd.DataFrame:
        """Gene-level CN probabilities; optionally select one lineage barcode ID."""
        from .cn_reporting import barcode_cn_frames, collect_frames

        return collect_frames(
            *barcode_cn_frames(
                self.bundle,
                self.probabilities,
                self.groups,
                barcode=barcode,
                model=self.fit.posterior.model,
                copy_probabilities=self.copy_number_probabilities,
            )
        )

    def group_cn_table(self, group=None) -> pd.DataFrame:
        """Gene-level consensus, pooled CN and conflict metrics for a group or all groups."""
        from .cn_reporting import collect_frames, group_cn_frames

        return collect_frames(
            *group_cn_frames(self.bundle, self.group_calls, group=group)
        )

    def group_segments_table(self, group=None) -> pd.DataFrame:
        """Runs of marginal pooled MAP calls; probabilities summarize markers, not segments."""
        from .cn_reporting import collect_frames, group_segment_frames

        return collect_frames(
            *group_segment_frames(self.bundle, self.group_calls, group=group)
        )

    def plot_summary(self, *, chromosome_sizes=None, hf_palette="signed"):
        """Plot largest clones/barcodes first, unresolved last, on a genomic axis.

        Clone size is total cells. Every modality shares clone boundaries.
        chromosome_sizes overrides chromosome lengths in base pairs.
        """
        from .plotting import plot_run

        return plot_run(
            self,
            signal=self.signal,
            hf_palette=hf_palette,
            chromosome_sizes=chromosome_sizes,
            genome=self.metadata.get("arguments", {}).get("genome", "hg38"),
        )

    def plot_grouping_stability(self):
        """Plot stored co-grouping frequencies; never rerun resampling."""
        if self.grouping_stability is None:
            raise ValueError(
                "full regrouping stability was not computed for this result"
            )
        from .plotting import plot_grouping_stability

        return plot_grouping_stability(self)

    def plot_groups(self, *, chromosome_sizes=None):
        """Plot group CN by descending cell count on a genomic-distance axis.

        chromosome_sizes supplies chromosome lengths in base pairs.
        """
        from .plotting import plot_group_calls

        return plot_group_calls(
            self.bundle,
            self.group_calls,
            chromosome_sizes=chromosome_sizes,
            genome=self.metadata.get("arguments", {}).get("genome", "hg38"),
        )

    def plot_signal(self):
        """Return the stored permutation diagnostic Figure; raise if it was skipped."""
        if self.signal is None:
            raise ValueError(
                "signal diagnostic was skipped; no stored signal results to plot"
            )
        return self.signal.plot()

    def _write_report(self, out):
        """Shared export implementation, also used by the CLI's active run directory."""
        from matplotlib import pyplot as plt

        from .reporting import write_run, write_signal

        metadata = write_run(out, self)
        if self.prepared is not None:
            self.prepared._write_provenance(out / "preprocessing.json")
            metadata["preprocessing"] = str((out / "preprocessing.json").resolve())
        with plt.ioff():
            if self.signal is not None:
                write_signal(out, self.signal)
            figures = [
                (self.plot_summary, "summary.png"),
                (self.plot_groups, "group_cn.png"),
            ]
            if self.grouping_stability is not None:
                figures.append((self.plot_grouping_stability, "grouping_stability.png"))
            for make_figure, name in figures:
                fig = make_figure()
                try:
                    fig.savefig(
                        out / name, dpi=220, bbox_inches="tight", facecolor="white"
                    )
                finally:
                    plt.close(fig)
        return metadata

    def save(self, out):
        """Export the complete report to a new directory and return its Path.

        Includes a prepared-input snapshot, fitted-reference audit when present,
        tables, HDF5 results, PNG plots and run.json. Uses only stored results;
        original input files need not remain available. Existing directories are
        refused. Export errors retain partial files and a failed run.json.
        Interactive figures already open in the caller are left alone.
        """
        out = Path(out)
        out.mkdir(parents=True, exist_ok=False)
        metadata = dict(self.metadata)
        try:
            prepared = out / "prepared.h5"
            if self.prepared is not None:
                self.prepared.write(prepared)
            else:
                write_bundle(prepared, self.bundle)
            with prepared.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            metadata.update(
                input=str(prepared.resolve()), input_kind="memory", input_sha256=digest
            )
            if self.reference_fit is not None:
                write_fit(out / "reference_fit", self.reference_fit)
                metadata["reference_fit"] = str((out / "reference_fit").resolve())
            metadata.update(self._write_report(out), status="complete")
            (out / "run.json").write_text(
                json.dumps(metadata, indent=2, allow_nan=False) + "\n"
            )
        except Exception as error:
            metadata.update(status="failed", error=str(error))
            (out / "run.json").write_text(
                json.dumps(metadata, indent=2, allow_nan=False) + "\n"
            )
            raise
        self.metadata = metadata
        self.output_directory = out
        return out


@dataclass(repr=False, kw_only=True)
class DualResult(CountsResult):
    """Haplotype-model result, adding phase, HF and allele-copy marginals."""

    phase_groups: np.ndarray
    pre_hf_groups: np.ndarray
    hf_features: dict | None
    hf_audit: list
    hf_stability: np.ndarray | None
    hf_status: str

    @property
    def phase(self):
        return self.fit.posterior.phase

    @property
    def allele_copy_probabilities(self):
        return self.fit.posterior.probabilities

    @property
    def allele_copy_states(self):
        return tuple((s.h1, s.h2) for s in self.fit.posterior.model.states)

    def loh_table(self, *, barcode=None):
        """Probability of loss of one haplotype, regardless of total CN."""
        selected = [
            i
            for i, name in enumerate(self.bundle.barcodes)
            if barcode is None or name == barcode
        ]
        if not selected:
            raise ValueError(f"unknown barcode: {barcode!r}")
        mask = np.array(
            [
                min(s.h1, s.h2) == 0 and s.total_cn > 0
                for s in self.fit.posterior.model.states
            ]
        )
        p = self.allele_copy_probabilities[..., mask].sum(-1)
        return pd.concat(
            [
                self.marker_table().assign(barcode=self.bundle.barcodes[i], p_loh=p[i])
                for i in selected
            ],
            ignore_index=True,
        )

    def plot_hf(self, *, chromosome_sizes=None, hf_palette="signed"):
        """Plot ordinary HF; hf_palette is signed (default) or symmetric about 0.5."""
        from .plotting import plot_hf

        return plot_hf(self, chromosome_sizes=chromosome_sizes, hf_palette=hf_palette)

    def groups_table(self):
        table = super().groups_table()
        table["phase_group"] = self.phase_groups
        table["pre_hf_group"] = self.pre_hf_groups
        table["hf_stability"] = self.hf_stability
        return table
