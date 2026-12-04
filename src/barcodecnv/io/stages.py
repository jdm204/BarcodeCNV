"""Typed clone-grouping results built on shared-boundary calls."""

import json
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd

from ..calling.shared_boundary_result import SharedBoundaryResult
from .stage_io import LoadableStage, write_snapshot


def _array(value, dtype=None):
    result = np.array(value, dtype=dtype, copy=True)
    result.flags.writeable = False
    return result


@dataclass(kw_only=True)
class CloneGroupingResult(LoadableStage):
    calls: SharedBoundaryResult
    groups: np.ndarray
    method: str
    support: np.ndarray
    metadata: dict = field(default_factory=dict)
    kind: ClassVar[str]

    def __post_init__(self):
        if (
            not isinstance(self.calls, SharedBoundaryResult)
            or self.calls.kind != self.kind
        ):
            raise TypeError("grouping and boundary call evidence kinds disagree")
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

    def call_clone_states(
        self, *, conflict_bf=10.0, allow_self_ref_clonal=False, out=None
    ):
        """Conditional clone states and member conflicts from original likelihoods."""
        from ..grouping.clone_states import call_clone_states

        return call_clone_states(
            self,
            conflict_bf=conflict_bf,
            allow_self_ref_clonal=allow_self_ref_clonal,
            out=out,
        )

    def fit_cell_assigner(self, *, options=None, training_cells=None):
        """Fit empirical cell profiles conditional on these fixed clones/segments."""
        from ..cells.cell_assignment import prepare_cell_assignment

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

    def groups_table(self):
        b = self.calls.prepared.bundle
        n = len(b.barcodes)
        data = {
            "barcode": b.barcodes,
            "group": self.groups,
            "cells": np.bincount(b.membership, minlength=n),
        }
        meta = self.metadata
        if (
            "fit_groups" in meta
            and "placement_status" in meta
            and len(meta["fit_groups"]) == n
        ):
            data["fit_group"] = np.asarray(meta["fit_groups"], dtype=int)
            data["status"] = list(meta["placement_status"])
            if "clades" in meta and len(meta["clades"]) == n:
                data["clade"] = [
                    ",".join(str(int(g)) for g in c) for c in meta["clades"]
                ]
            if "log_margins" in meta and len(meta["log_margins"]) == n:
                data["log_margin"] = [
                    np.nan if v is None else float(v) for v in meta["log_margins"]
                ]
            if "clade_log_margins" in meta and len(meta["clade_log_margins"]) == n:
                data["clade_log_margin"] = [
                    np.nan if v is None else float(v) for v in meta["clade_log_margins"]
                ]
        if meta.get("support_kind") != "unavailable":
            data["support"] = self.support
        return pd.DataFrame(data)

    def tree_edges_table(self):
        """Return the unrooted F81 clone-tree edges as a DataFrame (empty if flat or K <= 1)."""
        columns = [
            "parent",
            "child",
            "parent_is_observed",
            "child_is_observed",
            "expected_events",
            "reset_probability",
            "n_diff_segments",
            "n_supported_segments",
            "n_rna_only_segments",
            "n_opposed_segments",
            "allele_log_bf",
            "allele_support",
        ]
        rows = self.metadata.get("tree_edges")
        if not rows:
            return pd.DataFrame(columns=columns)
        df = pd.DataFrame(rows)
        for col in (
            "n_diff_segments",
            "n_supported_segments",
            "n_rna_only_segments",
            "n_opposed_segments",
        ):
            if col not in df.columns:
                df[col] = pd.array([pd.NA] * len(df), dtype="Int64")
            else:
                df[col] = pd.array(
                    [pd.NA if pd.isna(v) else int(v) for v in df[col]],
                    dtype="Int64",
                )
        if "allele_log_bf" not in df.columns:
            df["allele_log_bf"] = np.nan
        else:
            df["allele_log_bf"] = pd.to_numeric(
                df["allele_log_bf"], errors="coerce"
            ).astype("float64")
        if "allele_support" not in df.columns:
            df["allele_support"] = "unavailable"
        return df[columns]

    def informativeness_table(self):
        return self.calls.informativeness_table().merge(
            self.groups_table(), on="barcode", how="left", validate="many_to_one"
        )

    def collapse_unsupported_edges(
        self,
        *,
        min_allele_log_bf: float = 2.0,
        drop_statuses: tuple[str, ...] | None = None,
        genes=None,
        out=None,
    ):
        """Opt-in allele-corroborated tree contraction (dual mode, tree grouping only)."""
        from ..grouping.subclonal_mixture import collapse_unsupported_edges

        return collapse_unsupported_edges(
            self,
            min_allele_log_bf=min_allele_log_bf,
            drop_statuses=drop_statuses,
            genes=genes,
            out=out,
        )

    def plot_tree(
        self,
        *,
        clone_states=None,
        show_events=True,
        max_branch_events=2,
        show_clades=True,
        show_edge_labels=True,
        min_branch_length=0.35,
        ax=None,
    ):
        """Plot the inferred unrooted F81 clone tree (requires tree grouping with K >= 2)."""
        from ..plotting.tree_plotting import plot_clone_tree

        return plot_clone_tree(
            self,
            clone_states=clone_states,
            show_events=show_events,
            max_branch_events=max_branch_events,
            show_clades=show_clades,
            show_edge_labels=show_edge_labels,
            min_branch_length=min_branch_length,
            ax=ax,
        )

    def plot_informativeness(self):
        from ..plotting.informativeness_plotting import plot_informativeness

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
        hf_palette="symmetric",
        hf_fade_depth=15.0,
        region_filter=None,
        cn_palette="simple",
        cn_opacity="posterior",
        regions_only=True,
    ):
        """Plot observed signals; depth-faded symmetric HF palette by default."""
        from ..plotting.stage_plotting import plot_signals

        return plot_signals(
            self,
            hf_palette=hf_palette,
            hf_fade_depth=hf_fade_depth,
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
        from ..plotting.cn_plotting import validate_cn_opacity, validate_cn_palette

        validate_cn_palette(self.calls, cn_palette)
        validate_cn_opacity(cn_opacity)
        out = _directory(out)
        self.calls.save(out / "calls")
        self.groups_table().to_csv(out / "groups.tsv", sep="\t", index=False)
        self.informativeness_table().to_csv(
            out / "informativeness.tsv", sep="\t", index=False
        )
        clone_states = None
        if np.any(self.groups > 0):
            clone_states = self.call_clone_states()
            clone_states.table().to_csv(out / "clone_states.tsv", sep="\t", index=False)
            clone_states_status = {
                "status": "written",
                "path": "clone_states.tsv",
            }
        else:
            clone_states_status = {
                "status": "skipped",
                "reason": "no_assigned_barcodes",
            }
        _json(
            out / "grouping.json",
            {
                "kind": self.kind,
                "method": self.method,
                "metadata": self.metadata,
                "clone_states": clone_states_status,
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
        if clone_states is not None:
            for cs_name, cs_layout in (
                ("clone_states", "genome"),
                ("clone_states_regions", "regions"),
            ):
                cs_fig = clone_states.plot(layout=cs_layout)
                try:
                    cs_fig.savefig(out / f"{cs_name}.png", dpi=170)
                    cs_fig.savefig(out / f"{cs_name}.pdf")
                finally:
                    plt.close(cs_fig)
        if not self.tree_edges_table().empty:
            tree_fig = self.plot_tree(clone_states=clone_states)
            try:
                tree_fig.savefig(out / "tree.png", dpi=170)
                tree_fig.savefig(out / "tree.pdf")
            finally:
                plt.close(tree_fig)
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

    from ..plotting.cn_plotting import (
        draw_calls,
        validate_cn_opacity,
        validate_cn_palette,
    )
    from ..plotting.genomic_plot import (
        call_row_order,
        label_genome_axis,
        plot_layout,
    )

    validate_cn_palette(calls, cn_palette)
    validate_cn_opacity(cn_opacity)

    selected = calls.region_mask(region_filter=region_filter)
    b = calls.prepared.bundle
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
    layout = plot_layout(
        b.grid, selected, regions_only=regions_only, region_filter=region_filter
    )
    handles, description = draw_calls(
        ax, calls, order, selected, layout, cn_palette=cn_palette, cn_opacity=cn_opacity
    )
    label_genome_axis(ax, layout)
    ax.set_title(
        ("Clone-conditioned · " if "clone_borrowing" in calls.metadata else "")
        + f"Shared-boundary calls · {region_filter} regions"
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
