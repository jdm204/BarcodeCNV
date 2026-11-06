"""Production figures use observed data and fitted summaries, never CN truth."""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

from .genomic_plot import (
    MISSING_COLOR,
    genome_layout,
    label_genome_axis,
    marker_heatmap,
)
from .grouping import barcode_order

COLORS = ("#43a58e", "#ec861b", "#3e70b7", "#a454a0")


def _cn_colors(probabilities):
    """Use the same class colours and probability saturation at both levels."""
    p = np.asarray(probabilities)
    colors = np.asarray([to_rgb(c) for c in COLORS])[p.argmax(-1)]
    alpha = np.clip((p.max(-1) - 1 / p.shape[-1]) / (1 - 1 / p.shape[-1]), 0, 1)
    return 1 - alpha[:, :, None] * (1 - colors)


def _symmetric_limits(values):
    """Centre signed data on zero and cover every finite value in the panel."""
    finite = np.asarray(values)[np.isfinite(values)]
    limit = float(np.max(np.abs(finite))) if finite.size else 0.0
    # Matplotlib needs a nonzero range for empty or uniformly zero panels.
    limit = limit or 1.0
    return dict(vmin=-limit, vmax=limit)


def _finish(fig, path, **options):
    """Return an open figure for notebooks; close only figures saved by this call."""
    if path is not None:
        try:
            fig.savefig(path, dpi=220, **options)
        finally:
            plt.close(fig)
    return fig


def plot_group_calls(bundle, calls, path=None, *, genome="hg38", chromosome_sizes=None):
    """Separate descriptive consensus, model probability, and member conflict."""
    if not len(calls.groups):
        fig, ax = plt.subplots(figsize=(10, 3), layout="constrained")
        ax.text(
            0.5,
            0.5,
            "No resolved groups; barcode CN calls remain available.",
            ha="center",
            va="center",
        )
        ax.set_axis_off()
    else:
        order = barcode_order(calls.groups, calls.cells)
        markers = np.arange(len(bundle.grid))
        layout = genome_layout(
            bundle.grid, genome=genome, chromosome_sizes=chromosome_sizes
        )
        labels = [
            f"G{g} ({b} barcodes, {n} cells)"
            for g, b, n in zip(
                calls.groups[order], calls.barcodes[order], calls.cells[order]
            )
        ]
        fig, panels = plt.subplots(
            4,
            2,
            figsize=(16, max(1.8, len(labels) * 0.3) * 4),
            layout="constrained",
            gridspec_kw={"width_ratios": [1, 0.025]},
            squeeze=False,
        )
        axes, colorbars = panels[:, 0], panels[:, 1]
        for ax in colorbars[:2]:
            ax.set_visible(False)
        for ax, p, title in zip(
            axes[:2],
            (calls.consensus[order][:, markers], calls.pooled[order][:, markers]),
            (
                "Cell-weighted barcode consensus; saturation = weighted state probability",
                "Group pseudobulk CN/phase model; saturation = conditional state probability",
            ),
        ):
            marker_heatmap(ax, _cn_colors(p), bundle.grid, markers, layout)
            ax.set_title(title, fontsize=11)
        for ax, cax, values, title in zip(
            axes[2:],
            colorbars[2:],
            (
                calls.uncertain_cell_fraction[order],
                calls.pooled_conflict_cell_fraction[order],
            ),
            (
                f"Cells in uncertain barcodes (maximum barcode state probability < {calls.confident_threshold:g})",
                "Cells in confidently conflicting barcodes (different class from pooled group call)",
            ),
        ):
            im = marker_heatmap(
                ax, values, bundle.grid, markers, layout, cmap="Reds", vmin=0, vmax=1
            )
            fig.colorbar(im, cax=cax, label="Cell fraction")
            ax.set_title(title, fontsize=11)
        for ax in axes:
            ax.set_yticks(np.arange(len(labels)), labels, fontsize=9)
            label_genome_axis(ax, layout, coordinate_axis=ax is axes[0])
            for boundary in np.arange(len(labels) - 1) + 0.5:
                ax.axhline(boundary, color="black", linewidth=0.8)
        fig.legend(
            handles=[
                Patch(facecolor=c, label=n)
                for i, (c, n) in enumerate(zip(COLORS, calls.model.class_labels))
                if i in calls.model.state_classes
            ]
            + [Patch(facecolor=MISSING_COLOR, label="No displayed data")],
            loc="outside lower center",
            ncol=5,
            frameon=False,
        )
        fig.suptitle(
            "Group CN reporting: fixed membership; noise fitted to group pseudobulks; unresolved barcodes excluded",
            fontsize=13,
        )
    return _finish(fig, path, bbox_inches="tight", facecolor="white")


def plot_signal(result, path=None):
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    null = result.null_scores
    if len(null):
        ax.hist(
            null[:, 0],
            bins=min(30, max(5, int(np.sqrt(len(null))))),
            color="#8ba8bd",
            label="Shuffled cell–barcode labels",
        )
        ax.axvline(
            result.scores.joint,
            color="#b54236",
            linewidth=2,
            label="Observed labels",
        )
        ax.set_title(
            f"Barcode-associated regional signal: permutation p = {result.pvalue:.4g}"
        )
        ax.legend(fontsize=9)
    else:
        ax.text(
            0.5,
            0.5,
            "Not assessable: fewer than two lineage barcodes",
            ha="center",
            va="center",
            transform=ax.transAxes,
            wrap=True,
        )
    ax.set(xlabel="Regional count statistic", ylabel="Permutations")
    return _finish(fig, path)


def plot_grouping_stability(stability, cells):
    """Plot a GroupingStability with cell counts in its stored barcode order.

    Unresolved outcomes remain explicit in pairwise frequency denominators.
    """
    order = barcode_order(stability.original_groups, cells)
    groups = stability.original_groups[order]
    names = [f"{stability.barcodes[i]} ({cells[i]} cells)" for i in order]
    fig, axes = plt.subplots(1, 2, figsize=(17, 9), layout="constrained")
    for ax, values, title in zip(
        axes,
        (stability.co_grouping, stability.conditional_co_grouping),
        (
            "Same resolved group / all regroupings\nDiagonal = fraction assigned",
            "Same group / regroupings where both assigned\nSeparates switching from abstention",
        ),
    ):
        image = ax.imshow(
            values[np.ix_(order, order)],
            vmin=0,
            vmax=1,
            interpolation="nearest",
            cmap=plt.get_cmap("viridis").with_extremes(bad=MISSING_COLOR),
        )
        ax.set_xticks(
            np.arange(len(order)),
            [stability.barcodes[i] for i in order],
            rotation=90,
            fontsize=7,
        )
        ax.set_yticks(np.arange(len(order)), names, fontsize=7)
        for boundary in np.flatnonzero(np.diff(groups)) + 0.5:
            ax.axhline(boundary, color="white", linewidth=0.8)
            ax.axvline(boundary, color="white", linewidth=0.8)
        ax.set_title(title, fontsize=11)
        fig.colorbar(
            image,
            ax=ax,
            location="bottom",
            shrink=0.8,
            label="Fraction of regroupings",
            pad=0.02,
        )
    counts = np.array([len(set(row) - {0}) for row in stability.replicate_groups])
    sizes, frequencies = np.unique(counts, return_counts=True)
    description = "; ".join(
        f"{n} groups: {k}/{len(counts)}" for n, k in zip(sizes, frequencies)
    )
    fig.suptitle(
        "Whole-cell bootstrap grouping stability (not clone posterior probabilities)\n"
        + description
        + "\nOrder and boundaries show the original groups before stability filtering",
        fontsize=13,
    )
    return fig
