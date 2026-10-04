"""Production figures use observed data and fitted summaries, never CN truth."""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

from .genomic_plot import (
    MISSING_COLOR,
    genome_layout,
    interval_heatmap,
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


def plot_run(result, path=None, signal=None, *, genome="hg38", chromosome_sizes=None):
    """Aligned modalities: largest clones/barcodes first, unresolved last."""
    data = result.bundle
    order = barcode_order(result.groups, result.cells)
    labels = result.groups[order]
    p = result.fit.classes[order]
    rgb = _cn_colors(p)
    layout = genome_layout(data.grid, genome=genome, chromosome_sizes=chromosome_sizes)
    panels = [
        (
            "Self-relative smoothed expression",
            result.self_expression[:, order].T,
            "RdBu_r",
            "Relative expression (log2)",
            "genes",
        ),
        (
            "External-reference smoothed expression",
            result.external_expression[:, order].T,
            "RdBu_r",
            "Relative expression (log2)",
            "genes",
        ),
    ]
    hf = getattr(result, "hf_features", None)
    if hf is not None:
        values = hf["x"][:, order].T.copy()
        values[hf["coverage"][:, order].T == 0] = np.nan
        panels.append(
            (
                f"Smoothed haplotype fraction ({hf['window_bp'] / 1e6:g} Mb windows)",
                values,
                "PuOr_r",
                "2 × HF − 1, centered across barcodes",
                "hf",
            )
        )
    cn_title = (
        "CN state; saturation = probability with CN and phase jointly integrated"
        if result.fit.posterior.model.evidence_kind == "dual"
        and result.fit.posterior.phase.ndim == 2
        else "CN state; saturation = conditional probability"
    )
    cn_title = "Barcode " + cn_title
    cn_title += f"; gain/loss relative to {result.fit.posterior.model.baseline_ploidy}N"
    panels.append((cn_title, rgb, None, None, "markers"))
    regrouping = getattr(result, "grouping_stability", None)
    calls = result.group_calls
    barcode_height = max(3.3, len(order) * 0.13)
    group_height = max(1.5, len(calls.groups) * 0.3)
    fig, axes = plt.subplots(
        len(panels) + 1,
        2,
        figsize=(15, barcode_height * len(panels) + group_height),
        gridspec_kw={
            "width_ratios": [1, 0.075 if regrouping is not None else 0.022],
            "height_ratios": [barcode_height] * len(panels) + [group_height],
        },
        layout="constrained",
        squeeze=False,
    )
    cn_support = (
        result.clone_calls is not None and result.clone_calls.method != "expression"
    )
    support_title = (
        "Conditional\nsplit stability\n0.5–1.0"
        if cn_support and result.clone_calls.evidence.startswith("self_expression")
        else "Conditional\nsupport\n0.5–1.0"
        if cn_support
        else "Split\nstability\n0.5–1.0"
    )
    stability = (
        result.clone_calls.stability.copy()
        if cn_support
        else np.minimum(result.weighted["stability"], result.core["stability"])
    )
    if getattr(result, "hf_stability", None) is not None:
        stability = np.minimum(stability, result.hf_stability)
    stability[result.groups == 0] = np.nan
    stability = stability[order]
    strip_values = stability[:, None]
    if regrouping is not None:
        strip_values = np.column_stack(
            (
                regrouping.assignment_rate,
                regrouping.membership_stability,
            )
        )[order]
        support_title = "Regrouping (%)\nAny / Original"
    barcodes = [f"{data.barcodes[b]}  ({result.cells[b]} cells)" for b in order]
    for (ax, strip), (title, values, cmap, colorlabel, geometry) in zip(axes, panels):
        options = dict(cmap=cmap, **_symmetric_limits(values)) if cmap else {}
        if geometry == "hf":
            chrom = [c for c, _ in hf["regions"]]
            left = np.array([i for _, i in hf["regions"]]) * hf["stride_bp"]
            im = interval_heatmap(
                ax, values, chrom, left, left + hf["stride_bp"], layout, **options
            )
        else:
            markers = (
                data.gene_markers if geometry == "genes" else np.arange(len(data.grid))
            )
            im = marker_heatmap(ax, values, data.grid, markers, layout, **options)
        if cmap:
            fig.colorbar(
                im, ax=ax, location="bottom", shrink=0.35, pad=0.02, label=colorlabel
            )
        ax.set_title(title, fontsize=12)
        label_genome_axis(ax, layout, coordinate_axis=ax is axes[0, 0])
        ax.set_yticks(np.arange(len(order)), barcodes, fontsize=7)
        strip.imshow(
            strip_values,
            aspect="auto",
            cmap=plt.get_cmap("Greys").with_extremes(bad=MISSING_COLOR),
            vmin=0 if regrouping is not None else 0.5,
            vmax=1,
            interpolation="nearest",
        )
        strip.set_title(support_title, fontsize=8)
        strip.set_xticks([])
        strip.set_yticks([])
        if regrouping is not None:
            for row, values in enumerate(strip_values):
                for column, value in enumerate(values):
                    strip.text(
                        column,
                        row,
                        f"{value:.0%}" if np.isfinite(value) else "—",
                        ha="center",
                        va="center",
                        fontsize=6,
                        color="white"
                        if np.isfinite(value) and value > 0.6
                        else "black",
                    )
        for target in (ax, strip):
            for boundary in np.flatnonzero(labels[1:] != labels[:-1]) + 0.5:
                target.axhline(boundary, color="black", linewidth=0.8)
        for group in dict.fromkeys(labels):
            ix = np.flatnonzero(labels == group)
            strip.text(
                1.1,
                ix.mean(),
                "Unresolved" if group == 0 else f"G{group}",
                fontsize=8,
                va="center",
                transform=strip.get_yaxis_transform(),
            )
    ax, strip = axes[-1]
    strip.set_axis_off()
    if len(calls.groups):
        group_order = barcode_order(calls.groups, calls.cells)
        marker_heatmap(
            ax,
            _cn_colors(calls.pooled[group_order]),
            data.grid,
            np.arange(len(data.grid)),
            layout,
        )
        ax.set_yticks(
            np.arange(len(group_order)),
            [
                f"G{calls.groups[i]} ({calls.barcodes[i]} barcodes, {calls.cells[i]} cells)"
                for i in group_order
            ],
            fontsize=8,
        )
        for boundary in np.arange(len(group_order) - 1) + 0.5:
            ax.axhline(boundary, color="black", linewidth=0.8)
        label_genome_axis(ax, layout)
    else:
        ax.text(
            0.5,
            0.5,
            "No resolved groups; barcode CN calls remain available.",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_axis_off()
    ax.set_title(
        "Group pseudobulk CN calls; saturation = conditional probability"
        "\nFinal membership; unresolved barcodes excluded",
        fontsize=11,
    )
    fig.legend(
        handles=[
            Patch(facecolor=c, label=n)
            for i, (c, n) in enumerate(
                zip(COLORS, result.fit.posterior.model.class_labels)
            )
            if i in result.fit.posterior.model.state_classes
        ]
        + [Patch(facecolor=MISSING_COLOR, label="No displayed data")],
        loc="outside lower center",
        ncol=5,
        fontsize=10,
        frameon=False,
    )
    title = (
        "BarcodeCNV: expression, haplotype fractions and conditional CN inference"
        if hf is not None
        else "BarcodeCNV: expression and conditional CN inference"
    )
    if regrouping is not None:
        title += (
            f"\n{regrouping.replicates} full regroupings; membership cutoff "
            f"{regrouping.minimum_membership:.0%}; empirical stability, not clone probability"
        )
    if signal is not None:
        title += (
            f"\nBarcode signal permutation p = {signal.pvalue:.4g}"
            if signal.pvalue is not None
            else "\nBarcode signal: not assessable with fewer than two lineage barcodes"
        )
    fig.suptitle(title, fontsize=14)
    return _finish(fig, path, bbox_inches="tight", facecolor="white")


def plot_grouping_stability(result):
    """Pairwise frequencies with unresolved outcomes explicit in the denominator."""
    stability = result.grouping_stability
    order = barcode_order(stability.original_groups, result.cells)
    groups = stability.original_groups[order]
    names = [f"{stability.barcodes[i]} ({result.cells[i]} cells)" for i in order]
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


def plot_hf(result, *, chromosome_sizes=None):
    """HF display uses fitted pooled orientation, independent of grouping choices."""
    from .bootstrap import aggregate_cells
    from .haplotypes import (
        BASE_BIN_BP,
        WINDOW_BP,
        WINDOW_RADIUS,
        region_counts,
        window_smoother,
    )

    if not len(result.bundle.loci):
        raise ValueError("no allele observations are available to plot")
    hf = result.hf_features
    if hf is None:
        a, b, regions = region_counts(
            result.bundle, result.fit.pooled_fit.final_phase.phase, BASE_BIN_BP
        )
        members = [
            np.flatnonzero(result.bundle.membership == i)
            for i in range(len(result.bundle.barcodes))
        ]
        aa, bb = aggregate_cells(a, members), aggregate_cells(b, members)
        smoother = window_smoother(regions, WINDOW_RADIUS)
        values = 2 * (smoother @ (aa + 0.5)) / (smoother @ (aa + bb + 1)) - 1
        values -= np.median(values, axis=1, keepdims=True)
        hf = dict(
            x=values,
            coverage=smoother @ (aa + bb),
            regions=regions,
            stride_bp=BASE_BIN_BP,
            window_bp=WINDOW_BP,
        )
    order = barcode_order(result.groups, result.cells)
    values = hf["x"][:, order].T.copy()
    values[hf["coverage"][:, order].T == 0] = np.nan
    layout = genome_layout(
        result.bundle.grid,
        genome=result.prepared.genome if result.prepared else "hg38",
        chromosome_sizes=chromosome_sizes,
    )
    fig, ax = plt.subplots(
        figsize=(15, max(3.3, len(order) * 0.13)), layout="constrained"
    )
    left = np.array([i for _, i in hf["regions"]]) * hf["stride_bp"]
    im = interval_heatmap(
        ax,
        values,
        [c for c, _ in hf["regions"]],
        left,
        left + hf["stride_bp"],
        layout,
        cmap="PuOr_r",
        **_symmetric_limits(values),
    )
    label_genome_axis(ax, layout, coordinate_axis=True)
    ax.set_yticks(
        np.arange(len(order)),
        [f"{result.bundle.barcodes[i]}  ({result.cells[i]} cells)" for i in order],
        fontsize=7,
    )
    groups = result.groups[order]
    for boundary in np.flatnonzero(groups[1:] != groups[:-1]) + 0.5:
        ax.axhline(boundary, color="black", linewidth=0.8)
    ax.set_title("Smoothed haplotype fraction; conditional pooled phase alignment")
    fig.colorbar(
        im,
        ax=ax,
        location="bottom",
        shrink=0.35,
        label="2 × HF − 1, centered across barcodes",
    )
    return fig
