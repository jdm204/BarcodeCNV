"""Shared physical axes for descriptive clone votes and original barcode calls."""

import numpy as np


def plot_clone_summary(
    summary,
    *,
    region_filter=None,
    cn_palette=None,
    cn_opacity="posterior",
    regions_only=True,
):
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb

    from .cn_plotting import (
        _palette,
        _symbols,
        draw_calls,
        validate_cn_opacity,
        validate_cn_palette,
    )
    from .genomic_plot import (
        RegionLayout,
        genome_layout,
        label_genome_axis,
        marker_heatmap,
    )
    from .plotting import COLORS

    original = summary.original
    calls = original.calls
    e = calls.assess_regions()
    b = calls.discovery.prepared.bundle
    if cn_palette is None:
        cn_palette = "cn_allele_symbols" if calls.kind == "dual" else "simple"
    validate_cn_palette(calls, cn_palette)
    validate_cn_opacity(cn_opacity)
    region_filter = (
        original.metadata.get("region_filter", "supported")
        if region_filter is None
        else region_filter
    )
    selected = calls.region_mask(region_filter=region_filter)
    layout = RegionLayout(b.grid, selected) if regions_only else genome_layout(b.grid)
    groups = original.groups
    cells = np.bincount(b.membership, minlength=len(groups))
    display_groups = list(summary.groups) + ([0] if 0 in groups else [])
    order = np.array(
        [
            i
            for g in display_groups
            for i in sorted(
                np.flatnonzero(groups == g), key=lambda i: (-cells[i], b.barcodes[i])
            )
        ],
        dtype=int,
    )
    n = len(summary.groups)
    fig, axs = plt.subplots(
        3,
        1,
        figsize=(22, max(9, len(order) * 0.22 + n * 0.6 + 3)),
        height_ratios=[max(n, 2), max(n, 2), max(len(order), 4)],
        layout="constrained",
    )
    shares = summary.vote_shares
    if calls.kind == "dual":
        pairs = tuple(tuple(map(int, label.split("+"))) for label in e.state_labels)
        allele_state = np.nan_to_num(shares).argmax(-1)
        allele_support = np.nan_to_num(shares).max(-1)
    if cn_palette == "simple":
        keys = [
            f"{max(s.h1, s.h2)}+{min(s.h1, s.h2)}"
            if calls.kind == "dual"
            else str(s.total_cn)
            for s in calls.model.states
        ]
        classes = [
            calls.model.state_classes[keys.index(label)] for label in e.state_labels
        ]
        shares = np.stack(
            [
                shares[..., np.asarray(classes) == i].sum(-1)
                for i in range(len(calls.model.class_names))
            ],
            axis=-1,
        )
        colors = np.array([to_rgb(c) for c in COLORS[: shares.shape[-1]]])
    else:
        pairs = tuple(tuple(map(int, label.split("+"))) for label in e.state_labels)
        colors = _palette(pairs, cn_palette)
    state = np.nan_to_num(shares).argmax(-1)
    strength = np.nanmax(np.where(np.isfinite(shares), shares, -np.inf), axis=-1)
    strength = np.where(np.isfinite(strength), strength, 0)
    rgb = 1 - strength[..., None] * (1 - colors[state])
    rgb[summary.information_weight == 0] = [0.87, 0.87, 0.87]
    genes = b.gene_markers
    expanded = np.full((n, len(genes), 3), 0.87)
    information = np.full((n, len(genes)), np.nan)
    symbol_state = np.zeros((n, len(genes)), int)
    symbol_support = np.zeros((n, len(genes)))
    for r, (a, z) in enumerate(zip(e.marker_starts, e.marker_stops)):
        ix = (genes >= a) & (genes < z) & selected[genes]
        expanded[:, ix] = rgb[:, r, None]
        information[:, ix] = summary.information_weight[:, r, None]
        if calls.kind == "dual":
            symbol_state[:, ix] = allele_state[:, r, None]
            symbol_support[:, ix] = np.where(
                summary.information_weight[:, r, None] > 0,
                allele_support[:, r, None],
                0,
            )
    if n:
        marker_heatmap(axs[0], expanded, b.grid, genes, layout)
        if calls.kind == "dual":
            _symbols(
                axs[0], b, layout, selected[genes], pairs, symbol_state, symbol_support
            )
        artist = marker_heatmap(
            axs[1],
            information,
            b.grid,
            genes,
            layout,
            cmap=plt.get_cmap("cividis").with_extremes(bad="#dddddd"),
            vmin=0,
            vmax=max(1, max(sum(groups == g) for g in summary.groups)),
        )
        if artist is not None:
            fig.colorbar(
                artist,
                ax=axs[1],
                label="Sum of informativeness weights",
                fraction=0.015,
                pad=0.005,
            )
        for ax in axs[:2]:
            ax.set_yticks(
                range(n),
                [f"G{g} ({sum(groups == g)} barcodes)" for g in summary.groups],
                fontsize=9,
            )
            for cut in np.arange(n - 1) + 0.5:
                ax.axhline(cut, color="black", lw=0.4)
    else:
        for ax in axs[:2]:
            ax.text(0.5, 0.5, "No assigned groups", ha="center", transform=ax.transAxes)
            ax.set_yticks([])
    handles, description = draw_calls(
        axs[2],
        calls,
        order,
        selected,
        layout,
        cn_palette=cn_palette,
        cn_opacity=cn_opacity,
    )
    axs[2].set_yticks(
        range(len(order)),
        [
            f"{'U' if groups[i] == 0 else 'G' + str(groups[i])} | {b.barcodes[i]} ({cells[i]})"
            for i in order
        ],
        fontsize=8,
    )
    for cut in np.cumsum([sum(groups == g) for g in display_groups])[:-1] - 0.5:
        axs[2].axhline(cut, color="black", lw=0.4)
    axs[0].set_title(
        "Clone summary · original likelihood soft votes weighted by informativeness\nColour = leading state; opacity = vote share, not a clone posterior",
        loc="left",
    )
    axs[1].set_title(
        "Contributing information · each barcode contributes 0–1; not cell-count weighting",
        loc="left",
    )
    axs[2].set_title(
        f"Original barcode calls · no borrowing or forced agreement\n{description}",
        loc="left",
    )
    for ax in axs:
        label_genome_axis(ax, layout)
    for ax in axs[:2]:
        ax.tick_params(axis="x", labelbottom=False)
        ax.set_xlabel("")
    fig.legend(handles=handles, loc="outside lower center", ncol=min(len(handles), 8))
    return fig
