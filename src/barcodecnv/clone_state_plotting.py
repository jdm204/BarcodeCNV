"""Explicit shared clone calls, with uncertainty and local model tensions."""

import numpy as np


def plot_clone_states(
    result, *, chromosome=None, barcode_labels=None, region_filter="nonclonal"
):
    """Plot assessed intervals at proportional genomic widths.

    The default keeps intervals with differing clone MAP states. All assessed
    intervals remain available with region_filter="all". Returns a caller-owned
    figure. Gaps between displayed intervals are omitted.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.lines import Line2D

    e = result.original.calls.assess_regions()
    if region_filter not in ("nonclonal", "all"):
        raise ValueError("region_filter must be nonclonal or all")
    regions = [
        i for i, c in enumerate(e.chromosomes) if chromosome is None or c == chromosome
    ]
    if chromosome is not None and not regions:
        raise ValueError(f"no assessed intervals for {chromosome}")
    if region_filter == "nonclonal":
        winners = result.probabilities.argmax(-1)
        regions = [r for r in regions if len(set(winners[:, r])) > 1]
    n, k = len(result.groups), len(regions)
    fig, axes = plt.subplots(
        2, 1, figsize=(max(10, 0.66 * k + 4), max(6, 0.8 * n + 3)), sharex=True
    )
    fig.subplots_adjust(left=0.25, right=0.91, bottom=0.25, top=0.87, hspace=0.35)
    fig.suptitle("Shared clone-state calls", fontsize=18, fontweight="bold")
    fig.text(
        0.25,
        0.92,
        "Fixed clone membership · original regional likelihoods",
        fontsize=10,
    )
    if not n or not k:
        for ax in axes:
            ax.text(
                0.5,
                0.5,
                "No intervals match the requested view",
                ha="center",
                transform=ax.transAxes,
            )
            ax.set_axis_off()
        return fig
    p = result.probabilities[:, regions]
    states = np.asarray(e.state_labels)[p.argmax(-1)]
    total = np.array([[sum(map(int, s.split("+"))) for s in row] for row in states])
    max_cn = max(6, int(total.max()))
    base = plt.get_cmap("RdBu_r")
    colors = [
        "#252525",
        "#5794c6",
        "#f4f4f4",
        "#f4c68a",
        "#e58c58",
        "#c84b40",
        "#8c243b",
    ]
    colors.extend(base(v) for v in np.linspace(0.85, 1, max(0, max_cn - 6)))
    cmap = ListedColormap(colors)
    widths = (e.ends[regions] - e.starts[regions]) / 1e6
    edges = np.r_[0, np.cumsum(widths)]
    centers = (edges[:-1] + edges[1:]) / 2
    row_edges = np.arange(n + 1) - 0.5
    artist = axes[0].pcolormesh(
        edges,
        row_edges,
        total,
        cmap=cmap,
        norm=BoundaryNorm(np.arange(max_cn + 2) - 0.5, cmap.N),
        shading="flat",
    )
    cb = fig.colorbar(
        artist, ax=axes[0], pad=0.02, fraction=0.025, ticks=range(max_cn + 1)
    )
    cb.set_label("Total CN")
    support = p.max(-1)
    artist = axes[1].pcolormesh(
        edges, row_edges, support, cmap="YlGnBu", vmin=0, vmax=1, shading="flat"
    )
    cb = fig.colorbar(artist, ax=axes[1], pad=0.02, fraction=0.025)
    cb.set_label("Conditional support")
    lookup = result.table().set_index(["group", "region_id"])
    labels = barcode_labels or {}
    row_labels = []
    for y, group in enumerate(result.groups):
        members = [b for b, g in zip(e.barcodes, result.original.groups) if g == group]
        label = (
            f"Clone {group} · {len(members)} barcode{'s' if len(members) != 1 else ''}"
        )
        if barcode_labels is not None:
            names = [labels.get(b, b) for b in members]
            label += "\n" + ", ".join(names)
        row_labels.append(label)
        for j, r in enumerate(regions):
            text_size = min(10, 220 * widths[j] / edges[-1])
            axes[0].text(
                centers[j],
                y,
                states[y, j],
                ha="center",
                va="center",
                fontsize=max(4, text_size),
                visible=text_size >= 5,
                color="white"
                if total[y, j] in (0, 5, 6) or total[y, j] > 6
                else "#172033",
            )
            axes[1].text(
                centers[j],
                y,
                ">99%" if support[y, j] > 0.99 else f"{support[y, j]:.0%}",
                ha="center",
                va="center",
                fontsize=max(4, text_size - 1),
                visible=text_size >= 6,
                color="white" if support[y, j] > 0.65 else "#172033",
            )
            if lookup.loc[(group, f"R{r + 1:03d}"), "conflict_count"]:
                axes[0].plot(
                    centers[j],
                    y - 0.29,
                    marker="D",
                    markersize=5,
                    markerfacecolor="#ffc400",
                    markeredgecolor="black",
                    linestyle="none",
                )
    for ax in axes:
        ax.set_yticks(range(n), row_labels, fontsize=9)
        ax.set_ylim(n - 0.5, -0.5)
        ax.set_xlim(0, edges[-1])
        ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
        ax.grid(which="minor", axis="y", color="white", linewidth=1.5)
        ax.tick_params(which="minor", bottom=False, left=False)
    axes[0].set_title(
        "MAP state · major + minor copies"
        if result.kind == "dual"
        else "MAP total copy number",
        loc="left",
        fontsize=11,
    )
    axes[1].set_title(
        "Conditional state support",
        loc="left",
        fontsize=11,
    )
    axes[1].set_xticks(
        centers,
        [
            f"{e.chromosomes[r]}\n{e.starts[r] / 1e6:.1f}–{e.ends[r] / 1e6:.1f}"
            for r in regions
        ],
        rotation=75,
        ha="right",
        fontsize=8,
    )
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="D",
                color="none",
                markerfacecolor="#ffc400",
                markeredgecolor="black",
                label="Local model disagreement",
            )
        ],
        loc="lower left",
        bbox_to_anchor=(0.24, 0.055),
        frameon=False,
        fontsize=9,
    )
    fig.text(
        0.25,
        0.035,
        "Proportional genomic widths · coordinates in Mb · "
        + (
            "variable clone states"
            if region_filter == "nonclonal"
            else "all assessed intervals"
        )
        + (f" on {chromosome}" if chromosome else "")
        + " · gaps are omitted",
        fontsize=9,
    )
    return fig


def plot_clone_ascn(result, *, group=None, barcode_labels=None):
    """Genome-wide major/minor MAP copy numbers on a linear y axis.

    All assessed intervals are drawn at physical coordinates, including shared
    events. Unassessed spans remain blank. Supply group for an individual clone.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from .genomic_plot import GRCH38_LENGTHS, genome_layout

    if result.kind != "dual":
        raise ValueError("ASCN plotting requires dual evidence")
    if group is not None and group not in result.groups:
        raise ValueError(f"unknown clone group {group}")
    e = result.original.calls.assess_regions()
    bundle = result.original.calls.discovery.prepared.bundle
    layout = genome_layout(
        bundle.grid,
        genome=result.original.calls.discovery.prepared.genome,
        chromosome_sizes={**GRCH38_LENGTHS, "chrMT": 16569, "chrM": 16569},
    )
    chromosomes = list(layout)
    offsets = {c: value[0] for c, value in layout.items()}
    lengths = {c: value[1] for c, value in layout.items()}
    end = sum(lengths.values())
    groups = list(result.groups) if group is None else [group]
    fig, axes = plt.subplots(
        max(1, len(groups)),
        1,
        figsize=(16, max(3.5, 2.25 * len(groups) + 1.5)),
        sharex=True,
        squeeze=False,
    )
    axes = axes[:, 0]
    fig.subplots_adjust(left=0.07, right=0.985, top=0.88, bottom=0.14, hspace=0.55)
    fig.suptitle("Allele-specific clone copy numbers", fontsize=17, fontweight="bold")
    fig.legend(
        handles=[
            Line2D([], [], color="#be4b26", lw=3.5, label="Major copies"),
            Line2D([], [], color="#176a97", lw=3.5, label="Minor copies"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.965),
        ncol=2,
        frameon=False,
    )
    if not groups:
        axes[0].text(
            0.5, 0.5, "No assigned clones", ha="center", transform=axes[0].transAxes
        )
        axes[0].set_axis_off()
        return fig
    state_pairs = np.array(
        [list(map(int, label.split("+"))) for label in e.state_labels]
    )
    winners = state_pairs[result.probabilities.argmax(-1)]
    upper = max(3, int(winners.max()) + 1) if winners.size else 3
    for ax, g in zip(axes, groups):
        i = list(result.groups).index(g)
        for c in chromosomes:
            ax.axvline(offsets[c] / 1e6, color="#d4d9de", lw=0.6, zorder=0)
        for r, c in enumerate(e.chromosomes):
            x = (np.array([e.starts[r], e.ends[r]]) + offsets[c]) / 1e6
            major, minor = winners[i, r]
            ax.plot(
                x,
                [major + 0.07, major + 0.07],
                color="#be4b26",
                lw=3.5,
                solid_capstyle="butt",
            )
            ax.plot(
                x,
                [minor - 0.07, minor - 0.07],
                color="#176a97",
                lw=3.5,
                solid_capstyle="butt",
            )
        members = [b for b, gid in zip(e.barcodes, result.original.groups) if gid == g]
        title = f"Clone {g}"
        if barcode_labels is not None:
            title += " · " + ", ".join(barcode_labels.get(b, b) for b in members)
        else:
            title += f" · {len(members)} barcodes"
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylabel("Copies")
        ax.set_ylim(-0.25, upper)
        ax.set_yticks(range(upper + 1))
        ax.grid(axis="y", color="#eceff2", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xlim(0, end / 1e6)
    labelled = [c for c in chromosomes if lengths[c] >= 1e6]
    axes[-1].set_xticks(
        [(offsets[c] + lengths[c] / 2) / 1e6 for c in labelled],
        [c.removeprefix("chr") for c in labelled],
        fontsize=9,
    )
    axes[-1].set_xlabel("Chromosome · proportional genomic coordinates")
    fig.text(
        0.07,
        0.025,
        "Shared MAP states · display offsets ±0.07 copies · unassessed spans are blank",
        fontsize=9,
    )
    return fig
