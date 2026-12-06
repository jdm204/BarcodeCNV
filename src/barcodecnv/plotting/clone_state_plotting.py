"""Explicit shared clone calls, with uncertainty and local model tensions."""

import numpy as np

from ..genome import GRCH38_LENGTHS
from ..genome import is_mitochondrial as _is_mitochondrial
from .style import styled


def _build_genome_layout(result, *, chromosome=None, exclude_mitochondrial=True):
    """Build physical chromosome offsets (bp) matching plot_signals()."""
    from .genomic_plot import genome_layout

    calls = result.original.calls
    grid = calls.grid
    e = calls.assess_regions()
    try:
        full = genome_layout(
            grid,
            genome=calls.genome,
            chromosome_sizes=GRCH38_LENGTHS,
        )
    except ValueError:
        full = {}
        offset = 0
        chroms = np.asarray(grid.chrom)
        for c in dict.fromkeys(grid.chrom):
            end_bp = int(grid.end[chroms == c].max())
            seg_ix = [i for i, sc in enumerate(e.chromosomes) if sc == c]
            if seg_ix:
                end_bp = max(end_bp, int(np.max(e.ends[seg_ix])))
            full[c] = (offset, max(1, end_bp))
            offset += max(1, end_bp)

    if chromosome is not None:
        if chromosome not in full:
            raise ValueError(f"no assessed intervals for {chromosome}")
        return {chromosome: (0, full[chromosome][1])}

    filtered = {}
    offset = 0
    for c, (_, length) in full.items():
        if exclude_mitochondrial and _is_mitochondrial(c):
            continue
        filtered[c] = (offset, length)
        offset += length
    return filtered or full


def _state_total_and_loh(states, is_dual: bool, baseline_ploidy: int = 2):
    total = np.full(states.shape, -1, dtype=int)
    loh = np.zeros(states.shape, dtype=bool)
    symbolic = {
        "loss": max(0, baseline_ploidy - 1),
        "neutral": baseline_ploidy,
        "diploid": 2,
        "gain": baseline_ploidy + 1,
        "cn-loh": baseline_ploidy,
    }
    for y in range(states.shape[0]):
        for j in range(states.shape[1]):
            raw = states[y, j]
            if raw is None or (isinstance(raw, float) and np.isnan(raw)):
                continue
            text = str(raw).strip()
            if not text or text.lower() in ("nan", "none"):
                continue
            low = text.lower()
            if low in symbolic:
                total[y, j] = symbolic[low]
                if low == "cn-loh":
                    loh[y, j] = True
                continue
            try:
                parts = [int(v) for v in text.split("+")]
            except ValueError:
                continue
            t = sum(parts)
            total[y, j] = t
            if is_dual and len(parts) == 2 and min(parts) == 0 and t >= 2:
                loh[y, j] = True
    return total, loh


@styled(grid=False)
def plot_clone_states(
    result,
    *,
    chromosome=None,
    barcode_labels=None,
    region_filter=None,
    layout="genome",
    exclude_mitochondrial=True,
):
    """Plot shared clone-state calls with conditional support and conflict markers.

    ``layout="genome"`` (default) draws assessed segments on physical whole-genome
    chromosome coordinates aligned to ``plot_signals()`` (default
    ``region_filter="all"``). ``layout="regions"`` draws equal-width tiles for
    each displayed interval (default ``region_filter="nonclonal"``) so narrow
    variable regions and their labels remain legible without overlap.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle

    from .genomic_plot import MISSING_COLOR, interval_heatmap, label_genome_axis

    if layout not in ("genome", "regions"):
        raise ValueError("layout must be 'genome' or 'regions'")
    if region_filter is None:
        region_filter = "all" if layout == "genome" else "nonclonal"
    if region_filter not in ("nonclonal", "all"):
        raise ValueError("region_filter must be nonclonal or all")

    e = result.original.calls.assess_regions()
    assessed_mask = result.metadata.get("assessed_region_mask")
    clonal_suppressed = bool(result.metadata.get("clonal_calls_suppressed", False))
    regions = [
        i
        for i, c in enumerate(e.chromosomes)
        if (chromosome is None or c == chromosome)
        and (
            chromosome is not None
            or not exclude_mitochondrial
            or not _is_mitochondrial(c)
        )
    ]
    if chromosome is not None and not regions:
        raise ValueError(f"no assessed intervals for {chromosome}")
    if isinstance(assessed_mask, list) and len(assessed_mask) == len(e.starts):
        regions = [r for r in regions if assessed_mask[r]]

    from ..prep.sex_chromosomes import aggregate_haploid_posterior

    haploid_mask = result.metadata.get("haploid_region_mask")
    has_hap_mask = isinstance(haploid_mask, list) and len(haploid_mask) == len(e.starts)

    def _effective_states_and_support(reg_indices):
        p_sub = result.probabilities[:, reg_indices]
        st = np.asarray(e.state_labels)[p_sub.argmax(-1)].astype(object).copy()
        sup = p_sub.max(-1).astype(float).copy()
        if has_hap_mask:
            for j, r in enumerate(reg_indices):
                if haploid_mask[r]:
                    for y in range(st.shape[0]):
                        lbl, s_val, _ = aggregate_haploid_posterior(
                            p_sub[y, j], e.state_labels
                        )
                        st[y, j] = lbl
                        sup[y, j] = s_val
        return st, sup

    if region_filter == "nonclonal" and regions:
        eff_states, _ = _effective_states_and_support(regions)
        regions = [r for j, r in enumerate(regions) if len(set(eff_states[:, j])) > 1]

    n, k = len(result.groups), len(regions)
    if layout == "genome":
        figsize = (23, max(5.8, 0.55 * n + 3.8))
    else:
        figsize = (max(10, min(32, 0.72 * k + 4.5)), max(6.0, 0.72 * n + 3.8))
    fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True, layout="constrained")
    if not n or not k:
        empty_msg = (
            "No subclonal intervals to display"
            if clonal_suppressed and n
            else "No intervals match the requested view"
        )
        for ax in axes:
            ax.text(
                0.5,
                0.5,
                empty_msg,
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_axis_off()
        return fig

    is_dual = result.kind == "dual"
    states, support = _effective_states_and_support(regions)
    # Drive colour, text label, and colorbar from the exact physical copy number.
    total, is_loh = _state_total_and_loh(states, is_dual)
    max_cn = max(6, int(total.max()))
    colors = [
        "#252525",
        "#5794c6",
        "#f4f4f4",
        "#f4c68a",
        "#e58c58",
        "#c84b40",
        "#8c243b",
    ]
    extra = max(0, max_cn - 6)
    if extra > 0:
        dark_start = np.array([0x61, 0x12, 0x29], dtype=float) / 255.0
        dark_end = np.array([0x2A, 0x05, 0x11], dtype=float) / 255.0
        for t in np.linspace(0.0, 1.0, extra):
            rgb = dark_start * (1.0 - t) + dark_end * t
            colors.append(tuple(float(c) for c in rgb))
    cn_cmap = ListedColormap(colors).with_extremes(bad=MISSING_COLOR)
    cn_norm = BoundaryNorm(np.arange(max_cn + 2) - 0.5, cn_cmap.N)
    sup_cmap = plt.get_cmap("YlGnBu").with_extremes(bad=MISSING_COLOR)
    lookup = result.table().set_index(["group", "region_id"])

    labels = barcode_labels or {}
    row_labels = []
    for group in result.groups:
        members = [b for b, g in zip(e.barcodes, result.original.groups) if g == group]
        label = (
            f"Clone {group} · {len(members)} barcode{'s' if len(members) != 1 else ''}"
        )
        if barcode_labels is not None:
            names = [labels.get(b, b) for b in members]
            label += "\n" + ", ".join(names)
        row_labels.append(label)

    has_any_loh = bool(np.any(is_loh))
    has_any_conflict = False

    def _annotate_tile(
        y,
        x0,
        width,
        xc,
        j,
        group,
        r,
        *,
        draw_state: bool,
        draw_sup: bool,
        state_fs: float,
        sup_fs: float,
        marker_sz: float,
    ):
        nonlocal has_any_conflict
        if is_loh[y, j] and width > 0:
            axes[0].add_patch(
                Rectangle(
                    (x0, y - 0.5),
                    width,
                    1.0,
                    facecolor="#ddd0ee" if total[y, j] == 2 else "none",
                    edgecolor="#542788",
                    hatch="////",
                    linewidth=0.0,
                    alpha=0.8 if total[y, j] == 2 else 0.65,
                    zorder=2,
                )
            )
        if draw_state:
            axes[0].text(
                xc,
                y,
                states[y, j],
                ha="center",
                va="center",
                fontsize=state_fs,
                color="white"
                if total[y, j] in (0, 5, 6) or total[y, j] > 6
                else "#172033",
                zorder=3,
            )
        if draw_sup:
            axes[1].text(
                xc,
                y,
                ">99%" if support[y, j] > 0.99 else f"{support[y, j]:.0%}",
                ha="center",
                va="center",
                fontsize=sup_fs,
                color="white" if support[y, j] > 0.65 else "#172033",
                zorder=3,
            )
        if lookup.loc[(group, f"R{r + 1:03d}"), "conflict_count"]:
            has_any_conflict = True
            axes[0].plot(
                xc,
                y - 0.30,
                marker="D",
                markersize=marker_sz,
                markerfacecolor="#ffc400",
                markeredgecolor="black",
                markeredgewidth=0.6,
                linestyle="none",
                zorder=4,
            )

    if layout == "genome":
        chrom_layout = _build_genome_layout(
            result, chromosome=chromosome, exclude_mitochondrial=exclude_mitochondrial
        )
        seg_chroms = np.asarray([e.chromosomes[r] for r in regions])
        seg_left = np.asarray([e.starts[r] for r in regions], dtype=float)
        seg_right = np.asarray([e.ends[r] for r in regions], dtype=float)
        art0 = interval_heatmap(
            axes[0],
            total.astype(float),
            seg_chroms,
            seg_left,
            seg_right,
            chrom_layout,
            cmap=cn_cmap,
            norm=cn_norm,
        )
        art1 = interval_heatmap(
            axes[1],
            support,
            seg_chroms,
            seg_left,
            seg_right,
            chrom_layout,
            cmap=sup_cmap,
            vmin=0.0,
            vmax=1.0,
        )
        total_mb = sum(length for _, length in chrom_layout.values()) / 1e6
        min_state_frac = 0.011 if is_dual else 0.008
        for y, group in enumerate(result.groups):
            for j, r in enumerate(regions):
                ch = e.chromosomes[r]
                if ch not in chrom_layout:
                    continue
                offset, ch_len = chrom_layout[ch]
                x0 = (offset + float(e.starts[r])) / 1e6
                x1 = (offset + min(float(e.ends[r]), float(ch_len))) / 1e6
                w_mb = max(0.0, x1 - x0)
                frac = w_mb / total_mb if total_mb > 0 else 0.0
                _annotate_tile(
                    y,
                    x0,
                    w_mb,
                    0.5 * (x0 + x1),
                    j,
                    group,
                    r,
                    draw_state=frac >= min_state_frac,
                    draw_sup=frac >= 0.014,
                    state_fs=8 if frac >= 0.022 else 6.5,
                    sup_fs=7.5 if frac >= 0.025 else 6.0,
                    marker_sz=4.5,
                )
        for i_ax, ax in enumerate(axes):
            if chromosome is None:
                label_genome_axis(ax, chrom_layout)
                if i_ax == 0:
                    ax.set_xlabel("")
            else:
                if i_ax == 1:
                    ax.set_xlabel(f"{chromosome} position (Mb)")
                ax.set_xlim(0, total_mb)
    else:
        edges = np.arange(k + 1, dtype=float)
        centers = edges[:-1] + 0.5
        row_edges = np.arange(n + 1, dtype=float) - 0.5
        art0 = axes[0].pcolormesh(
            edges,
            row_edges,
            total,
            cmap=cn_cmap,
            norm=cn_norm,
            shading="flat",
        )
        art1 = axes[1].pcolormesh(
            edges,
            row_edges,
            support,
            cmap=sup_cmap,
            vmin=0.0,
            vmax=1.0,
            shading="flat",
        )
        for y, group in enumerate(result.groups):
            for j, r in enumerate(regions):
                _annotate_tile(
                    y,
                    edges[j],
                    1.0,
                    centers[j],
                    j,
                    group,
                    r,
                    draw_state=True,
                    draw_sup=True,
                    state_fs=8.5,
                    sup_fs=7.5,
                    marker_sz=5.0,
                )
        for ax in axes:
            ax.set_xlim(0, edges[-1])
            ax.set_xticks(edges, minor=True)
            ax.grid(which="minor", axis="x", color="white", linewidth=1.0)
        axes[1].set_xticks(
            centers,
            [
                f"{e.chromosomes[r]}\n{e.starts[r] / 1e6:.1f}–{e.ends[r] / 1e6:.1f}"
                for r in regions
            ],
            rotation=70,
            ha="right",
            fontsize=8,
        )
        axes[1].set_xlabel(
            "Equal-width intervals (Mb) · "
            + (
                "variable clone states"
                if region_filter == "nonclonal"
                else "all assessed intervals"
            )
            + (f" on {chromosome}" if chromosome else "")
        )

    if art0 is not None:
        cb0 = fig.colorbar(
            art0, ax=axes[0], pad=0.005, fraction=0.012, ticks=range(max_cn + 1)
        )
        cb0.set_label("Total CN")
    if art1 is not None:
        cb1 = fig.colorbar(art1, ax=axes[1], pad=0.005, fraction=0.012)
        cb1.set_label("Conditional support")

    for ax in axes:
        ax.set_yticks(range(n), row_labels, fontsize=9)
        ax.set_ylim(n - 0.5, -0.5)
        ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
        ax.grid(which="minor", axis="y", color="white", linewidth=1.4)
        ax.tick_params(which="minor", bottom=False, left=False)

    axes[0].set_title(
        "MAP state · major + minor copies" if is_dual else "MAP total copy number",
        loc="left",
        fontsize=11,
    )
    axes[1].set_title("Conditional state support", loc="left", fontsize=11)

    legend_handles = []
    if has_any_conflict:
        legend_handles.append(
            Line2D(
                [],
                [],
                marker="D",
                color="none",
                markerfacecolor="#ffc400",
                markeredgecolor="black",
                markersize=5.5,
                label="Local model disagreement",
            )
        )
    if is_dual and has_any_loh:
        legend_handles.append(
            Patch(
                facecolor="#ddd0ee",
                edgecolor="#542788",
                hatch="////",
                label="LOH (minor = 0, CN ≥ 2)",
            )
        )
    if layout == "genome":
        legend_handles.append(
            Patch(
                facecolor=MISSING_COLOR,
                edgecolor="none",
                label=(
                    "Clonal / non-varying interval (see clone_states)"
                    if clonal_suppressed
                    else "Outside displayed regions"
                ),
            )
        )
    if legend_handles:
        fig.legend(
            handles=legend_handles,
            loc="outside lower center",
            ncol=len(legend_handles),
            frameon=False,
            fontsize=9,
        )
    return fig


@styled(grid=True)
def plot_clone_ascn(result, *, group=None, barcode_labels=None):
    """Genome-wide major/minor MAP copy numbers on a linear y axis.

    All assessed intervals are drawn at physical coordinates, including shared
    events. Unassessed spans remain blank. Supply group for an individual clone.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from .genomic_plot import genome_layout

    if result.kind != "dual":
        raise ValueError("ASCN plotting requires dual evidence")
    if group is not None and group not in result.groups:
        raise ValueError(f"unknown clone group {group}")
    calls = result.original.calls
    e = calls.assess_regions()
    layout = genome_layout(
        calls.grid,
        genome=calls.genome,
        chromosome_sizes=GRCH38_LENGTHS,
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
    assessed_mask = result.metadata.get("assessed_region_mask")
    haploid_mask = result.metadata.get("haploid_region_mask")
    clonal_suppressed = bool(result.metadata.get("clonal_calls_suppressed", False))
    use_mask = (
        assessed_mask
        if (isinstance(assessed_mask, list) and len(assessed_mask) == len(e.starts))
        else None
    )
    use_haploid = (
        haploid_mask
        if (isinstance(haploid_mask, list) and len(haploid_mask) == len(e.starts))
        else None
    )
    displayed_winners = (
        winners[:, np.asarray(use_mask, dtype=bool)]
        if use_mask is not None
        else winners
    )
    upper = max(3, int(displayed_winners.max()) + 1) if displayed_winners.size else 3
    for ax, g in zip(axes, groups):
        i = list(result.groups).index(g)
        for c in chromosomes:
            ax.axvline(offsets[c] / 1e6, color="#d4d9de", lw=0.6, zorder=0)
        for r, c in enumerate(e.chromosomes):
            if use_mask is not None and not use_mask[r]:
                continue
            x = (np.array([e.starts[r], e.ends[r]]) + offsets[c]) / 1e6
            if use_haploid is not None and use_haploid[r]:
                from ..prep.sex_chromosomes import aggregate_haploid_posterior

                hap_lbl, _, _ = aggregate_haploid_posterior(
                    result.probabilities[i, r], e.state_labels
                )
                hap_cn = int(hap_lbl)
                ax.plot(
                    x,
                    [hap_cn, hap_cn],
                    color="#be4b26",
                    lw=3.5,
                    solid_capstyle="butt",
                )
            else:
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
        (
            "Subclonal shared MAP states (clonal calls disabled under self-reference) · display offsets ±0.07 copies · unassessed spans are blank"
            if clonal_suppressed
            else "Shared MAP states · display offsets ±0.07 copies · unassessed spans are blank"
        ),
        fontsize=9,
    )
    return fig
