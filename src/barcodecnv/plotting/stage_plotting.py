"""Observed signals displayed in exactly the inferred grouping order."""

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import LinearSegmentedColormap
from scipy.sparse import csr_matrix

from .style import styled


def hf_colormap(palette="symmetric"):
    """Symmetric highlights allele-ratio magnitude; signed preserves homolog orientation.

    Symmetric anchors: purple at 0/1, orange at 1/4 and 3/4, blue at
    1/3 and 2/3, white at 1/2. These are colour anchors, not CN assignments.
    """
    if palette == "signed":
        return colormaps["PuOr_r"].with_extremes(bad="#dddddd")
    if palette == "symmetric":
        return LinearSegmentedColormap.from_list(
            "hf_symmetric",
            [
                (0, "#542788"),
                (0.25, "#E69F00"),
                (1 / 3, "#0072B2"),
                (0.5, "#ffffff"),
                (2 / 3, "#0072B2"),
                (0.75, "#E69F00"),
                (1, "#542788"),
            ],
            N=1025,
        ).with_extremes(bad="#dddddd")
    raise ValueError("hf_palette must be 'signed' or 'symmetric'")


def _detection_lines(bundle, detection, layout):
    """Keep chromosome boundaries and omitted regions disconnected."""
    from .genomic_plot import RegionLayout

    if detection is None:
        return []
    chrom = np.asarray(bundle.grid.chrom)[bundle.gene_markers]
    x = np.asarray(bundle.grid.start)[bundle.gene_markers] - 1
    spans = (
        layout.segments
        if isinstance(layout, RegionLayout)
        else [(ch, ch, 0, length, offset) for ch, (offset, length) in layout.items()]
    )
    lines = []
    for _, ch, lo, hi, offset in spans:
        ix = np.flatnonzero(
            (chrom == ch) & (x >= lo) & (x < hi) & np.isfinite(detection)
        )
        if len(ix):
            ix = ix[np.argsort(x[ix])]
            lines.append(((x[ix] - lo + offset) / 1e6, detection[ix]))
    return lines


@styled(grid=False)
def plot_signals(
    result,
    *,
    hf_palette="symmetric",
    hf_fade_depth=15.0,
    region_filter=None,
    regions_only=True,
    external,
    detection,
    gene_log_shift,
    hf,
):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize, to_rgb

    from ..core.numerics.rna_nuisance import smooth_rna
    from .genomic_plot import (
        MISSING_COLOR,
        barcode_panel_height,
        call_row_order,
        interval_heatmap,
        label_barcode_axis,
        label_genome_axis,
        marker_heatmap,
        order_barcodes_by_group,
        plot_layout,
    )

    hf_cmap = hf_colormap(hf_palette)
    calls = result.calls
    if region_filter is None:
        region_filter = getattr(result, "metadata", {}).get(
            "region_filter", "supported"
        )
    selected = calls.region_mask(region_filter=region_filter)
    prepared_ev = calls._require_prepared("plot_signals")
    b = prepared_ev.bundle
    sp = calls.sex_provenance
    karyotype = sp.karyotype if sp is not None else None
    exclude_chroms = ("chrY", "Y") if karyotype in ("XX", "X0") else ()
    cells = np.bincount(b.membership, minlength=len(b.barcodes))
    groups = result.groups
    order, boundaries = order_barcodes_by_group(groups, cells, b.barcodes)
    if not np.any(groups):
        order = call_row_order(calls, mask=selected)
    pool = csr_matrix(
        (np.ones(len(b.cell_ids)), (np.arange(len(b.cell_ids)), b.membership)),
        shape=(len(b.cell_ids), len(b.barcodes)),
    )
    counts = (b.expression @ pool).toarray()
    library = np.asarray(b.libraries @ pool).ravel()
    chrom = np.asarray(b.grid.chrom)[b.gene_markers]
    layout = plot_layout(
        b.grid,
        selected,
        regions_only=regions_only,
        region_filter=region_filter,
        genome=calls.genome,
        exclude_chromosomes=exclude_chroms,
    )

    expr_panels = []
    titles = []

    def add_expression(title, reference, effect=None):
        values = smooth_rna(counts, reference[:, None] * library, effect, chrom)
        expr_panels.append(values)
        titles.append(f"{title} · 101-gene windows")

    if external is not None:
        title = "Observed expression · external reference"
        if prepared_ev.is_self_referenced:
            title += " (comparison only, grouping used self-reference)"
        add_expression(title, external)
    # Give each positive-depth barcode one vote, before any clonal anchoring.
    active = library > 0
    weights = np.zeros_like(library, dtype=float)
    weights[active] = 1 / (library[active] * active.sum())
    add_expression("Self-centred expression · equal barcode weights", counts @ weights)
    if gene_log_shift is not None:
        add_expression(
            "Model-adjusted expression · RNA only · shared changes may fade",
            b.reference_fractions,
            gene_log_shift,
        )
    lines = _detection_lines(b, detection, layout)
    dual = calls.kind == "dual"
    n_heat = len(expr_panels) + 2 * int(dual)
    row_h = barcode_panel_height(
        len(cells), per_row=0.19, min_height=4.0, max_height=7.5
    )
    heights = [row_h] * n_heat
    if lines:
        heights.append(2.3)
    fig = plt.figure(figsize=(23, sum(heights)), layout="constrained")
    gs = fig.add_gridspec(
        len(heights), 2, width_ratios=[1.0, 0.014], height_ratios=heights
    )
    axs = [fig.add_subplot(gs[0, 0])]
    for r_i in range(1, n_heat):
        axs.append(fig.add_subplot(gs[r_i, 0], sharex=axs[0]))
    caxs = [fig.add_subplot(gs[r_i, 1]) for r_i in range(n_heat)]
    cmap = plt.get_cmap("RdBu_r").with_extremes(bad="#dddddd")
    for ax, cax, values in zip(axs, caxs, expr_panels):
        display = np.any(np.isfinite(values), axis=0)
        artist = marker_heatmap(
            ax,
            values[order][:, display],
            b.grid,
            b.gene_markers[display],
            layout,
            cmap=cmap,
            vmin=-1,
            vmax=1,
        )
        if artist is not None:
            fig.colorbar(
                artist,
                cax=cax,
                extend="both",
                label="log₂ fold",
            )
        else:
            cax.set_axis_off()
    if dual:
        observed = "Observed haplotype fraction (HF)"
        if calls.shared_phase is not None:
            observed += " · supplied phase"
        adjusted = "Phase-adjusted HF · orientation from other barcodes"
        fading = hf_fade_depth is not None and hf_fade_depth > 0
        note = f"faded to grey < {hf_fade_depth:g} obs" if fading else "grey < 10 obs"
        for i, title in enumerate((observed, adjusted)):
            ax, cax = axs[len(expr_panels) + i], caxs[len(expr_panels) + i]
            if hf is None:
                marker_heatmap(
                    ax,
                    np.full((len(cells), len(b.gene_markers)), np.nan),
                    b.grid,
                    b.gene_markers,
                    layout,
                    cmap=hf_cmap,
                    vmin=0,
                    vmax=1,
                )
                cax.set_axis_off()
                titles.append(f"{title} · no allele observations")
                continue
            values = (hf.observed if i == 0 else hf.adjusted)[order]
            depth = hf.depth[order]
            values[depth < (1 if fading else 10)] = np.nan
            titles.append(f"{title} · 5 Mb bins · {note}")
            options = dict(cmap=hf_cmap, vmin=0, vmax=1)
            if fading:
                bg = np.array(to_rgb(MISSING_COLOR))
                rgb = hf_cmap(np.nan_to_num(values, nan=0.5))[..., :3]
                alpha = np.clip(depth / hf_fade_depth, 0.0, 1.0)
                alpha[~np.isfinite(values)] = 0.0
                values = (1 - alpha[..., None]) * bg + alpha[..., None] * rgb
                options = {}
            artist = interval_heatmap(
                ax, values, hf.chromosomes, hf.starts, hf.ends, layout, **options
            )
            if artist is None:
                cax.set_axis_off()
                continue
            cb = fig.colorbar(
                plt.cm.ScalarMappable(cmap=hf_cmap, norm=Normalize(0, 1)),
                cax=cax,
                label="HF = H1 / (H1 + H2)",
            )
            if hf_palette == "symmetric":
                cb.set_ticks([0.0, 0.25, 1 / 3, 0.5, 2 / 3, 0.75, 1.0])
                cb.set_ticklabels(["0", "1/4", "1/3", "1/2", "2/3", "3/4", "1"])
    for ax, title in zip(axs[:n_heat], titles):
        ax.set_title(title, loc="left")
        label_genome_axis(ax, layout)
        label_barcode_axis(ax, order, groups, calls.barcode_ids, cells, fontsize=7.5)
        for cut in boundaries:
            ax.axhline(cut, color="black", lw=0.4)
    if lines:
        ax = fig.add_subplot(gs[-1, 0], sharex=axs[0])
        ax.axhline(1.0, color="#64748B", ls="--", lw=0.9)
        for x, y in lines:
            ax.plot(x, y, color="#186464", lw=1.3, marker="." if len(x) == 1 else None)
        ax.set_ylim(0, max(2.1, max(y.max() for _, y in lines) * 1.1))
        ax.set_ylabel("Dosage ratio")
        ax.set_title(
            "Clonal gene-detection signal · all cells · reference-free · 101-gene median",
            loc="left",
        )
        label_genome_axis(ax, layout)
    sex_tag = (
        f" · sex {sp.karyotype} ({'inferred' if sp.sex_option == 'auto' else 'specified'})"
        if (sp is not None and sp.karyotype)
        else ""
    )
    fig.suptitle(
        f"{calls.kind.capitalize()} signals · baseline {calls.model.baseline_ploidy}N{sex_tag}",
        fontsize=13,
        fontweight="bold",
    )
    return fig


@styled(grid=False)
def plot_pooled_barcode_calls(
    result,
    *,
    composed=None,
    subclonal_states=None,
):
    """Plot clone-pooled per-barcode whole-genome CN calls (one row per barcode)."""
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Patch

    from ..core.cn_states import parse_cn_state
    from ..core.genome import normalize_chromosome
    from .genomic_plot import (
        barcode_panel_height,
        genome_layout_with_fallback,
        label_barcode_axis,
        label_genome_axis,
        order_barcodes_by_group,
    )
    from .style import (
        DISCRETE_CN_COLORS,
        LOH_EDGE_COLOR,
        LOH_FILL_COLOR,
        UNASSESSED_CN_COLOR,
        discrete_cn_color,
    )

    calls = result.calls
    barcodes = calls.barcodes
    cells = calls.barcode_cell_counts
    groups = result.groups
    order, boundaries = order_barcodes_by_group(groups, cells, barcodes)

    cn_colors = DISCRETE_CN_COLORS
    unassessed_color = UNASSESSED_CN_COLOR
    b0_plot = int(round(result._resolved_baseline_ploidy()))

    comp = (
        composed
        if composed is not None
        else getattr(result, "composed_clone_states", None)
    )
    sub_res = (
        subclonal_states
        if subclonal_states is not None
        else getattr(result, "subclonal_states", None)
    )
    if comp is None and np.any(groups > 0):
        # Resolve composed (or subclonal) pooled clone calls on demand so
        # plot_summary(pooled=True) is identical before and after result.save().
        try:
            states = result._resolve_derived_states(subclonal_states=sub_res)
            sub_res, comp = states.subclonal_states, states.composed
        except (ValueError, RuntimeError):
            comp = None
            if sub_res is None:
                try:
                    sub_res = result.call_clone_states()
                except (ValueError, RuntimeError):
                    sub_res = None
    if comp is not None and not comp.composed.empty:
        clone_df = comp.composed
    elif sub_res is not None and not sub_res.table().empty:
        clone_df = sub_res.table()
    else:
        clone_df = pd.DataFrame()

    layout = genome_layout_with_fallback(calls.grid, genome=calls.genome)

    norm_layout = {normalize_chromosome(ch): val for ch, val in layout.items()}

    # Pre-index per-clone intervals
    by_group: dict[int, list[tuple[str, float, float, object]]] = {}
    if not clone_df.empty:
        for row in clone_df.itertuples():
            g = int(row.group)
            by_group.setdefault(g, []).append(
                (
                    normalize_chromosome(str(row.chromosome)),
                    float(row.start),
                    float(row.end),
                    row.state,
                )
            )

    # Independent Stage-2 posteriors fallback for unassigned (group == 0) barcodes
    ind_labels, ind_post = result.barcode_segment_posteriors()
    segs = calls.segments

    n_rows = len(order)
    fig, ax = plt.subplots(
        figsize=(
            16,
            barcode_panel_height(
                n_rows, per_row=0.22, min_height=3.4, max_height=14.0, pad=1.4
            ),
        ),
        layout="constrained",
    )
    ax.set_facecolor("#FAFBFC")
    rasterize = n_rows > 60

    seen_cns: set[int] = set()
    has_loh = False
    has_unassessed = False
    rect_verts: list[list[tuple[float, float]]] = []
    rect_colors: list[str] = []
    loh_verts: list[list[tuple[float, float]]] = []
    loh_facecolors: list[tuple[float, float, float, float]] = []
    loh_edgecolors: list[tuple[float, float, float, float]] = []
    loh_fill_rgb = to_rgb(LOH_FILL_COLOR)
    loh_edge_rgb = to_rgb(LOH_EDGE_COLOR)

    # Merge contiguous rows belonging to the same assigned clone into single
    # block polygons instead of adding one Rectangle per barcode × interval.
    y_cursor = 0
    while y_cursor < n_rows:
        bi = int(order[y_cursor])
        g = int(groups[bi])
        if g > 0 and g in by_group:
            y_end = y_cursor + 1
            while y_end < n_rows and int(groups[int(order[y_end])]) == g:
                y_end += 1
            intervals = by_group[g]
        else:
            y_end = y_cursor + 1
            intervals = []
            for r_i, seg in enumerate(segs.itertuples()):
                st_lbl = (
                    ind_labels[int(np.argmax(ind_post[bi, r_i]))]
                    if r_i < ind_post.shape[1]
                    else None
                )
                intervals.append(
                    (
                        normalize_chromosome(str(seg.chromosome)),
                        float(seg.start),
                        float(seg.end),
                        st_lbl,
                    )
                )
        y0, y1 = y_cursor - 0.5, y_end - 0.5
        for ch_n, st_bp, en_bp, state_val in intervals:
            if ch_n not in norm_layout:
                continue
            off, length = norm_layout[ch_n]
            x0 = (off + max(0.0, st_bp)) / 1e6
            x1 = (off + min(float(length), en_bp)) / 1e6
            if x1 <= x0:
                continue
            tot_cn, is_loh = parse_cn_state(state_val, baseline_ploidy=b0_plot)
            if tot_cn is None:
                col = unassessed_color
                has_unassessed = True
            else:
                seen_cns.add(min(tot_cn, 6))
                col = discrete_cn_color(tot_cn)
            verts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            rect_verts.append(verts)
            rect_colors.append(col)
            if is_loh:
                has_loh = True
                a_loh = 0.8 if tot_cn == 2 else 0.65
                loh_verts.append(verts)
                loh_facecolors.append(
                    (*loh_fill_rgb, a_loh) if tot_cn == 2 else (0.0, 0.0, 0.0, 0.0)
                )
                loh_edgecolors.append((*loh_edge_rgb, a_loh))
        y_cursor = y_end

    if rect_verts:
        ax.add_collection(
            PolyCollection(
                rect_verts,
                facecolors=rect_colors,
                edgecolors="none",
                linewidths=0.0,
                rasterized=rasterize,
                zorder=2,
            )
        )
    if loh_verts:
        ax.add_collection(
            PolyCollection(
                loh_verts,
                facecolors=loh_facecolors,
                edgecolors=loh_edgecolors,
                hatch="////",
                linewidths=0.0,
                rasterized=rasterize,
                zorder=3,
            )
        )

    label_genome_axis(ax, layout)
    total_mb = sum(length for _, length in layout.values()) / 1e6
    if total_mb > 0:
        ax.set_xlim(0.0, total_mb)
    ax.set_ylim(n_rows - 0.5, -0.5)
    label_barcode_axis(ax, order, groups, calls.barcode_ids, cells, fontsize=8)
    for cut in boundaries:
        ax.axhline(cut, color="#1C2129", lw=0.65, zorder=5)
    ax.set_title("Clone-pooled per-barcode calls (ordered by clone)", loc="left")

    handles = [
        Patch(
            facecolor=cn_colors[cn],
            edgecolor="#94A3B8" if cn == 2 else "none",
            linewidth=0.5 if cn == 2 else 0.0,
            label=f"CN {cn}+" if cn == 6 else f"CN {cn}",
        )
        for cn in sorted(seen_cns)
    ]
    if has_loh:
        handles.append(
            Patch(
                facecolor="#ddd0ee",
                edgecolor="#542788",
                hatch="////",
                label="LOH (minor = 0, CN ≥ 2)",
            )
        )
    if has_unassessed:
        handles.append(
            Patch(facecolor=unassessed_color, edgecolor="none", label="Unassessed")
        )
    if handles:
        fig.legend(
            handles=handles,
            loc="outside lower center",
            ncol=min(len(handles), 8),
            frameon=False,
        )
    return fig


@styled(grid=False)
def plot_boundary_summary(
    calls,
    groups=None,
    *,
    region_filter="supported",
    cn_palette="simple",
    cn_opacity="posterior",
    regions_only=True,
    show_labels=False,
    posteriors=None,
):
    """Plot unpooled per-barcode shared-boundary calls ordered by clone."""
    import matplotlib.pyplot as plt

    from .cn_plotting import (
        draw_calls,
        validate_cn_opacity,
        validate_cn_palette,
    )
    from .genomic_plot import (
        barcode_panel_height,
        call_row_order,
        label_barcode_axis,
        label_genome_axis,
        order_barcodes_by_group,
        plot_layout,
    )

    validate_cn_palette(calls, cn_palette)
    validate_cn_opacity(cn_opacity)

    selected = calls.region_mask(region_filter=region_filter)
    barcodes = calls.barcodes
    cells = calls.barcode_cell_counts
    groups = np.zeros(len(cells), int) if groups is None else groups
    order, boundaries = order_barcodes_by_group(groups, cells, barcodes)
    if not np.any(groups):
        order = call_row_order(calls, mask=selected, posteriors=posteriors)
    fig, ax = plt.subplots(
        figsize=(
            16 if cn_palette == "simple" else 24,
            barcode_panel_height(
                len(cells),
                per_row=0.18,
                min_height=3.0 if cn_palette == "simple" else 5.5,
                max_height=14.0,
            ),
        ),
        layout="constrained",
    )
    layout = plot_layout(
        calls.grid,
        selected,
        regions_only=regions_only,
        region_filter=region_filter,
        genome=calls.genome,
    )
    handles, description = draw_calls(
        ax,
        calls,
        order,
        selected,
        layout,
        cn_palette=cn_palette,
        cn_opacity=cn_opacity,
        show_labels=show_labels,
        posteriors=posteriors,
    )
    label_genome_axis(ax, layout)
    title_prefix = (
        "Independent per-barcode calls (unpooled, full reference-offset prior, ordered by clone)"
        if posteriors is not None
        else (
            ("Clone-conditioned · " if "clone_borrowing" in calls.metadata else "")
            + f"Shared-boundary calls · {region_filter} regions"
        )
    )
    ax.set_title(
        title_prefix + (f"\n{description}" if description else ""),
        loc="left",
    )
    label_barcode_axis(ax, order, groups, calls.barcode_ids, cells, fontsize=8)
    for cut in boundaries:
        ax.axhline(cut, color="black", lw=0.4)
    ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(1, 1),
    )
    return fig
