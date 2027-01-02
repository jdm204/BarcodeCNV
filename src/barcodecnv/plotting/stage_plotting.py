"""Observed signals displayed in exactly the inferred grouping order."""

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import LinearSegmentedColormap
from scipy.sparse import csr_matrix

from ..core.genome import is_mitochondrial as _is_mitochondrial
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


@styled(grid=False)
def plot_signals(
    result,
    *,
    hf_palette="symmetric",
    hf_fade_depth=15.0,
    region_filter=None,
    regions_only=True,
    clonal_profile=None,
):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize, to_rgb

    from ..core.genome import normalize_chromosome
    from ..core.numerics.smoothing import infercnv_smoothing
    from .genomic_plot import (
        MISSING_COLOR,
        RegionLayout,
        barcode_panel_height,
        call_row_order,
        interval_heatmap,
        label_barcode_axis,
        label_genome_axis,
        marker_heatmap,
        order_barcodes_by_group,
        plot_layout,
    )
    from .plotting import _symmetric_limits
    from .style import CN_STATE_COLORS_MUTED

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
    exclude_chroms = ("chrY", "Y") if karyotype == "XX" else ()
    excluded_set = {normalize_chromosome(c) for c in exclude_chroms}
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

    def smooth(reference):
        col_totals = counts.sum(0)
        nz = col_totals > 0
        if reference.sum() <= 0 or not np.any(nz):
            return np.full(counts.T.shape, np.nan)
        out = np.full(counts.T.shape, np.nan, dtype=float)
        scaled_ref = reference * np.median(col_totals[nz]) / reference.sum()
        out[nz] = infercnv_smoothing(
            counts[:, nz], chrom, reference=scaled_ref, window_length=101
        ).T
        return out

    safe_lib = np.where(library > 0, library, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        self_ref = np.nanmedian(counts / safe_lib[None, :], axis=1)
    self_ref = np.where(np.isfinite(self_ref), self_ref, 0.0)
    ref_prov = prepared_ev.counts_evidence.reference_provenance
    ref_mode = getattr(result, "metadata", {}).get("reference_mode_used")
    is_self_ref = (ref_mode in ("self", "self_input")) or (
        ref_prov is not None
        and getattr(ref_prov, "kind", None) == "cohort_self_reference"
    )
    fitted_relative = smooth(b.reference_fractions)
    self_relative = None if is_self_ref else smooth(self_ref)
    dual = calls.kind == "dual"
    cp = (
        clonal_profile
        if clonal_profile is not None
        else getattr(result, "clonal_profile", None)
    )
    has_clonal = cp is not None and not cp.segments.empty
    n_expr = 1 if is_self_ref else 2
    n_heat = n_expr + (1 if dual else 0)
    row_h = barcode_panel_height(
        len(cells), per_row=0.19, min_height=4.0, max_height=7.5
    )
    if has_clonal:
        ratios = [1.0] * n_heat + [0.42]
        fig = plt.figure(figsize=(23, row_h * n_heat + 2.2), layout="constrained")
        gs = fig.add_gridspec(
            n_heat + 1,
            2,
            width_ratios=[1.0, 0.014],
            height_ratios=ratios,
        )
        axs = [fig.add_subplot(gs[0, 0])]
        for r_i in range(1, n_heat + 1):
            axs.append(fig.add_subplot(gs[r_i, 0], sharex=axs[0]))
        caxs = [fig.add_subplot(gs[r_i, 1]) for r_i in range(n_heat)]
    else:
        fig = plt.figure(figsize=(23, row_h * n_heat), layout="constrained")
        gs = fig.add_gridspec(n_heat, 2, width_ratios=[1.0, 0.014])
        axs = [fig.add_subplot(gs[0, 0])]
        for r_i in range(1, n_heat):
            axs.append(fig.add_subplot(gs[r_i, 0], sharex=axs[0]))
        caxs = [fig.add_subplot(gs[r_i, 1]) for r_i in range(n_heat)]
    cmap = plt.get_cmap("RdBu_r").with_extremes(bad="#dddddd")
    nuclear_mask = np.array(
        [
            not _is_mitochondrial(c) and normalize_chromosome(c) not in excluded_set
            for c in chrom
        ],
        dtype=bool,
    )
    self_mask = nuclear_mask if nuclear_mask.any() else None
    ext_ref_mask = nuclear_mask & (np.asarray(b.reference_fractions) > 0)
    ext_mask = ext_ref_mask if ext_ref_mask.any() else self_mask
    if is_self_ref:
        expr_panels = [
            (
                fitted_relative,
                ext_mask,
                "Observed self-reference expression · 101-gene smoothing",
            )
        ]
    else:
        expr_panels = [
            (
                self_relative,
                self_mask,
                "Observed self-centred expression · 101-gene smoothing",
            ),
            (
                fitted_relative,
                ext_mask,
                "Observed reference-relative expression · 101-gene smoothing",
            ),
        ]
    titles = [title for _, _, title in expr_panels]
    for ax, cax, (values, mask, _) in zip(axs[:n_expr], caxs[:n_expr], expr_panels):
        limits = _symmetric_limits(values, mask=mask, quantile=0.995)
        finite = values[np.isfinite(values)]
        clipped = bool(finite.size and float(np.max(np.abs(finite))) > limits["vmax"])
        artist = marker_heatmap(
            ax,
            values[order],
            b.grid,
            b.gene_markers,
            layout,
            cmap=cmap,
            **limits,
        )
        if artist is not None:
            fig.colorbar(
                artist,
                cax=cax,
                extend="both" if clipped else "neither",
                label="Smoothed log2 ratio",
            )
        else:
            cax.set_axis_off()
    if dual:
        hf_idx = n_expr
        if len(b.loci):
            if calls.shared_phase is not None:
                raw_sp = np.asarray(calls.shared_phase, dtype=float)
                if np.isfinite(raw_sp).any():
                    # Use shared-phase orientation where supported; fall back to
                    # input Beagle phase elsewhere rather than masking covered
                    # balanced windows as missing data.
                    phase = np.where(np.isfinite(raw_sp), raw_sp, 1.0)
                    weight = b.het
                    hf_src = "shared-phase where supported; input phase elsewhere"
                else:
                    phase = np.full(len(b.loci), 0.5, dtype=float)
                    weight = np.zeros(len(b.loci), dtype=float)
                    hf_src = "unknown phase"
            else:
                phase = np.ones(len(b.loci), dtype=float)
                weight = b.het
                hf_src = "input orientation"
            h1 = (b.h1 @ pool).toarray()
            h2 = (b.h2 @ pool).toarray()
            oriented = (phase[:, None] * h1 + (1 - phase[:, None]) * h2) * weight[
                :, None
            ]
            depth = (h1 + h2) * weight[:, None]
            lc = np.asarray(b.grid.chrom)[b.loci.marker]
            lp = ((b.grid.start.astype(float) + b.grid.end) / 2)[b.loci.marker]
            win_chroms, win_starts, win_ends, hf_bins, den_bins = [], [], [], [], []
            min_obs = 1 if (hf_fade_depth is not None and hf_fade_depth > 0) else 10
            for ch in dict.fromkeys(b.grid.chrom):
                pos = lp[lc == ch]
                if not len(pos):
                    continue
                stop = int(pos.max()) + 1
                for lo in range(0, stop, 5_000_000):
                    hi = min(lo + 5_000_000, stop)
                    if hi <= lo:
                        continue
                    ix = (lc == ch) & (lp >= lo) & (lp < hi)
                    den = depth[ix].sum(0)
                    num = oriented[ix].sum(0)
                    win_chroms.append(ch)
                    win_starts.append(lo)
                    win_ends.append(hi)
                    hf_bins.append(
                        np.divide(
                            num,
                            den,
                            out=np.full(len(cells), np.nan),
                            where=den >= min_obs,
                        )
                    )
                    den_bins.append(den)
            hf_arr = np.array(hf_bins).T[order]
            den_arr = np.array(den_bins).T[order]
            if hf_fade_depth is not None and hf_fade_depth > 0:
                bg = np.array(to_rgb(MISSING_COLOR))
                rgb = hf_cmap(np.nan_to_num(hf_arr, nan=0.5))[..., :3]
                alpha = np.clip(den_arr / float(hf_fade_depth), 0.0, 1.0)
                alpha[~np.isfinite(hf_arr)] = 0.0
                rgb = (1.0 - alpha[..., None]) * bg + alpha[..., None] * rgb
                artist = interval_heatmap(
                    axs[hf_idx],
                    rgb,
                    np.asarray(win_chroms),
                    np.asarray(win_starts),
                    np.asarray(win_ends),
                    layout,
                )
                cb_source = plt.cm.ScalarMappable(cmap=hf_cmap, norm=Normalize(0, 1))
                cb_label = f"Phased HF (faded to grey < {int(hf_fade_depth)} obs)"
                hf_title = f"Observed phased HF ({hf_src}) · faded to grey < {int(hf_fade_depth)} obs"
            else:
                artist = interval_heatmap(
                    axs[hf_idx],
                    hf_arr,
                    np.asarray(win_chroms),
                    np.asarray(win_starts),
                    np.asarray(win_ends),
                    layout,
                    cmap=hf_cmap,
                    vmin=0,
                    vmax=1,
                )
                cb_source = artist
                cb_label = "Phased HF = H1 / (H1 + H2)"
                hf_title = f"Observed phased HF ({hf_src}) · grey = fewer than 10 allele observations"
            if artist is not None and cb_source is not None:
                cb = fig.colorbar(
                    cb_source,
                    cax=caxs[hf_idx],
                    label=cb_label,
                )
                if hf_palette == "symmetric":
                    cb.set_ticks([0.0, 0.25, 1 / 3, 0.5, 2 / 3, 0.75, 1.0])
                    cb.set_ticklabels(["0", "1/4", "1/3", "1/2", "2/3", "3/4", "1"])
            else:
                caxs[hf_idx].set_axis_off()
        else:
            marker_heatmap(
                axs[hf_idx],
                np.full((len(cells), len(b.gene_markers)), np.nan),
                b.grid,
                b.gene_markers,
                layout,
                cmap=hf_cmap,
                vmin=0,
                vmax=1,
            )
            caxs[hf_idx].set_axis_off()
            hf_title = "Observed phased HF · grey = no allele observations"
        titles.append(hf_title)
    for ax, title in zip(axs[:n_heat], titles):
        ax.set_title(title, loc="left")
        label_genome_axis(ax, layout)
        label_barcode_axis(ax, order, groups, calls.barcode_ids, cells, fontsize=7.5)
        for cut in boundaries:
            ax.axhline(cut, color="black", lw=0.4)
    if has_clonal:
        ax_c = axs[n_heat]
        seg_df = cp.segments
        c_colors = CN_STATE_COLORS_MUTED
        ax_c.axhline(1.0, color="#94A3B8", lw=0.8, ls="--", zorder=1)
        ax_c.grid(axis="y", color="#E2E6EC", lw=0.5, ls="--")
        if isinstance(layout, RegionLayout):
            spans = [
                (normalize_chromosome(ch), lo, hi, offset - lo)
                for _, ch, lo, hi, offset in layout.segments
            ]
        else:
            spans = [
                (normalize_chromosome(ch), 0, length, offset)
                for ch, (offset, length) in layout.items()
            ]
        for row in seg_df.itertuples():
            ch_norm = normalize_chromosome(str(row.chromosome))
            col = (
                "#64748B"
                if row.is_baseline
                else c_colors.get(str(row.state), "#334155")
            )
            for s_ch, lo, hi, shift in spans:
                if s_ch != ch_norm:
                    continue
                p0 = max(float(row.start), float(lo))
                p1 = min(float(row.end), float(hi))
                if p1 <= p0:
                    continue
                x0 = (shift + p0) / 1e6
                x1 = (shift + p1) / 1e6
                ax_c.hlines(row.obs_dosage, x0, x1, colors=col, lw=2.8, zorder=3)
                ax_c.hlines(
                    row.expected_fold,
                    x0,
                    x1,
                    colors=col,
                    lw=1.0,
                    ls=":",
                    alpha=0.8,
                    zorder=2,
                )
        label_genome_axis(ax_c, layout)
        dos_vals = np.asarray(seg_df["obs_dosage"], dtype=float)
        finite_dos = dos_vals[np.isfinite(dos_vals)]
        ymax = max(2.1, (float(np.max(finite_dos)) * 1.12) if finite_dos.size else 2.1)
        ax_c.set_ylim(0.0, ymax)
        ax_c.set_ylabel("Clonal dosage\nratio", fontsize=8)
        ref_lbl = cp.metadata.get("reference_mode", "reference_free").replace("_", " ")
        ploidy_note = (
            f" · assumed {cp.ploidy:.0f}N (counts-only)"
            if (cp.kind == "counts" and not np.isclose(cp.ploidy, 2.0))
            else ""
        )
        ax_c.set_title(
            f"Clonal gene-detection dosage signal · {ref_lbl}{ploidy_note} · solid = observed, dotted = expected",
            loc="left",
        )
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
