"""Zoomed per-region plots showing inferred states above expression & allele evidence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from ..core.cn_states import parse_cn_state, state_configuration_groups
from ..core.genome import get_genome, is_supported_genome, normalize_chromosome
from ..core.numerics.smoothing import infercnv_smoothing
from .genomic_plot import (
    MISSING_COLOR,
    barcode_panel_height,
    label_barcode_axis,
    order_barcodes_by_group,
)
from .plotting import _symmetric_limits
from .stage_plotting import hf_colormap
from .style import DISCRETE_CN_COLORS, LOH_EDGE_COLOR, LOH_FILL_COLOR, styled

_CN_COLORS = DISCRETE_CN_COLORS


def _parse_state_label(label: str) -> tuple[int, bool]:
    total, is_loh = parse_cn_state(label)
    if total is None:
        raise ValueError(f"cannot parse CN state label {label!r}")
    return total, is_loh


def _precompute_region_plot_context(result):
    """Pool expression and allele matrices once across all per-region plots."""
    calls = result.calls
    b = calls._require_prepared("plot_subclonal_region").bundle
    cells = np.bincount(b.membership, minlength=len(b.barcodes))
    groups = result.groups
    order, boundaries = order_barcodes_by_group(groups, cells, b.barcodes)

    pool = csr_matrix(
        (np.ones(len(b.cell_ids)), (np.arange(len(b.cell_ids)), b.membership)),
        shape=(len(b.cell_ids), len(b.barcodes)),
    )
    counts = (b.expression @ pool).toarray()
    library = np.asarray(b.libraries @ pool).ravel()
    gene_chrom = np.asarray(b.grid.chrom)[b.gene_markers]
    gene_left = b.grid.start[b.gene_markers].astype(float) - 1.0
    gene_right = b.grid.end[b.gene_markers].astype(float)

    ref_self = np.median(counts / np.maximum(library[None, :], 1.0), axis=1)
    if ref_self.sum() > 0 and np.all(counts.sum(0) > 0):
        ref_scaled = ref_self * np.median(counts.sum(0)) / ref_self.sum()
        expr_smooth = infercnv_smoothing(
            counts, gene_chrom, reference=ref_scaled, window_length=101
        ).T
    else:
        expr_smooth = np.full(counts.T.shape, np.nan)

    dual = calls.kind == "dual"
    allele_ctx = None
    if dual and len(b.loci):
        if calls.shared_phase is not None:
            raw_sp = np.asarray(calls.shared_phase, dtype=float)
            if np.isfinite(raw_sp).any():
                phase = np.where(np.isfinite(raw_sp), raw_sp, 1.0)
                weight = b.het
            else:
                phase = np.full(len(b.loci), 0.5, dtype=float)
                weight = np.zeros(len(b.loci), dtype=float)
        else:
            phase = np.ones(len(b.loci), dtype=float)
            weight = b.het
        h1 = (b.h1 @ pool).toarray()
        h2 = (b.h2 @ pool).toarray()
        oriented = (phase[:, None] * h1 + (1.0 - phase[:, None]) * h2) * weight[:, None]
        depth = (h1 + h2) * weight[:, None]
        allele_ctx = dict(
            chrom=np.asarray(b.grid.chrom)[b.loci.marker],
            pos=((b.grid.start.astype(float) + b.grid.end) / 2.0)[b.loci.marker],
            oriented=oriented,
            depth=depth,
        )

    state_labels, state_groups = state_configuration_groups(calls.model, dual=dual)
    e = calls.assess_regions()
    return dict(
        b=b,
        cells=cells,
        groups=groups,
        order=order,
        boundaries=boundaries,
        gene_chrom=gene_chrom,
        gene_left=gene_left,
        gene_right=gene_right,
        expr_smooth=expr_smooth,
        dual=dual,
        allele_ctx=allele_ctx,
        state_labels=state_labels,
        state_groups=state_groups,
        evidence=e,
    )


@styled(grid=False)
def plot_subclonal_region(
    result,
    region_id: str,
    *,
    subclonal_states=None,
    flank_fraction: float = 0.35,
    min_flank_bp: int = 5_000_000,
    max_flank_bp: int = 25_000_000,
    hf_palette: str = "symmetric",
    hf_fade_depth: float = 15.0,
    _context: dict | None = None,
    _headless: bool = False,
):
    """Plot a zoomed view of one subclonal region: inferred states + observed evidence."""
    from matplotlib import colormaps
    from matplotlib.cm import ScalarMappable
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import Normalize, to_rgb
    from matplotlib.patches import Patch

    ctx = _context if _context is not None else _precompute_region_plot_context(result)
    calls = result.calls
    b = ctx["b"]
    cells = ctx["cells"]
    groups = ctx["groups"]
    order = ctx["order"]
    boundaries = ctx["boundaries"]
    e = ctx["evidence"]

    r_ids = [f"R{i + 1:03d}" for i in range(len(e.starts))]
    if region_id not in r_ids:
        raise ValueError(f"unknown region_id: {region_id!r}")
    r_idx = r_ids.index(region_id)
    chrom = str(e.chromosomes[r_idx])
    seg_start = float(e.starts[r_idx])
    seg_end = float(e.ends[r_idx])
    seg_len = max(1.0, seg_end - seg_start)

    chrom_key = normalize_chromosome(chrom)
    chrom_lengths = (
        get_genome(calls.genome).chrom_lengths
        if is_supported_genome(calls.genome)
        else {}
    )
    if chrom_key in chrom_lengths:
        chrom_max = float(chrom_lengths[chrom_key])
    else:
        grid_norm = np.array(
            [normalize_chromosome(str(c)) for c in b.grid.chrom], dtype=object
        )
        grid_ends = b.grid.end[grid_norm == chrom_key]
        chrom_max = float(grid_ends.max()) if grid_ends.size else max(seg_end, 1.0)
    flank = min(float(max_flank_bp), max(float(min_flank_bp), seg_len * flank_fraction))
    win_start = max(0.0, seg_start - flank)
    win_end = min(chrom_max, seg_end + flank)

    dual = ctx["dual"]
    n_rows = len(order)
    n_panels = 3 if dual else 2
    panel_h = barcode_panel_height(n_rows, per_row=0.22, min_height=2.4, max_height=7.0)
    if _headless:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        fig = Figure(
            figsize=(13.5, panel_h * n_panels + 1.3),
            layout="constrained",
        )
        FigureCanvasAgg(fig)
        axs = fig.subplots(n_panels, 1, sharex=True)
    else:
        import matplotlib.pyplot as plt

        fig, axs = plt.subplots(
            n_panels,
            1,
            figsize=(13.5, panel_h * n_panels + 1.3),
            sharex=True,
            layout="constrained",
        )
    axs = np.atleast_1d(axs)
    rasterize = n_rows > 60

    # --- Panel 0: Per-barcode inferred states (Stage-2 unpooled posteriors + clone consensus) ---
    ax0 = axs[0]
    ax0.set_facecolor("#F4F6F8")
    stage2_labels, stage2_post = result.barcode_segment_posteriors()
    use_stage2 = result.segment_log_likelihoods is not None and stage2_post.shape[
        1
    ] == len(calls.segments)
    state_labels = stage2_labels if use_stage2 else ctx["state_labels"]
    state_groups = ctx["state_groups"]
    segs = calls.segments
    ov_mask = (
        (segs["chromosome"].map(lambda c: normalize_chromosome(str(c))) == chrom_key)
        & (segs["end"] > win_start)
        & (segs["start"] < win_end)
    )
    ov_positions = np.flatnonzero(ov_mask.to_numpy())
    ov_segs = segs.iloc[ov_positions]
    seen_cns: set[int] = set()
    has_loh = False
    target_barcode_states: list[str] = [""] * n_rows
    bg_rgb = np.array(to_rgb("#F4F6F8"))
    n_st = max(2, len(state_labels))

    rect_verts: list[list[tuple[float, float]]] = []
    rect_colors: list[tuple[float, float, float]] = []
    loh_verts: list[list[tuple[float, float]]] = []
    loh_facecolors: list[tuple[float, float, float, float]] = []
    loh_edgecolors: list[tuple[float, float, float, float]] = []
    loh_fill_rgb = to_rgb(LOH_FILL_COLOR)
    loh_edge_rgb = to_rgb(LOH_EDGE_COLOR)
    cn_rgb_cache = {
        cn: np.array(to_rgb(col), dtype=float) for cn, col in _CN_COLORS.items()
    }
    fallback_rgb = np.array(to_rgb(_CN_COLORS[6]), dtype=float)

    for seg_pos, seg in zip(ov_positions, ov_segs.itertuples()):
        x0 = max(float(seg.start), win_start) / 1e6
        x1 = min(float(seg.end), win_end) / 1e6
        w = max(x1 - x0, 1e-4)
        xr = x0 + w
        if use_stage2:
            seg_probs = stage2_post[order, int(seg_pos)]
            safe_probs = np.where(np.isfinite(seg_probs), seg_probs, -np.inf)
            best_idx = safe_probs.argmax(-1)
            best_prob = np.where(
                np.any(np.isfinite(seg_probs), axis=-1), safe_probs.max(-1), np.nan
            )
        else:
            ix_m = np.asarray(seg.marker_indices, dtype=int)
            p_mean = calls.probabilities[order][:, ix_m].mean(axis=1)
            q = np.stack([p_mean[:, ids].sum(-1) for ids in state_groups], axis=-1)
            safe_q = np.where(np.isfinite(q), q, -np.inf)
            best_idx = safe_q.argmax(-1)
            best_prob = np.where(
                np.any(np.isfinite(q), axis=-1), safe_q.max(-1), np.nan
            )
        is_target = (
            abs(float(seg.start) - seg_start) < 1 and abs(float(seg.end) - seg_end) < 1
        )
        for y, (s_i, p_max) in enumerate(zip(best_idx, best_prob)):
            lbl = state_labels[int(s_i)]
            if is_target:
                target_barcode_states[y] = lbl
            tot_cn, is_loh = _parse_state_label(lbl)
            cn_key = min(tot_cn, 6)
            seen_cns.add(cn_key)
            base_rgb = cn_rgb_cache.get(cn_key, fallback_rgb)
            # Fade unconfident or NaN per-barcode states smoothly toward neutral background
            p_val = float(p_max) if np.isfinite(p_max) else 0.0
            strength = float(
                np.clip((p_val - 1.0 / n_st) / (1.0 - 1.0 / n_st), 0.12, 1.0)
            )
            col = tuple(bg_rgb * (1.0 - strength) + base_rgb * strength)
            y0, y1 = y - 0.5, y + 0.5
            verts = [(x0, y0), (xr, y0), (xr, y1), (x0, y1)]
            rect_verts.append(verts)
            rect_colors.append(col)
            if is_loh:
                has_loh = True
                a_loh = (0.8 if tot_cn == 2 else 0.65) * strength
                loh_verts.append(verts)
                loh_facecolors.append(
                    (*loh_fill_rgb, a_loh) if tot_cn == 2 else (0.0, 0.0, 0.0, 0.0)
                )
                loh_edgecolors.append((*loh_edge_rgb, a_loh))

    if rect_verts:
        ax0.add_collection(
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
        ax0.add_collection(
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

    # Overlay clean clone-level state labels centered on each clone block in the target region
    clone_state_map: dict[int, str] = {}
    if subclonal_states is not None:
        sub_df = (
            subclonal_states.table()
            if hasattr(subclonal_states, "table")
            else subclonal_states
        )
        sub_r = sub_df[sub_df["region_id"] == region_id]
        for row in sub_r.itertuples():
            if pd.notna(row.state):
                clone_state_map[int(row.group)] = str(row.state)

    ordered_groups = groups[order]
    xc_target = 0.5 * (seg_start + seg_end) / 1e6
    y_cursor = 0
    while y_cursor < n_rows:
        g_val = int(ordered_groups[y_cursor])
        y_end = y_cursor + 1
        while y_end < n_rows and int(ordered_groups[y_end]) == g_val:
            y_end += 1
        yc = 0.5 * (y_cursor + y_end - 1)
        if g_val > 0 and g_val in clone_state_map:
            lbl = clone_state_map[g_val]
        else:
            block_vals = [s for s in target_barcode_states[y_cursor:y_end] if s]
            lbl = max(set(block_vals), key=block_vals.count) if block_vals else ""
        if lbl:
            ax0.text(
                xc_target,
                yc,
                lbl,
                ha="center",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                color="#1C2129",
                bbox=dict(
                    facecolor="#FFFFFF",
                    edgecolor="#334155",
                    linewidth=0.75,
                    pad=1.8,
                    alpha=0.92,
                ),
                zorder=6,
            )
        y_cursor = y_end

    ax0.set_ylim(n_rows - 0.5, -0.5)
    ax0.set_title(
        "Independent per-barcode states (unpooled, full reference-offset prior; paler = lower support) · pooled clone call overlaid",
        loc="left",
    )

    # --- Panel 1: Observed expression evidence (smoothed log2 ratio) ---
    ax1 = axs[1]
    ax1.set_facecolor(MISSING_COLOR)
    g_mask = (
        (ctx["gene_chrom"] == chrom)
        & (ctx["gene_right"] > win_start)
        & (ctx["gene_left"] < win_end)
    )
    g_ix = np.flatnonzero(g_mask)
    if len(g_ix):
        left_mb = np.maximum(ctx["gene_left"][g_ix], win_start) / 1e6
        right_mb = np.minimum(ctx["gene_right"][g_ix], win_end) / 1e6
        centers_mb = 0.5 * (left_mb + right_mb)
        # Sort by midpoint so nested GENCODE genes produce strictly increasing pcolormesh edges.
        c_order = np.argsort(centers_mb, kind="mergesort")
        g_ix = g_ix[c_order]
        left_mb = left_mb[c_order]
        right_mb = right_mb[c_order]
        centers_mb = centers_mb[c_order]
        vals = ctx["expr_smooth"][order][:, g_ix]
        edges_mb = np.empty(len(g_ix) + 1, dtype=float)
        if len(g_ix) == 1:
            edges_mb[0] = max(win_start / 1e6, left_mb[0] - 0.1)
            edges_mb[1] = max(edges_mb[0] + 1e-5, min(win_end / 1e6, right_mb[0] + 0.1))
        else:
            mids = 0.5 * (centers_mb[:-1] + centers_mb[1:])
            edges_mb[0] = min(
                max(win_start / 1e6, float(np.min(left_mb))), mids[0] - 1e-6
            )
            edges_mb[1:-1] = mids
            edges_mb[-1] = max(
                min(win_end / 1e6, float(np.max(right_mb))), mids[-1] + 1e-6
            )
            for k in range(1, len(edges_mb)):
                if edges_mb[k] <= edges_mb[k - 1]:
                    edges_mb[k] = edges_mb[k - 1] + 1e-6
        cmap_expr = colormaps["RdBu_r"].with_extremes(bad=MISSING_COLOR)
        limits = _symmetric_limits(ctx["expr_smooth"], quantile=0.995)
        art1 = ax1.pcolormesh(
            edges_mb,
            np.arange(n_rows + 1) - 0.5,
            vals,
            cmap=cmap_expr,
            shading="flat",
            rasterized=rasterize,
            **limits,
        )
        fig.colorbar(
            art1,
            ax=ax1,
            pad=0.008,
            fraction=0.018,
            label="Smoothed log2 ratio",
        )
    ax1.set_ylim(n_rows - 0.5, -0.5)
    ax1.set_title("Observed self-centred expression · 101-gene smoothing", loc="left")

    # --- Panel 2 (dual): Observed phased allele HF ---
    if dual:
        ax2 = axs[2]
        ax2.set_facecolor(MISSING_COLOR)
        hf_cmap = hf_colormap(hf_palette)
        actx = ctx["allele_ctx"]
        if actx is not None:
            in_win = (
                (actx["chrom"] == chrom)
                & (actx["pos"] >= win_start)
                & (actx["pos"] <= win_end)
            )
            pos_w = actx["pos"][in_win]
            ori_w = actx["oriented"][in_win]
            dep_w = actx["depth"][in_win]
            n_bins = min(65, max(18, int(round((win_end - win_start) / 500_000))))
            bin_edges = np.linspace(win_start, win_end, n_bins + 1)
            hf_mat = np.full((n_rows, n_bins), np.nan)
            den_mat = np.zeros((n_rows, n_bins), dtype=float)
            if len(pos_w):
                bin_id = np.clip(
                    np.searchsorted(bin_edges, pos_w, side="right") - 1, 0, n_bins - 1
                )
                for bi in range(n_bins):
                    m = bin_id == bi
                    if not m.any():
                        continue
                    den = dep_w[m].sum(0)[order]
                    num = ori_w[m].sum(0)[order]
                    den_mat[:, bi] = den
                    ok = den >= 1.0
                    hf_mat[ok, bi] = num[ok] / den[ok]
            bg = np.array(to_rgb(MISSING_COLOR))
            rgb = hf_cmap(np.nan_to_num(hf_mat, nan=0.5))[..., :3]
            if hf_fade_depth is not None and float(hf_fade_depth) > 0:
                alpha = np.clip(den_mat / float(hf_fade_depth), 0.0, 1.0)
                cb_lbl = f"Phased HF (faded < {int(hf_fade_depth)} obs)"
            else:
                alpha = np.ones_like(den_mat, dtype=float)
                cb_lbl = "Phased HF = H1 / (H1 + H2)"
            alpha[~np.isfinite(hf_mat)] = 0.0
            rgb = (1.0 - alpha[..., None]) * bg + alpha[..., None] * rgb
            ax2.pcolormesh(
                bin_edges / 1e6,
                np.arange(n_rows + 1) - 0.5,
                rgb,
                shading="flat",
                rasterized=rasterize,
            )
            cb = fig.colorbar(
                ScalarMappable(cmap=hf_cmap, norm=Normalize(0, 1)),
                ax=ax2,
                pad=0.008,
                fraction=0.018,
                label=cb_lbl,
            )
            if hf_palette == "symmetric":
                cb.set_ticks([0.0, 0.25, 1 / 3, 0.5, 2 / 3, 0.75, 1.0])
                cb.set_ticklabels(["0", "1/4", "1/3", "1/2", "2/3", "3/4", "1"])
        ax2.set_ylim(n_rows - 0.5, -0.5)
        ax2.set_title(
            f"Observed phased allele frequency · faded to grey < {int(hf_fade_depth)} obs",
            loc="left",
        )

    for ax in axs:
        label_barcode_axis(ax, order, groups, calls.barcode_ids, cells, fontsize=7.5)
        for cut in boundaries:
            ax.axhline(cut, color="#1C2129", lw=0.65, zorder=5)
        ax.axvline(seg_start / 1e6, color="#1C2129", lw=1.1, ls="--", zorder=5)
        ax.axvline(seg_end / 1e6, color="#1C2129", lw=1.1, ls="--", zorder=5)
    axs[-1].set_xlim(win_start / 1e6, win_end / 1e6)
    axs[-1].set_xlabel(f"{chrom} position (Mb) · dashed lines mark {region_id}")

    # Compact legend for Panel 0 CN states
    handles = [
        Patch(
            facecolor=_CN_COLORS[cn],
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
    if handles:
        fig.legend(
            handles=handles,
            loc="outside lower center",
            ncol=min(len(handles), 8),
            frameon=False,
        )

    clone_summary = " · ".join(
        f"G{g}: {clone_state_map[g]}" for g in sorted(clone_state_map)
    )
    title_line = f"{region_id} · {chrom}:{seg_start / 1e6:.2f}–{seg_end / 1e6:.2f} Mb ({seg_len / 1e6:.2f} Mb)"
    if clone_summary:
        title_line += f"\n{clone_summary}"
    fig.suptitle(title_line, fontsize=11.5, fontweight="bold")
    return fig


def save_subclonal_region_plots(
    result,
    out_dir: str | Path,
    region_ids: list[str],
    *,
    subclonal_states=None,
    hf_palette: str = "symmetric",
    hf_fade_depth: float = 15.0,
) -> list[Path]:
    """Render and save zoomed PNG + PDF detail plots for each subclonal region."""
    import gc

    if not region_ids or result.calls.prepared is None:
        return []
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = _precompute_region_plot_context(result)
    e = ctx["evidence"]
    r_map = {f"R{i + 1:03d}": str(e.chromosomes[i]) for i in range(len(e.starts))}

    written: list[Path] = []
    for idx_r, rid in enumerate(region_ids):
        chrom = r_map.get(rid, "region")
        fig = plot_subclonal_region(
            result,
            rid,
            subclonal_states=subclonal_states,
            hf_palette=hf_palette,
            hf_fade_depth=hf_fade_depth,
            _context=ctx,
            _headless=True,
        )
        try:
            stem = f"{rid}_{chrom}"
            png_path = out_dir / f"{stem}.png"
            pdf_path = out_dir / f"{stem}.pdf"
            fig.savefig(png_path, dpi=160)
            fig.savefig(pdf_path)
            written.append(png_path)
        finally:
            fig.clear()
        if (idx_r + 1) % 10 == 0:
            gc.collect()
    gc.collect()
    return written
