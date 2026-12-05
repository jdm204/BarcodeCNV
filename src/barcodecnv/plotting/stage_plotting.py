"""Observed signals displayed in exactly the inferred grouping order."""

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import LinearSegmentedColormap
from scipy.sparse import csr_matrix

from ..genome import is_mitochondrial as _is_mitochondrial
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
    cn_palette="simple",
    cn_opacity="posterior",
    regions_only=True,
    clonal_profile=None,
):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize, to_rgb

    from ..calling.smoothing import infercnv_smoothing
    from ..genome import normalize_chromosome
    from .cn_plotting import validate_cn_opacity, validate_cn_palette
    from .genomic_plot import (
        MISSING_COLOR,
        RegionLayout,
        call_row_order,
        interval_heatmap,
        label_genome_axis,
        marker_heatmap,
        order_barcodes_by_group,
        plot_layout,
    )
    from .plotting import _symmetric_limits
    from .style import CN_STATE_COLORS

    hf_cmap = hf_colormap(hf_palette)
    calls = result.calls
    validate_cn_palette(calls, cn_palette)
    validate_cn_opacity(cn_opacity)
    if region_filter is None:
        region_filter = getattr(result, "metadata", {}).get(
            "region_filter", "supported"
        )
    selected = calls.region_mask(region_filter=region_filter)
    b = calls._require_prepared("plot_signals").bundle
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
        b.grid, selected, regions_only=regions_only, region_filter=region_filter
    )

    def smooth(reference):
        if reference.sum() <= 0 or np.any(counts.sum(0) <= 0):
            return np.full(counts.T.shape, np.nan)
        reference = reference * np.median(counts.sum(0)) / reference.sum()
        return infercnv_smoothing(
            counts, chrom, reference=reference, window_length=101
        ).T

    self_relative = smooth(np.median(counts / library[None, :], axis=1))
    external = smooth(b.reference_fractions)
    dual = calls.kind == "dual"
    cp = (
        clonal_profile
        if clonal_profile is not None
        else getattr(result, "clonal_profile", None)
    )
    has_clonal = cp is not None and not cp.segments.empty
    n_heat = 3 if dual else 2
    row_h = max(4, len(cells) * 0.19)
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
    nuclear_mask = np.array([not _is_mitochondrial(c) for c in chrom], dtype=bool)
    self_mask = nuclear_mask if nuclear_mask.any() else None
    ext_ref_mask = nuclear_mask & (np.asarray(b.reference_fractions) > 0)
    ext_mask = ext_ref_mask if ext_ref_mask.any() else self_mask
    for ax, cax, values, mask in [
        (axs[0], caxs[0], self_relative, self_mask),
        (axs[1], caxs[1], external, ext_mask),
    ]:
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
    titles = [
        "Observed self-centred expression · 101-gene smoothing",
        "Observed reference-relative expression · 101-gene smoothing",
    ]
    if dual:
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
                    axs[2],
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
                    axs[2],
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
                    cax=caxs[2],
                    label=cb_label,
                )
                if hf_palette == "symmetric":
                    cb.set_ticks([0.0, 0.25, 1 / 3, 0.5, 2 / 3, 0.75, 1.0])
                    cb.set_ticklabels(["0", "1/4", "1/3", "1/2", "2/3", "3/4", "1"])
            else:
                caxs[2].set_axis_off()
        else:
            marker_heatmap(
                axs[2],
                np.full((len(cells), len(b.gene_markers)), np.nan),
                b.grid,
                b.gene_markers,
                layout,
                cmap=hf_cmap,
                vmin=0,
                vmax=1,
            )
            caxs[2].set_axis_off()
            hf_title = "Observed phased HF · grey = no allele observations"
        titles.append(hf_title)
    for ax, title in zip(axs[:n_heat], titles):
        ax.set_title(title, loc="left")
        label_genome_axis(ax, layout)
        ax.set_yticks(
            range(len(order)),
            [
                f"{'U' if groups[i] == 0 else 'G' + str(groups[i])} | {b.barcodes[i]} ({cells[i]})"
                for i in order
            ],
            fontsize=7,
        )
        for cut in boundaries:
            ax.axhline(cut, color="black", lw=0.4)
    if has_clonal:
        ax_c = axs[n_heat]
        seg_df = cp.segments
        c_colors = {
            **CN_STATE_COLORS,
            "1+1": "#64748B",
            "2": "#64748B",
            "neutral": "#64748B",
            "2+1": "#E07A5F",
            "3": "#E07A5F",
            "gain": "#E07A5F",
        }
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
        ymax = max(2.1, float(np.nanmax(seg_df["obs_dosage"])) * 1.12)
        ax_c.set_ylim(0.0, ymax)
        ax_c.set_ylabel("Clonal dosage\nratio", fontsize=8)
        ref_lbl = cp.metadata.get("reference_mode", "reference_free").replace("_", " ")
        ax_c.set_title(
            f"Clonal gene-detection dosage signal · {ref_lbl} · solid = observed, dotted = expected",
            loc="left",
        )
    fig.suptitle(
        f"{calls.kind.capitalize()} signals · baseline {calls.model.baseline_ploidy}N",
        fontsize=13,
        fontweight="bold",
    )
    return fig
