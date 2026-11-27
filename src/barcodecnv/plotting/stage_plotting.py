"""Observed signals displayed in exactly the inferred grouping order."""

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import LinearSegmentedColormap
from scipy.sparse import csr_matrix


def hf_colormap(palette="signed"):
    """Signed preserves orientation; symmetric highlights allele-ratio magnitude.

    Symmetric anchors: purple at 0/1, orange at 1/4 and 3/4, blue at
    1/3 and 2/3, white at 1/2. These are colour anchors, not CN assignments.
    """
    if palette == "signed":
        return colormaps["PuOr_r"]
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
        )
    raise ValueError("hf_palette must be 'signed' or 'symmetric'")


def plot_signals(
    result,
    *,
    hf_palette="signed",
    region_filter=None,
    cn_palette="simple",
    cn_opacity="posterior",
    regions_only=True,
):
    import matplotlib.pyplot as plt

    from ..calling.smoothing import infercnv_smoothing
    from .cn_plotting import draw_calls, validate_cn_opacity, validate_cn_palette
    from .genomic_plot import (
        RegionLayout,
        call_row_order,
        genome_layout,
        interval_heatmap,
        label_genome_axis,
        marker_heatmap,
    )
    from .plotting import _symmetric_limits

    hf_cmap = hf_colormap(hf_palette)
    calls = result.calls
    validate_cn_palette(calls, cn_palette)
    validate_cn_opacity(cn_opacity)
    if region_filter is None:
        region_filter = getattr(result, "metadata", {}).get(
            "region_filter", "supported"
        )
    selected = calls.region_mask(region_filter=region_filter)
    b = calls.prepared.bundle
    cells = np.bincount(b.membership, minlength=len(b.barcodes))
    groups = result.groups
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
        ]
    )
    if not np.any(groups):
        order = call_row_order(calls, mask=selected)
    boundaries = np.cumsum([sum(groups == g) for g in labels])[:-1] - 0.5
    pool = csr_matrix(
        (np.ones(len(b.cell_ids)), (np.arange(len(b.cell_ids)), b.membership)),
        shape=(len(b.cell_ids), len(b.barcodes)),
    )
    counts = (b.expression @ pool).toarray()
    library = np.asarray(b.libraries @ pool).ravel()
    chrom = np.asarray(b.grid.chrom)[b.gene_markers]
    layout = RegionLayout(b.grid, selected) if regions_only else genome_layout(b.grid)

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
    n = 4 if dual else 3
    fig, axs = plt.subplots(
        n, 1, figsize=(23, max(4, len(cells) * 0.19) * n), layout="constrained"
    )
    handles, description = draw_calls(
        axs[0],
        calls,
        order,
        selected,
        layout,
        cn_palette=cn_palette,
        cn_opacity=cn_opacity,
    )
    cmap = plt.get_cmap("PuOr_r").with_extremes(bad="#dddddd")
    for ax, values in [(axs[1], self_relative), (axs[2], external)]:
        artist = marker_heatmap(
            ax,
            values[order],
            b.grid,
            b.gene_markers,
            layout,
            cmap=cmap,
            **_symmetric_limits(values),
        )
        if artist is not None:
            fig.colorbar(artist, ax=ax, pad=0.005, fraction=0.012)
    titles = [
        ("Clone-conditioned · " if "clone_borrowing" in calls.metadata else "")
        + f"Absolute calls · {region_filter} regions"
        + (f"\n{description}" if description else ""),
        "Observed self-centred expression · 101-gene smoothing",
        "Observed reference-relative expression · 101-gene smoothing",
    ]
    if dual:
        if len(b.loci):
            if calls.shared_phase is not None:
                phase = calls.shared_phase
                weight = b.het * np.isfinite(phase)
                phase = np.nan_to_num(phase, nan=0.5)
                hf_title = "Observed phase-oriented HF · grey = unknown phase or fewer than 10 allele observations"
            else:
                phase = np.ones(len(b.loci), dtype=float)
                weight = b.het
                hf_title = "Observed phased HF (input orientation) · grey = fewer than 10 allele observations"
            h1 = (b.h1 @ pool).toarray()
            h2 = (b.h2 @ pool).toarray()
            oriented = (phase[:, None] * h1 + (1 - phase[:, None]) * h2) * weight[
                :, None
            ]
            depth = (h1 + h2) * weight[:, None]
            lc = np.asarray(b.grid.chrom)[b.loci.marker]
            lp = ((b.grid.start.astype(float) + b.grid.end) / 2)[b.loci.marker]
            win_chroms, win_starts, win_ends, hf = [], [], [], []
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
                    hf.append(
                        np.divide(
                            num, den, out=np.full(len(cells), np.nan), where=den >= 10
                        )
                    )
            artist = interval_heatmap(
                axs[3],
                np.array(hf).T[order],
                np.asarray(win_chroms),
                np.asarray(win_starts),
                np.asarray(win_ends),
                layout,
                cmap=hf_cmap,
                vmin=0,
                vmax=1,
            )
            if artist is not None:
                fig.colorbar(
                    artist,
                    ax=axs[3],
                    pad=0.005,
                    fraction=0.012,
                    label="Phased HF = H1 / (H1 + H2)",
                )
        else:
            marker_heatmap(
                axs[3],
                np.full((len(cells), len(b.gene_markers)), np.nan),
                b.grid,
                b.gene_markers,
                layout,
                cmap=hf_cmap,
                vmin=0,
                vmax=1,
            )
            hf_title = "Observed phase-oriented HF · grey = unknown phase or fewer than 10 allele observations"
        titles.append(hf_title)
    for ax, title in zip(axs, titles):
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
    fig.suptitle(
        f"{calls.kind} evidence · {result.method} · baseline {calls.model.baseline_ploidy}N\nIdentical inferred group order in all panels; no truth used",
        fontsize=14,
    )
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncol=min(6, len(handles)),
    )
    return fig
