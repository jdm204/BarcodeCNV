"""Copy-state display schemes; allele labels ignore arbitrary homolog orientation."""

from dataclasses import dataclass

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Patch

CN_PALETTES = (
    "simple",
    "cn_imbalance_yellow",
    "cn_imbalance_dark",
    "cn_allele_symbols",
)


def validate_cn_palette(calls, palette):
    if palette not in CN_PALETTES:
        raise ValueError(f"cn_palette must be one of {CN_PALETTES}")
    if palette != "simple" and calls.kind != "dual":
        raise ValueError(
            "allele-aware cn_palette requires dual evidence; use 'simple' for counts"
        )


@dataclass(frozen=True)
class SegmentPosteriors:
    """Compact plotting columns with a marker-to-segment lookup."""

    index: np.ndarray
    probabilities: np.ndarray
    classes: np.ndarray


def _encode(calls, order, posteriors=None):
    from ..core.cn_states import state_configuration_groups

    markers = calls.gene_markers
    labels, groups = state_configuration_groups(calls.model, dual=True)
    pairs = tuple(tuple(map(int, lbl.split("+"))) for lbl in labels)
    if posteriors is None:
        p = calls.probabilities[np.ix_(order, markers)]
    else:
        p = posteriors.probabilities[order]
    q = np.stack([p[..., ids].sum(-1) for ids in groups], axis=-1)
    q = np.nan_to_num(q)
    state, support = q.argmax(-1), np.clip(q.max(-1), 0, 1)
    if posteriors is not None:
        idx = posteriors.index[markers]
        return pairs, state[:, idx], support[:, idx]
    return pairs, state, support


def _palette(pairs, name):
    cn = np.array([a + b for a, b in pairs])
    if np.any(cn > 6):
        raise ValueError("allele-aware palettes currently support CN0–6")
    imbalance = np.array([(a - b) / (a + b) if a + b else 0 for a, b in pairs])
    stops = {
        "cn_imbalance_yellow": ["#174B8C", "#F5F5F5", "#C24731"],
        "cn_imbalance_dark": ["#542788", "#F7F7F7", "#B35806"],
        "cn_allele_symbols": ["#005A8D", "#F5F5F5", "#C47900"],
    }
    colors = LinearSegmentedColormap.from_list(name, stops[name])(cn / 6)[:, :3]
    if name == "cn_imbalance_yellow":
        w = 0.65 * imbalance[:, None]
        colors = (1 - w) * colors + w * np.array(to_rgb("#F0D43A"))
    elif name == "cn_imbalance_dark":
        colors *= 1 - 0.48 * imbalance[:, None]
    colors[cn == 0] = to_rgb("#202020")
    return colors


def _symbols(ax, source, layout, selected, pairs, state, support):
    # A common physical lattice within each displayed interval avoids gene-density
    # dependent label clutter. Labels describe sampled MAP states, not boundaries.
    markers = source.gene_markers
    grid = source.grid
    chrom = np.asarray(grid.chrom)[markers]
    left = grid.start[markers].astype(float) - 1
    right = grid.end[markers].astype(float)
    centers = (left + right) / 2
    anchors = []
    from .genomic_plot import RegionLayout

    segments = (
        [(c, offset - lo, lo, hi) for _, c, lo, hi, offset in layout.segments]
        if isinstance(layout, RegionLayout)
        else [(c, offset, 0, length) for c, (offset, length) in layout.items()]
    )
    total_span_bp = sum(length for _, length in layout.values())
    min_label_spacing_mb = 25.0 if total_span_bp > 500_000_000 else 0.0
    last_x = -np.inf
    for chromosome, offset, region_left, region_right in segments:
        ix = np.flatnonzero(chrom == chromosome)
        if not len(ix):
            continue
        mid = (centers[ix[:-1]] + centers[ix[1:]]) / 2
        right[ix[:-1]], left[ix[1:]] = mid, mid
        used = ix[selected[ix] & (right[ix] > region_left) & (left[ix] < region_right)]
        if not len(used):
            continue
        gaps = np.diff(used) > 1
        if len(used) > 1:
            bp_gaps = left[used[1:]] - right[used[:-1]]
            gaps = gaps & (bp_gaps >= 5_000_000)
        for segment in np.split(used, np.flatnonzero(gaps) + 1):
            if not len(segment):
                continue
            lo, hi = (
                max(left[segment[0]], region_left),
                min(right[segment[-1]], region_right),
            )
            n = max(1, int(np.ceil((hi - lo) / 60e6)))
            for position in lo + (np.arange(n) + 0.5) * (hi - lo) / n:
                x = (offset + position) / 1e6
                if x - last_x < min_label_spacing_mb:
                    continue
                j = segment[np.argmin(abs(centers[segment] - position))]
                anchors.append((x, j))
                last_x = x
    for row in range(len(state)):
        for x, j in anchors:
            alpha = float(np.clip(support[row, j], 0, 1))
            if not np.isfinite(alpha) or alpha <= 0:
                continue
            major, minor = pairs[state[row, j]]
            ax.text(
                x,
                row,
                f"{major}+{minor}",
                ha="center",
                va="center",
                fontsize=6,
                color="black",
                alpha=alpha,
                bbox=dict(
                    facecolor="white", edgecolor="none", pad=0.5, alpha=0.75 * alpha
                ),
                clip_on=True,
                zorder=4,
            )


def validate_cn_opacity(value):
    if value not in ("posterior", "informativeness"):
        raise ValueError("cn_opacity must be posterior or informativeness")


def draw_calls(
    ax,
    calls,
    order,
    selected,
    layout,
    *,
    cn_palette="simple",
    cn_opacity="posterior",
    show_labels=False,
    posteriors=None,
):
    """Draw one call panel and return legend handles and a display explanation."""
    from .genomic_plot import marker_heatmap
    from .plotting import COLORS, _cn_colors

    validate_cn_palette(calls, cn_palette)
    validate_cn_opacity(cn_opacity)
    grid = calls.grid
    gene_markers = calls.gene_markers
    keep = selected[gene_markers]
    information = None
    if cn_opacity == "informativeness":
        information = np.nan_to_num(
            calls.assess_regions().marker_informativeness(
                len(grid), markers=gene_markers
            )[order]
        )
    if cn_palette == "simple":
        classes, columns = (
            (calls.classes, gene_markers)
            if posteriors is None
            else (posteriors.classes, posteriors.index[gene_markers])
        )
        p = np.nan_to_num(classes[np.ix_(order, columns)], copy=False)
        if information is None:
            rgb = _cn_colors(p)
        else:
            palette = np.array([to_rgb(c) for c in COLORS])
            colors = palette[p.argmax(-1) % len(palette)]
            rgb = 1 - information[..., None] * (1 - colors)
        handles = [
            Patch(facecolor=COLORS[i % len(COLORS)], label=label)
            for i, label in enumerate(calls.model.class_labels)
        ]
        description = "paler = lower class posterior support"
    else:
        pairs, state, support = _encode(calls, order, posteriors)
        if information is not None:
            support = information
        colors = _palette(pairs, cn_palette)
        rgb = 1 - support[..., None] * (1 - colors[state])
        if cn_palette == "cn_allele_symbols":
            totals = sorted(set(a + b for a, b in pairs))
            handles = [
                Patch(
                    facecolor=colors[
                        next(i for i, p in enumerate(pairs) if sum(p) == cn)
                    ],
                    label=f"CN{cn}",
                )
                for cn in totals
            ]
        else:
            handles = [
                Patch(facecolor=c, label=f"{a}+{b}") for (a, b), c in zip(pairs, colors)
            ]
        description = f"{cn_palette} · paler = lower unordered-state support"
    if information is not None:
        description = "paler = lower regional data informativeness · colours show displayed MAP states"
    if calls.kind == "dual" and show_labels:
        description += " · labels = major+minor copies (ASCN)"
    rgb[:, ~keep] = [0.87, 0.87, 0.87]
    # Omit internal unexpressed-gene holes (ref=0 inside a displayed segment) so
    # assessed segments render as solid blocks rather than zebra pinstripes, while
    # retaining grey tiles for markers genuinely outside the displayed region set.
    internal_hole = np.zeros(len(gene_markers), dtype=bool)
    if np.any(keep) and np.any(~keep):
        g_chrom = np.asarray(grid.chrom)[gene_markers]
        g_start = grid.start[gene_markers]
        g_end = grid.end[gene_markers]
        for seg in calls.segments.itertuples():
            ix_seg = np.asarray(seg.marker_indices, dtype=int)
            if not len(ix_seg) or not np.any(selected[ix_seg]):
                continue
            in_seg = (
                (~keep)
                & (g_chrom == seg.chromosome)
                & (g_start >= int(seg.start))
                & (g_end <= int(seg.end))
            )
            internal_hole |= in_seg
    display_idx = np.flatnonzero(~internal_hole)
    marker_heatmap(ax, rgb[:, display_idx], grid, gene_markers[display_idx], layout)
    if calls.kind == "dual" and show_labels:
        pairs, state, support = _encode(calls, order, posteriors)
        if information is not None:
            support = information
        _symbols(ax, calls, layout, keep, pairs, state, support)
    from .genomic_plot import RegionLayout

    if not isinstance(layout, RegionLayout):
        handles.append(Patch(facecolor="#dddddd", label="Outside displayed region set"))
    return handles, description
