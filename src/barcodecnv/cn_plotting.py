"""Copy-state display schemes; allele labels ignore arbitrary homolog orientation."""

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

CN_PALETTES = (
    "simple",
    "allele_states",
    "cn_imbalance_yellow",
    "cn_imbalance_dark",
    "cn_allele_symbols",
)
_STATE_COLORS = {
    (0, 0): "#202020",
    (1, 0): "#332288",
    (1, 1): "#0072B2",
    (2, 0): "#AA4499",
    (2, 1): "#8C8C8C",
    (3, 0): "#662266",
    (2, 2): "#009E73",
    (3, 1): "#E69F00",
    (4, 0): "#CC79A7",
    (3, 2): "#56B4E9",
    (4, 1): "#A65F00",
    (5, 0): "#DDAACC",
    (3, 3): "#004C4C",
    (4, 2): "#F0E442",
    (5, 1): "#663900",
    (6, 0): "#443344",
}


def validate_cn_palette(calls, palette):
    if palette not in CN_PALETTES:
        raise ValueError(f"cn_palette must be one of {CN_PALETTES}")
    if palette != "simple" and calls.kind != "dual":
        raise ValueError(
            "allele-aware cn_palette requires dual evidence; use 'simple' for counts"
        )


def _encode(calls, order):
    markers = calls.discovery.prepared.bundle.gene_markers
    pairs = tuple(
        dict.fromkeys((max(s.h1, s.h2), min(s.h1, s.h2)) for s in calls.model.states)
    )
    p = calls.probabilities[order][:, markers]
    q = np.stack(
        [
            p[
                ...,
                [
                    i
                    for i, s in enumerate(calls.model.states)
                    if (max(s.h1, s.h2), min(s.h1, s.h2)) == pair
                ],
            ].sum(-1)
            for pair in pairs
        ],
        axis=-1,
    )
    q = np.nan_to_num(q)
    return pairs, q.argmax(-1), q.max(-1)


def _palette(pairs, name):
    if name == "allele_states":
        return np.array([to_rgb(_STATE_COLORS[p]) for p in pairs])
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


def _symbols(ax, bundle, layout, selected, pairs, state, support):
    # A common physical lattice within each displayed interval avoids gene-density
    # dependent symbol clutter. Symbols describe sampled MAP states, not boundaries.
    markers = bundle.gene_markers
    chrom = np.asarray(bundle.grid.chrom)[markers]
    left = bundle.grid.start[markers].astype(float) - 1
    right = bundle.grid.end[markers].astype(float)
    centers = (left + right) / 2
    anchors = []
    for chromosome, (offset, _) in layout.items():
        ix = np.flatnonzero(chrom == chromosome)
        if not len(ix):
            continue
        mid = (centers[ix[:-1]] + centers[ix[1:]]) / 2
        right[ix[:-1]], left[ix[1:]] = mid, mid
        used = ix[selected[ix]]
        for segment in np.split(used, np.flatnonzero(np.diff(used) > 1) + 1):
            if not len(segment):
                continue
            lo, hi = left[segment[0]], right[segment[-1]]
            n = max(1, int(np.ceil((hi - lo) / 18e6)))
            for position in lo + (np.arange(n) + 0.5) * (hi - lo) / n:
                j = segment[np.argmin(abs(centers[segment] - position))]
                anchors.append(((offset + position) / 1e6, j))
    for loh, marker, size in [(False, ".", 15), (True, "x", 20)]:
        xs, ys, rgba = [], [], []
        for row in range(len(state)):
            for x, j in anchors:
                major, minor = pairs[state[row, j]]
                if major == minor or (minor == 0) != loh:
                    continue
                xs.append(x)
                ys.append(row)
                rgba.append((0, 0, 0, support[row, j]))
        if xs:
            ax.scatter(xs, ys, marker=marker, s=size, c=rgba, linewidths=0.85, zorder=4)


def draw_calls(ax, calls, order, selected, layout, *, cn_palette="simple"):
    """Draw one call panel and return legend handles and a display explanation."""
    from .genomic_plot import marker_heatmap
    from .plotting import COLORS, _cn_colors

    validate_cn_palette(calls, cn_palette)
    b = calls.discovery.prepared.bundle
    keep = selected[b.gene_markers]
    if cn_palette == "simple":
        rgb = _cn_colors(np.nan_to_num(calls.classes[order][:, b.gene_markers]))
        handles = [
            Patch(facecolor=c, label=label)
            for c, label in zip(COLORS, calls.model.class_labels)
        ]
        description = ""
    else:
        pairs, state, support = _encode(calls, order)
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
            handles += [
                Line2D(
                    [],
                    [],
                    marker=".",
                    color="black",
                    ls="none",
                    label="Partial imbalance",
                ),
                Line2D([], [], marker="x", color="black", ls="none", label="LOH"),
                Patch(
                    facecolor="white",
                    edgecolor="black",
                    label="No symbol: balanced / CN0",
                ),
            ]
        else:
            handles = [
                Patch(facecolor=c, label=f"{a}+{b}") for (a, b), c in zip(pairs, colors)
            ]
        description = f"{cn_palette} · paler = lower unordered-state support"
    rgb[:, ~keep] = [0.87, 0.87, 0.87]
    marker_heatmap(ax, rgb, b.grid, b.gene_markers, layout)
    if cn_palette == "cn_allele_symbols":
        _symbols(ax, b, layout, keep, pairs, state, support)
    handles.append(Patch(facecolor="#dddddd", label="Outside displayed region set"))
    return handles, description
