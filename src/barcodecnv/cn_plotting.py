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
    (1, 1): "#BDBDBD",
    (2, 0): "#AA4499",
    (2, 1): "#E69F00",
    (3, 0): "#662266",
    (2, 2): "#009E73",
    (3, 1): "#D55E00",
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
    from .genomic_plot import RegionLayout

    segments = (
        [(c, offset - lo, lo, hi) for _, c, lo, hi, offset in layout.segments]
        if isinstance(layout, RegionLayout)
        else [(c, offset, 0, length) for c, (offset, length) in layout.items()]
    )
    for chromosome, offset, region_left, region_right in segments:
        ix = np.flatnonzero(chrom == chromosome)
        if not len(ix):
            continue
        mid = (centers[ix[:-1]] + centers[ix[1:]]) / 2
        right[ix[:-1]], left[ix[1:]] = mid, mid
        used = ix[selected[ix] & (right[ix] > region_left) & (left[ix] < region_right)]
        for segment in np.split(used, np.flatnonzero(np.diff(used) > 1) + 1):
            if not len(segment):
                continue
            lo, hi = (
                max(left[segment[0]], region_left),
                min(right[segment[-1]], region_right),
            )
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


def validate_cn_opacity(value):
    if value not in ("posterior", "informativeness"):
        raise ValueError("cn_opacity must be posterior or informativeness")


def draw_calls(
    ax, calls, order, selected, layout, *, cn_palette="simple", cn_opacity="posterior"
):
    """Draw one call panel and return legend handles and a display explanation."""
    from .genomic_plot import marker_heatmap
    from .plotting import COLORS, _cn_colors

    validate_cn_palette(calls, cn_palette)
    validate_cn_opacity(cn_opacity)
    b = calls.discovery.prepared.bundle
    keep = selected[b.gene_markers]
    information = None
    if cn_opacity == "informativeness":
        information = np.nan_to_num(
            calls.assess_regions().marker_informativeness(
                len(b.grid), markers=b.gene_markers
            )[order]
        )
    if cn_palette == "simple":
        p = np.nan_to_num(calls.classes[order][:, b.gene_markers])
        if information is None:
            rgb = _cn_colors(p)
        else:
            colors = np.array([to_rgb(c) for c in COLORS])[p.argmax(-1)]
            rgb = 1 - information[..., None] * (1 - colors)
        handles = [
            Patch(facecolor=c, label=label)
            for c, label in zip(COLORS, calls.model.class_labels)
        ]
        description = "paler = lower class posterior support"
    else:
        pairs, state, support = _encode(calls, order)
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
    if information is not None:
        description = "paler = lower regional data informativeness · colours show displayed MAP states"
    rgb[:, ~keep] = [0.87, 0.87, 0.87]
    marker_heatmap(ax, rgb, b.grid, b.gene_markers, layout)
    if cn_palette == "cn_allele_symbols":
        _symbols(ax, b, layout, keep, pairs, state, support)
    from .genomic_plot import RegionLayout

    if not isinstance(layout, RegionLayout):
        handles.append(Patch(facecolor="#dddddd", label="Outside displayed region set"))
    return handles, description
