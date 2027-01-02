"""Physical chromosome coordinates shared by all genome heatmaps."""

import numpy as np

from ..core.genome import (
    DEFAULT_GENOME,
    get_genome,
    is_mitochondrial,
    normalize_chromosome,
)

MISSING_COLOR = "#e5e5e5"


class RegionLayout(dict):
    """Concatenated assessed intervals, with physical distance inside each interval.

    When ``min_gap_bp > 0``, unselected holes narrower than ``min_gap_bp`` (for
    example individual unexpressed genes with zero reference count inside an
    assessed segment) do not split an interval into fragments.
    """

    def __init__(self, grid, selected, *, min_gap_bp: int = 0):
        super().__init__()
        self.segments = []
        selected = np.asarray(selected, dtype=bool)
        if selected.shape != (len(grid),):
            raise ValueError("selected mask must match marker grid")
        chrom = np.asarray(grid.chrom)
        offset = 0
        for chromosome in dict.fromkeys(grid.chrom):
            used = np.flatnonzero(selected & (chrom == chromosome))
            if not len(used):
                continue
            gaps = np.diff(used) > 1
            if min_gap_bp > 0 and len(used) > 1:
                bp_gaps = grid.start[used[1:]] - grid.end[used[:-1]]
                gaps = gaps & (bp_gaps >= min_gap_bp)
            for ix in np.split(used, np.flatnonzero(gaps) + 1):
                if not len(ix):
                    continue
                left, right = int(grid.start[ix[0]]) - 1, int(grid.end[ix[-1]])
                key = f"{chromosome}:{left}–{right}"
                self[key] = (offset, right - left)
                self.segments.append((key, chromosome, left, right, offset))
                offset += right - left


def order_barcodes_by_group(groups, cells, barcodes):
    """Order barcodes by descending clone size, then descending cell count and name.

    Returns ``(order, boundaries)`` where unassigned barcodes (group 0) sit last
    and ``boundaries`` gives horizontal divider y-positions between groups.
    """
    groups = np.asarray(groups)
    gorder = sorted(set(groups) - {0}, key=lambda g: (-int(np.sum(groups == g)), g))
    if 0 in groups:
        gorder.append(0)
    order = np.array(
        [
            i
            for g in gorder
            for i in sorted(
                np.flatnonzero(groups == g),
                key=lambda i: (-cells[i], barcodes[i]),
            )
        ],
        dtype=int,
    )
    boundaries = np.cumsum([int(np.sum(groups == g)) for g in gorder])[:-1] - 0.5
    return order, boundaries


def call_row_order(calls, *, mask=None, posteriors=None):
    """Display ordering from CN-class marginals at assessed genes only."""
    gene_markers = calls.gene_markers
    selected = calls.assessed if mask is None else mask
    markers = gene_markers[selected[gene_markers]]
    values = (
        calls.classes[:, markers]
        if posteriors is None
        else posteriors.classes[:, posteriors.index[markers]]
    )
    return hierarchical_row_order(values.reshape(len(calls.barcodes), -1))


def hierarchical_row_order(values):
    """Average-linkage display ordering; missing features supply no distance."""
    from scipy.cluster.hierarchy import leaves_list, linkage

    values = np.asarray(values, dtype=float)
    if values.ndim != 2:
        raise ValueError("clustering requires a row × feature matrix")
    if len(values) < 2:
        return np.arange(len(values))
    x = values[:, np.isfinite(values).all(axis=0)]
    if not x.shape[1] or not np.any(np.ptp(x, axis=0)):
        return np.arange(len(values))
    return leaves_list(linkage(x, method="average", optimal_ordering=True))


def plot_layout(
    grid,
    selected,
    *,
    regions_only: bool,
    region_filter: str,
    genome=DEFAULT_GENOME,
    exclude_chromosomes: tuple[str, ...] = (),
):
    """Select clean whole-genome or gap-merged region coordinates for plotting."""
    if exclude_chromosomes:
        excluded = {normalize_chromosome(c) for c in exclude_chromosomes}
        selected = np.asarray(selected, dtype=bool) & np.array(
            [normalize_chromosome(c) not in excluded for c in grid.chrom], dtype=bool
        )
    if not regions_only:
        return genome_layout(
            grid, genome=genome, exclude_chromosomes=exclude_chromosomes
        )
    if region_filter == "all":
        try:
            return genome_layout(
                grid, genome=genome, exclude_chromosomes=exclude_chromosomes
            )
        except ValueError:
            return RegionLayout(grid, selected, min_gap_bp=5_000_000)
    return RegionLayout(grid, selected, min_gap_bp=5_000_000)


def genome_layout(
    grid,
    *,
    genome=DEFAULT_GENOME,
    chromosome_sizes=None,
    exclude_chromosomes: tuple[str, ...] = (),
):
    """Chromosome offsets and lengths in bp; never infer length from gene density."""
    if chromosome_sizes is None:
        try:
            sizes = get_genome(genome).chrom_lengths
        except ValueError as exc:
            raise ValueError(
                f"provide chromosome_sizes for plotting unregistered genome {genome!r}"
            ) from exc
    else:
        sizes = {
            "chr" + str(c).removeprefix("chr"): n for c, n in chromosome_sizes.items()
        }
    excluded = {normalize_chromosome(c) for c in exclude_chromosomes}
    layout = {}
    offset = 0
    chromosomes = np.asarray(grid.chrom)
    for chromosome in dict.fromkeys(grid.chrom):
        if normalize_chromosome(chromosome) in excluded:
            continue
        length = sizes.get("chr" + chromosome.removeprefix("chr"))
        if not isinstance(length, (int, np.integer)) or length <= 0:
            raise ValueError(
                f"provide a positive integer chromosome size for {chromosome}"
            )
        if grid.end[chromosomes == chromosome].max() > length:
            raise ValueError(
                f"marker coordinates exceed chromosome size for {chromosome}"
            )
        layout[chromosome] = (offset, length)
        offset += length
    return layout


def genome_layout_with_fallback(
    grid,
    *,
    genome=DEFAULT_GENOME,
    chromosome_sizes=None,
    segment_chroms=None,
    segment_ends=None,
    chromosome=None,
    exclude_mitochondrial: bool = False,
) -> dict[str, tuple[int, int]]:
    """Build physical chromosome offsets with fallback to observed coordinates for synthetic contigs."""
    try:
        full = genome_layout(
            grid,
            genome=genome,
            chromosome_sizes=chromosome_sizes,
        )
    except ValueError:
        full = {}
        offset = 0
        chroms_arr = np.asarray(grid.chrom)
        for ch in dict.fromkeys(grid.chrom):
            end_bp = int(grid.end[chroms_arr == ch].max())
            if segment_chroms is not None and segment_ends is not None:
                seg_ix = [i for i, sc in enumerate(segment_chroms) if sc == ch]
                if seg_ix:
                    end_bp = max(end_bp, int(np.max(np.asarray(segment_ends)[seg_ix])))
            length = max(1, end_bp)
            full[ch] = (offset, length)
            offset += length

    if chromosome is not None:
        if chromosome not in full:
            raise ValueError(f"no assessed intervals for {chromosome}")
        return {chromosome: (0, full[chromosome][1])}

    if not exclude_mitochondrial:
        return full

    filtered: dict[str, tuple[int, int]] = {}
    offset = 0
    for ch, (_, length) in full.items():
        if is_mitochondrial(ch):
            continue
        filtered[ch] = (offset, length)
        offset += length
    return filtered or full


def interval_heatmap(ax, values, chromosomes, left, right, layout, **options):
    """Plot disjoint half-open bp intervals; retain empty gaps as missing data."""
    if isinstance(layout, RegionLayout):
        values = np.asarray(values)
        chromosomes = np.asarray(chromosomes)
        left, right = np.asarray(left), np.asarray(right)
        pieces, cs, ls, rs = [], [], [], []
        for key, chromosome, lo, hi, _ in layout.segments:
            ix = (chromosomes == chromosome) & (right > lo) & (left < hi)
            pieces.append(values[:, ix])
            cs.extend([key] * int(ix.sum()))
            ls.extend(np.maximum(left[ix], lo) - lo)
            rs.extend(np.minimum(right[ix], hi) - lo)
        if not pieces or not any(v.shape[1] for v in pieces):
            ax.set_ylim(values.shape[0] - 0.5, -0.5)
            ax.set_xlim(0, 1)
            ax.text(
                0.5, 0.5, "No displayed regions", transform=ax.transAxes, ha="center"
            )
            return None
        return interval_heatmap(
            ax, np.concatenate(pieces, axis=1), cs, ls, rs, dict(layout), **options
        )
    values = np.asarray(values)
    chromosomes = np.asarray(chromosomes)
    left, right = np.asarray(left, float), np.asarray(right, float)
    rows = values.shape[0]
    artist = None
    for chromosome, (offset, length) in layout.items():
        ix = np.flatnonzero(chromosomes == chromosome)
        if not len(ix):
            continue
        starts, ends = left[ix], np.minimum(right[ix], length)
        if np.any(starts < 0) or np.any(ends <= starts):
            raise ValueError(f"invalid display intervals on {chromosome}")
        edges = np.unique(np.r_[starts, ends])
        positions = np.searchsorted(edges, starts)
        if len(np.unique(positions)) != len(ix) or np.any(edges[positions + 1] != ends):
            raise ValueError(f"overlapping display intervals on {chromosome}")
        # Explicit NaN cells keep gaps between covered HF bins blank. Marker
        # intervals already meet at midpoints and need no interpolation here.
        displayed = np.full((rows, len(edges) - 1, *values.shape[2:]), np.nan)
        displayed[:, positions] = values[:, ix]
        artist = ax.pcolormesh(
            (offset + edges) / 1e6,
            np.arange(rows + 1) - 0.5,
            np.ma.masked_invalid(displayed),
            shading="flat",
            rasterized=True,
            edgecolors="none",
            antialiased=False,
            **options,
        )
    ax.set_ylim(rows - 0.5, -0.5)
    ax.set_facecolor(MISSING_COLOR)
    ax.set_xlim(0, sum(length for _, length in layout.values()) / 1e6)
    return artist


def marker_heatmap(ax, values, grid, markers, layout, **options):
    """Each marker's colour extends to neighbouring midpoints, within its chromosome.

    No extrapolation to chromosome ends. Coincident genes share one interval and
    their finite values are averaged for display; stored values remain untouched.
    """
    markers, inverse = np.unique(markers, return_inverse=True)
    values = np.asarray(values)
    if len(markers) != values.shape[1]:
        source = np.moveaxis(values, 1, 0)
        totals = np.zeros((len(markers), *source.shape[1:]))
        counts = np.zeros_like(totals)
        supported = np.isfinite(source)
        np.add.at(totals, inverse, np.where(supported, source, 0))
        np.add.at(counts, inverse, supported)
        values = np.moveaxis(
            np.divide(
                totals, counts, out=np.full_like(totals, np.nan), where=counts > 0
            ),
            0,
            1,
        )
    else:
        # Reorder even when callers provide distinct markers out of grid order.
        values = values[:, np.argsort(inverse)]
    chromosomes = np.asarray(grid.chrom)[markers]
    left = grid.start[markers].astype(float) - 1
    right = np.maximum(grid.end[markers].astype(float), left + 1.0)
    centers = (left + right) / 2
    for chromosome in dict.fromkeys(chromosomes):
        ix = np.flatnonzero(chromosomes == chromosome)
        if len(ix) <= 1:
            continue
        # Nested GENCODE genes can have decreasing midpoints despite increasing starts;
        # partition display spans in strictly monotone midpoint order so left < right always holds.
        ix = ix[np.argsort(centers[ix], kind="mergesort")]
        c_ord = centers[ix]
        lo_bound = float(np.min(left[ix]))
        hi_bound = float(np.max(right[ix]))
        mids = 0.5 * (c_ord[:-1] + c_ord[1:])
        edges = np.empty(len(ix) + 1, dtype=float)
        edges[0] = min(lo_bound, float(c_ord[0]) - 0.5)
        edges[1:-1] = mids
        edges[-1] = max(hi_bound, float(c_ord[-1]) + 0.5)
        for k in range(1, len(edges)):
            if edges[k] <= edges[k - 1]:
                edges[k] = edges[k - 1] + 1.0
        left[ix] = edges[:-1]
        right[ix] = edges[1:]
    return interval_heatmap(ax, values, chromosomes, left, right, layout, **options)


def barcode_panel_height(
    n_rows: int,
    *,
    per_row: float = 0.22,
    min_height: float = 3.0,
    max_height: float = 14.0,
    pad: float = 0.0,
) -> float:
    """Compute a bounded figure/panel height in inches for ``n_rows`` barcodes."""
    return float(min(max_height, max(min_height, n_rows * per_row + pad)))


def label_barcode_axis(
    ax,
    order,
    groups,
    barcode_ids,
    cells,
    *,
    max_individual_labels: int = 60,
    fontsize: float = 7.5,
) -> None:
    """Label barcode rows individually for small cohorts or by clone block for large ones."""
    n_rows = len(order)
    if n_rows == 0:
        return
    if n_rows <= max_individual_labels:
        ax.set_yticks(
            range(n_rows),
            [
                f"{'U' if groups[i] == 0 else 'G' + str(groups[i])} | {barcode_ids[i]} ({cells[i]})"
                for i in order
            ],
            fontsize=fontsize,
        )
        return

    ordered_groups = np.asarray(groups)[order]
    ordered_cells = np.asarray(cells)[order]
    ticks: list[float] = []
    labels: list[str] = []
    if np.any(ordered_groups > 0):
        y = 0
        while y < n_rows:
            g = int(ordered_groups[y])
            y_end = y + 1
            while y_end < n_rows and int(ordered_groups[y_end]) == g:
                y_end += 1
            n_bc = y_end - y
            n_cells = int(ordered_cells[y:y_end].sum())
            g_lbl = "U" if g == 0 else f"G{g}"
            ticks.append(0.5 * (y + y_end - 1))
            labels.append(f"{g_lbl} ({n_bc} bc, {n_cells} cells)")
            y = y_end
    else:
        step = max(1, n_rows // 20)
        for y in range(0, n_rows, step):
            i = int(order[y])
            ticks.append(float(y))
            labels.append(f"{barcode_ids[i]} ({cells[i]})")
    ax.set_yticks(ticks, labels, fontsize=fontsize)


def label_genome_axis(ax, layout, *, coordinate_axis=False):
    if isinstance(layout, RegionLayout):
        ticks = [(offset + length / 2) / 1e6 for offset, length in layout.values()]
        labels = [
            f"{c}:{lo / 1e6:.2f}–{hi / 1e6:.2f}" for _, c, lo, hi, _ in layout.segments
        ]
    else:
        total_bp = sum(length for _, length in layout.values())
        # Hide labels for tiny contigs (e.g. chrMT = 16.5 kb) on multi-chromosome axes
        min_label_bp = 1_000_000 if total_bp > 100_000_000 else 0
        ticks, labels = [], []
        for chrom, (offset, length) in layout.items():
            if length >= min_label_bp:
                ticks.append((offset + length / 2) / 1e6)
                labels.append(chrom.removeprefix("chr"))
    ax.set_xticks(ticks, labels, fontsize=8)
    if isinstance(layout, RegionLayout):
        ax.tick_params(axis="x", labelrotation=90)
        ax.set_xlabel(
            "Assessed intervals (Mb); omitted gaps; widths show genomic distance"
        )
    else:
        ax.set_xlabel("Chromosome (genomic distance)")
    for offset, _ in list(layout.values())[1:]:
        ax.axvline(offset / 1e6, color="black", linewidth=0.4, alpha=0.5)
    if coordinate_axis:
        secondary = ax.secondary_xaxis("top")
        secondary.set_xlabel("Cumulative genomic position (Mb)")
        secondary.tick_params(labelsize=8)
