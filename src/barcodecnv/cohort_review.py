"""Measured regional signal and conditional copy-number support on a native fit."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from .smoothing import infercnv_smoothing


def _smooth(counts, chrom, reference, genes, window):
    result = np.full(counts.shape, np.nan)
    samples = counts[genes].sum(axis=0) > 0
    ref = reference[genes]
    if samples.any() and ref.sum() > 0:
        selected = np.ix_(genes, samples)
        matrix = counts[selected]
        ref = ref * (np.median(matrix.sum(axis=0)) / ref.sum())
        result[selected] = infercnv_smoothing(
            matrix, chrom[genes], reference=ref, window_length=window
        )
    return result


@dataclass(frozen=True)
class CohortRegionReview:
    chromosome: str
    bounds: tuple
    barcodes: tuple
    window_length: int
    dual: bool
    genes: pd.DataFrame
    alleles: pd.DataFrame
    segments: pd.DataFrame
    evidence: pd.DataFrame

    def plot(self, *, labels=None):
        """Return a figure. Optional barcode display labels have no effect on inference."""
        import matplotlib.pyplot as plt
        from matplotlib.collections import PolyCollection
        from matplotlib.colors import Normalize

        titles = [
            "Smoothed expression relative to the external reference",
            "Smoothed expression relative to the barcode cohort",
        ]
        if self.dual:
            titles.append("Measured input haplotype 1 fraction")
        titles.append("Posterior mean total copy number")
        fig, axes = plt.subplots(
            len(titles),
            1,
            sharex=True,
            figsize=(10, len(titles) * max(2, 0.16 * len(self.barcodes) + 0.9)),
            layout="constrained",
        )
        row = {b: i for i, b in enumerate(self.barcodes)}
        expr = (
            self.genes.groupby(["marker_bp", "barcode"], sort=True)[
                ["external_relative", "cohort_relative"]
            ]
            .mean()
            .reset_index()
        )
        positions = np.unique(expr.marker_bp)
        # Render an assayed position near its neighbours, leaving long gaps blank.
        delta = np.diff(positions)
        cap = np.median(delta) if len(delta) else max(1, np.ptp(self.bounds) / 150)
        widths = np.minimum(np.r_[cap, delta, cap], cap) / 2
        index = np.searchsorted(positions, expr.marker_bp)
        x = expr.marker_bp.to_numpy()
        limit = 1.0

        def paint(ax, left, right, ids, values, norm, cmap):
            y = np.array([row[b] for b in ids])
            vertices = np.stack(
                [
                    np.column_stack((edge / 1e6, y + dy))
                    for edge, dy in (
                        (left, -0.47),
                        (right, -0.47),
                        (right, 0.47),
                        (left, 0.47),
                    )
                ],
                axis=1,
            )
            artist = PolyCollection(
                vertices,
                array=np.ma.masked_invalid(np.asarray(values, dtype=float)),
                norm=norm,
                cmap=cmap,
                edgecolors="none",
                rasterized=True,
            )
            ax.add_collection(artist)
            return artist

        def scale(ax, artist, label):
            fig.colorbar(artist, ax=ax, pad=0.015, aspect=18).set_label(label)

        for ax, key in zip(axes[:2], ("external_relative", "cohort_relative")):
            artist = paint(
                ax,
                x - widths[index],
                x + widths[index + 1],
                expr.barcode,
                expr[key].to_numpy(),
                Normalize(-limit, limit),
                "RdBu_r",
            )
            if not expr[key].notna().any():
                ax.text(
                    0.5,
                    0.5,
                    "No expression measurements with this reference",
                    ha="center",
                    transform=ax.transAxes,
                )
            scale(ax, artist, "Smoothed log₂")
        if self.dual:
            a = self.alleles
            ax = axes[-2]

            def size(d):
                return 4 + 5 * np.log2(1 + d)

            points = ax.scatter(
                a.position / 1e6,
                a.barcode.map(row),
                c=a.h1_fraction,
                s=size(a.depth),
                cmap="PuOr",
                vmin=0,
                vmax=1,
                linewidths=0,
            )
            scale(ax, points, "H1 / depth")
            for d in (1, 10, 100):
                ax.scatter([], [], s=size(d), c="#525252", label=str(d))
            ax.legend(
                title="Reads",
                loc="lower left",
                bbox_to_anchor=(0.5, 1.0),
                ncol=3,
                fontsize=7,
                title_fontsize=7,
                frameon=False,
            )
        seg = self.segments
        ceiling = max(3.0, seg.mean_cn.max()) if len(seg) else 3.0
        artist = paint(
            axes[-1],
            seg.start.to_numpy(),
            seg.end.to_numpy(),
            seg.barcode,
            seg.mean_cn.to_numpy(),
            Normalize(0, ceiling),
            "viridis",
        )
        scale(axes[-1], artist, "Copies")
        gaps = self.evidence.query("kind == 'cut' and measure == 'total_cn'")
        for ax, title in zip(axes, titles):
            ax.set_title(title, loc="left", fontsize=10)
            for cut in gaps.itertuples():
                ax.axvspan(cut.start / 1e6, cut.end / 1e6, color="#008883", alpha=0.16)
                ax.axvline(
                    (cut.start + cut.end) / 2e6, color="#006760", ls="--", lw=0.8
                )
            tick = np.arange(0, len(row), max(1, len(row) // 35))
            ax.set_yticks(
                tick,
                [(labels or {}).get(self.barcodes[i], self.barcodes[i]) for i in tick],
                fontsize=7,
            )
            ax.set_ylim(len(row) - 0.5, -0.5)
            ax.set_xlim(np.array(self.bounds) / 1e6)
        axes[-1].set_xlabel(f"{self.chromosome} position (Mb)")
        fig.suptitle(
            f"{self.chromosome}   ·   {self.window_length}-gene smoothing   ·   teal bands mark fitted breakpoint gaps",
            fontsize=12,
        )
        return fig


def cohort_region_review(
    bundle,
    workspace,
    posterior,
    *,
    start=None,
    end=None,
    barcodes=None,
    window_length=11,
):
    """Use a zero-based, half-open display interval on the fitted chromosome.

    Smooth the complete assay before cropping or ordering rows. The median of
    barcode library fractions supplies the cohort reference. External smoothing
    uses reference-backed genes only. Conditional cohort probabilities always
    include every fitted chain. Blank HF positions have no measured reads.
    """
    depth = workspace.reference.depth
    data, model = depth.data, depth.model
    grid, ix = bundle.grid, workspace.marker_indices
    if data.group_ids != bundle.barcodes or not grid.same_as(data.grid):
        raise ValueError("barcode and genomic axes must match the native fit")
    if (
        not isinstance(window_length, int)
        or window_length < 1
        or window_length % 2 == 0
    ):
        raise ValueError("smoothing window must be a positive odd integer")
    lo = int(grid.start[ix[0]] - 1) if start is None else start
    hi = int(grid.end[ix[-1]]) if end is None else end
    if not (
        isinstance(lo, (int, np.integer))
        and isinstance(hi, (int, np.integer))
        and 0 <= lo < hi
    ):
        raise ValueError("supply a nonempty zero-based half-open display interval")
    ids = bundle.barcodes if barcodes is None else tuple(barcodes)
    if not ids or len(set(ids)) != len(ids) or set(ids) - set(bundle.barcodes):
        raise ValueError("supply unique barcodes from the fitted cohort")
    all_ids = np.asarray(bundle.barcodes)
    rows = np.array([bundle.barcodes.index(b) for b in ids])
    member = bundle.membership
    pool = csr_matrix(
        (np.ones(len(member), dtype=np.int64), (np.arange(len(member)), member)),
        shape=(len(member), len(all_ids)),
    )
    counts = (bundle.expression @ pool).toarray()
    lib = np.asarray(bundle.libraries @ pool).ravel()
    g = data.genes
    if (
        not np.array_equal(counts[g.gene, g.group], g.count)
        or not np.array_equal(bundle.gene_markers[g.gene], g.marker)
        or not np.array_equal(
            lib[g.group] * bundle.reference_fractions[g.gene], g.expected
        )
    ):
        raise ValueError("prepared expression differs from the fitted observations")

    chrom = np.asarray(grid.chrom)
    chromosome = chrom[ix[0]]
    gm = bundle.gene_markers
    pos = (grid.start[gm] - 1 + grid.end[gm]) / 2
    visible = np.flatnonzero((chrom[gm] == chromosome) & (pos >= lo) & (pos < hi))
    ref = bundle.reference_fractions
    ext = _smooth(counts, chrom[gm], ref, ref > 0, window_length)
    cohort = _smooth(
        counts,
        chrom[gm],
        np.median(counts / lib, axis=1),
        np.ones(len(ref), bool),
        window_length,
    )
    i, b = np.repeat(visible, len(ids)), np.tile(rows, len(visible))
    genes = pd.DataFrame(
        dict(
            gene=np.asarray(bundle.gene_ids)[i],
            marker_bp=pos[i],
            barcode=all_ids[b],
            counts=counts[i, b],
            reference_expected=ref[i]
            * lib[b]
            * np.exp(workspace.reference.parameters.mu),
            external_relative=ext[i, b],
            cohort_relative=cohort[i, b],
            in_fitted_grid=np.isin(gm[i], ix),
        )
    )
    dual = model.evidence_kind == "dual"
    loci = bundle.loci
    take = (
        np.flatnonzero(
            (chrom[loci.marker] == chromosome)
            & (loci.position > lo)
            & (loci.position <= hi)
        )
        if dual
        else np.array([], dtype=int)
    )
    # Check the original allele records on the fitted markers before slicing display rows.
    if dual:
        fitted_loci = np.flatnonzero(np.isin(loci.marker, ix))
        records = data.alleles
        if (
            not np.array_equal(loci.marker, data.loci.marker)
            or not np.array_equal(loci.position, data.loci.position)
            or not np.array_equal(bundle.het[records.locus], records.het)
        ):
            raise ValueError("prepared allele loci differ from the native fit")
        for matrix, reads in ((bundle.h1, records.h1), (bundle.h2, records.h2)):
            actual = (matrix[fitted_loci] @ pool).tocsr()
            recorded = csr_matrix(
                (reads, (np.searchsorted(fitted_loci, records.locus), records.group)),
                shape=actual.shape,
            )
            if (actual != recorded).nnz:
                raise ValueError("prepared alleles differ from the fitted observations")
    a, z = [
        (matrix[take] @ pool[:, rows]).toarray() for matrix in (bundle.h1, bundle.h2)
    ]
    s, r = np.nonzero(a + z)
    n = a[s, r] + z[s, r]
    alleles = pd.DataFrame(
        dict(
            locus=take[s],
            position=loci.position[take[s]],
            barcode=all_ids[rows[r]],
            h1=a[s, r],
            h2=z[s, r],
            depth=n,
            h1_fraction=a[s, r] / n,
            heterozygosity=bundle.het[take[s]],
            in_fitted_grid=np.isin(loci.marker[take[s]], ix),
        )
    )
    ev = posterior.cohort_evidence(model, grid, ix)
    from .reference_edges import identifiable_gap_ranges

    bounds = identifiable_gap_ranges(workspace, posterior)
    # Preserve the chosen marker gap alongside its identifiable coordinate span.
    ev["fitted_start"], ev["fitted_end"] = ev.start, ev.end
    for measure in ev.measure.unique():
        at_cut = (ev.kind == "cut") & (ev.measure == measure)
        ev.loc[at_cut, "start"] = grid.end[ix[bounds[1:-1, 0] - 1]]
        ev.loc[at_cut, "end"] = grid.start[ix[bounds[1:-1, 1]]] - 1
        at_segment = (ev.kind == "segment") & (ev.measure == measure)
        ev.loc[at_segment, "start"] = grid.start[ix[bounds[:-1, 1]]] - 1
        ev.loc[at_segment, "end"] = grid.end[ix[bounds[1:, 0] - 1]]
    ev = ev.loc[(ev.kind == "cut") | (ev.end > ev.start)]
    # Gap endpoints are inclusive, segment ends are exclusive.
    ev = ev.loc[
        (ev.start < hi) & ((ev.end > lo) | ((ev.kind == "cut") & (ev.end == lo)))
    ].reset_index(drop=True)
    cn = posterior.barcode_segment_probabilities
    if cn.shape != (len(all_ids), len(posterior.cuts) - 1, len(model.states)):
        raise ValueError("posterior axes must match the fitted domain")
    copies = np.array([state.total_cn for state in model.states])
    segments = []
    for j, (first, stop) in enumerate(zip(bounds[:-1, 1], bounds[1:, 0])):
        left, right = grid.start[ix[first]] - 1, grid.end[ix[stop - 1]]
        if first < stop and left < hi and right > lo:
            mean_cn = cn[rows, j] @ copies
            if posterior.inferred_groups:
                mean_cn[np.asarray(posterior.inferred_groups)[rows] == 0] = np.nan
            segments.extend(zip(ids, [left] * len(ids), [right] * len(ids), mean_cn))
    return CohortRegionReview(
        chromosome,
        (lo, hi),
        ids,
        window_length,
        dual,
        genes,
        alleles,
        pd.DataFrame(segments, columns=["barcode", "start", "end", "mean_cn"]),
        ev,
    )
