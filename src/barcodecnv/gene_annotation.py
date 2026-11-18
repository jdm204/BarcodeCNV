"""Full-gene annotation of assessed intervals, independent of expression filtering.

Annotation input follows GTF: 1-based inclusive start/end. Output overlap
coordinates are explicitly 0-based half-open. Region bounds are the assessed
marker span, not inferred base-pair-precise biological breakpoints.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .loading import read_gene_coordinates

COLUMNS = [
    "region_id",
    "region_status",
    "chromosome",
    "region_start",
    "region_end",
    "gene",
    "gene_name",
    "gene_biotype",
    "strand",
    "gene_start",
    "gene_end",
    "overlap_bp",
    "gene_overlap_fraction",
    "fully_contained",
    "in_expression",
    "used_in_region",
]


def gene_spans(genes):
    """Read gene annotations with validated one-based inclusive intervals."""
    annotation = read_gene_coordinates(genes)
    if not {"start", "end"}.issubset(annotation):
        raise ValueError(
            "gene annotation requires full start/end spans, not just positions"
        )
    for key in ("start", "end"):
        values = pd.to_numeric(annotation[key], errors="raise").to_numpy(dtype=float)
        if (
            not np.isfinite(values).all()
            or np.any(values < 1)
            or np.any(values != np.floor(values))
        ):
            raise ValueError(
                "gene start/end must be positive 1-based integer coordinates"
            )
        annotation[key] = values.astype(np.int64)
    if np.any(annotation.end < annotation.start):
        raise ValueError("gene end must not precede gene start")
    return annotation


def _full_annotation(genes, genome):
    from .resource_set import Resources

    if isinstance(genes, Resources):

        def canonical(g):
            return "hg38" if g in ("hg38", "GRCh38") else g

        if canonical(genes.genome) != canonical(genome):
            raise ValueError(
                "annotation resources and prepared evidence genomes disagree"
            )
        genes = genes.genes
    if genes is None:
        raise ValueError("full gene annotation is required")
    annotation = gene_spans(genes)
    for source, target in [("gene_symbol", "gene_name"), ("gene_type", "gene_biotype")]:
        if target not in annotation and source in annotation:
            annotation[target] = annotation[source]
    for key in ("gene_name", "gene_biotype", "strand"):
        if key not in annotation:
            annotation[key] = pd.NA
    return annotation


def region_genes(calls, genes, *, region_filter="all"):
    """One row per interval/gene overlap; retain all annotated gene biotypes."""
    annotation = _full_annotation(genes, calls.prepared.genome)
    e = calls.assess_regions()
    statuses = e.metrics_table().status.to_numpy()
    b = calls.prepared.bundle
    selected = calls.region_mask(region_filter=region_filter)
    used = dict(zip(b.gene_ids, b.gene_markers))
    rows = []
    for r, (a, z) in enumerate(zip(e.marker_starts, e.marker_stops)):
        if not selected[a:z].any():
            continue
        # Grid coordinates are 1-based inclusive. Include the last observed base.
        left = int(b.grid.start[a]) - 1
        right = int(b.grid.end[z - 1])
        chromosome = b.grid.chrom[a]
        overlap = annotation[
            (annotation.chromosome == chromosome)
            & (annotation.start - 1 < right)
            & (annotation.end > left)
        ]
        for gene in overlap.itertuples(index=False):
            gleft, gright = int(gene.start) - 1, int(gene.end)
            length = min(right, gright) - max(left, gleft)
            rows.append(
                [
                    f"R{r + 1:03d}",
                    statuses[r],
                    chromosome,
                    left,
                    right,
                    gene.gene,
                    gene.gene_name,
                    gene.gene_biotype,
                    gene.strand,
                    gleft,
                    gright,
                    length,
                    length / (gright - gleft),
                    left <= gleft and gright <= right,
                    gene.gene in used,
                    gene.gene in used and a <= used[gene.gene] < z,
                ]
            )
    return pd.DataFrame(rows, columns=COLUMNS)


def clone_genes(summary, genes, *, region_filter="all"):
    mapping = region_genes(summary.original.calls, genes, region_filter=region_filter)
    # Region coordinates in the summary remain under their original start/end
    # names; explicit gene/region overlap coordinates have their own names.
    return summary.table().merge(
        mapping.drop(columns="chromosome"),
        on="region_id",
        how="inner",
        validate="many_to_many",
    )


def annotated_clones(summary, genes, *, region_filter="all"):
    """One row per clone/region, including gene-free assessed intervals."""
    calls = summary.original.calls
    mapping = region_genes(calls, genes, region_filter=region_filter)
    selected = calls.region_mask(region_filter=region_filter)
    e = calls.assess_regions()
    ids = [
        f"R{i + 1:03d}"
        for i, (a, z) in enumerate(zip(e.marker_starts, e.marker_stops))
        if selected[a:z].any()
    ]
    table = summary.table()
    table = table[table.region_id.isin(ids)].copy()
    statuses = e.metrics_table().set_index("region_id").status
    table["region_status"] = table.region_id.map(statuses)
    grouped = {key: frame for key, frame in mapping.groupby("region_id", sort=False)}
    frames = [grouped.get(key, mapping.iloc[:0]) for key in table.region_id]
    table["gene_ids"] = [tuple(f.gene) for f in frames]
    table["gene_names"] = [
        tuple(None if pd.isna(x) else x for x in f.gene_name) for f in frames
    ]
    table["gene_count"] = [len(f) for f in frames]
    table["expression_gene_count"] = [int(f.in_expression.sum()) for f in frames]
    return table


@dataclass(frozen=True)
class CohortGeneCalls:
    """Full-annotation overlaps and barcode CN states conditional on the fitted cuts."""

    chromosome: str
    assessment: tuple
    overlaps: pd.DataFrame
    segment_states: pd.DataFrame

    def whole_gene_calls(self):
        """One row per barcode and gene lying wholly within one measured segment core."""
        return self.overlaps.loc[self.overlaps.whole_gene_resolved].merge(
            self.segment_states, on=["chromosome", "segment"], validate="many_to_many"
        )


def cohort_gene_calls(prepared, workspace, posterior, genes):
    """Map gene spans to segment cores and intervening breakpoint gaps.

    Report every annotated gene touching the assessed marker span. A core
    spans markers assigned to it under every structurally equivalent cut
    placement. A gene that reaches into
    a gap or beyond the assessment has only partial or uncertain assignment.
    Coordinates are zero-based, half-open. For a gap [a,z), the possible cut
    coordinates are a through z inclusive. Adjoining cores can meet at an
    exactly localized cut. State probabilities condition on the fitted cuts.
    """
    from .reference_edges import identifiable_gap_ranges
    from .region_states import _state_configuration_groups

    b, depth = prepared.bundle, workspace.reference.depth
    ix, grid = workspace.marker_indices, b.grid
    if b.barcodes != depth.data.group_ids or not grid.same_as(depth.data.grid):
        raise ValueError("prepared axes must match the native fit")
    g = depth.data.genes
    if len(g.marker) and not np.array_equal(b.gene_markers[g.gene], g.marker):
        raise ValueError("gene markers differ from the fitted observations")
    cuts = posterior.cuts
    if cuts[0] != 0 or cuts[-1] != len(ix) or np.any(np.diff(cuts) <= 0):
        raise ValueError("posterior partition must match the fitted domain")
    chrom = grid.chrom[ix[0]]
    start, end = int(grid.start[ix[0]] - 1), int(grid.end[ix[-1]])
    annotation = _full_annotation(genes, prepared.genome)
    a = annotation.loc[
        (annotation.chromosome == chrom)
        & (annotation.end > start)
        & (annotation.start - 1 < end),
        ["gene", "gene_name", "gene_biotype", "strand", "chromosome", "start", "end"],
    ].copy()
    a.rename(columns={"start": "gene_start", "end": "gene_end"}, inplace=True)
    a.gene_start -= 1
    a["in_expression"] = a.gene.isin(b.gene_ids)
    a["marker_in_fitted_grid"] = a.gene.isin(
        np.asarray(b.gene_ids)[np.isin(b.gene_markers, ix)]
    )
    a["fully_assessed"] = (a.gene_start >= start) & (a.gene_end <= end)
    regions, calls = [], []
    p = posterior.barcode_segment_probabilities
    model = depth.model
    if p.shape != (len(b.barcodes), len(cuts) - 1, len(model.states)):
        raise ValueError("posterior axes must match the workspace")
    labels, groups = _state_configuration_groups(model, model.evidence_kind == "dual")
    totals = np.asarray([state.total_cn for state in model.states])
    altered = model.state_classes != 0
    bounds = identifiable_gap_ranges(workspace, posterior)
    cursor = start
    for j, (first, stop) in enumerate(zip(bounds[:-1, 1], bounds[1:, 0])):
        if first < stop:
            left = int(grid.start[ix[first]] - 1)
            right = int(grid.end[ix[stop - 1]])
            if cursor < left:
                regions.append(("breakpoint_gap", pd.NA, cursor, left))
            regions.append(("segment_core", j + 1, left, right))
            cursor = right
        else:
            left = right = pd.NA
        probs = p[:, j]
        grouped = np.column_stack([probs[:, states].sum(axis=1) for states in groups])
        best = grouped.argmax(axis=1)
        calls.append(
            pd.DataFrame(
                dict(
                    chromosome=chrom,
                    segment=j + 1,
                    segment_start=left,
                    segment_end=right,
                    baseline_ploidy=model.baseline_ploidy,
                    barcode=b.barcodes,
                    alteration_probability=probs[:, altered].sum(axis=1),
                    state=np.asarray(labels)[best],
                    state_probability=grouped[np.arange(len(best)), best],
                    expected_total_cn=probs @ totals,
                )
            )
        )
        if posterior.inferred_groups:
            frame = calls[-1]
            frame["group"] = posterior.inferred_groups
            unresolved = frame.group == 0
            frame.loc[unresolved, "state"] = pd.NA
            frame.loc[
                unresolved,
                ["expected_total_cn", "alteration_probability", "state_probability"],
            ] = np.nan
    pieces = []
    for kind, segment, left, right in regions:
        part = a.loc[(a.gene_start < right) & (a.gene_end > left)].copy()
        part["kind"] = kind
        part["segment"] = pd.array([segment] * len(part), dtype="Int64")
        part["region_start"], part["region_end"] = left, right
        part["overlap_start"] = np.maximum(part.gene_start, left)
        part["overlap_end"] = np.minimum(part.gene_end, right)
        part["overlap_bp"] = part.overlap_end - part.overlap_start
        part["whole_gene_resolved"] = (
            (kind == "segment_core")
            & (part.gene_start >= left)
            & (part.gene_end <= right)
        )
        pieces.append(part)
    return CohortGeneCalls(
        chrom,
        (start, end),
        pd.concat(pieces, ignore_index=True),
        pd.concat(calls, ignore_index=True),
    )
