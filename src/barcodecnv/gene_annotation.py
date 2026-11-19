"""Full-gene annotation of assessed intervals, independent of expression filtering.

Annotation input follows GTF: 1-based inclusive start/end. Output overlap
coordinates are explicitly 0-based half-open. Region bounds are the assessed
marker span, not inferred base-pair-precise biological breakpoints.
"""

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
    "fully_contained_across_profile",
    "in_expression",
    "used_in_region",
]


def region_genes(calls, genes, *, region_filter="all"):
    """Annotate full gene spans and check containment across conditional cut profiles.

    The profile flag requires the gene to remain inside this segment for every
    supported position of either adjacent cut, with the other cuts fixed.
    Assessment limits stay at the outermost measured base.
    """
    from .resource_set import Resources

    if isinstance(genes, Resources):
        genome = calls.prepared.genome

        def canonical(g):
            return "hg38" if g in ("hg38", "GRCh38") else g

        if canonical(genes.genome) != canonical(genome):
            raise ValueError(
                "annotation resources and prepared evidence genomes disagree"
            )
        genes = genes.genes
    if genes is None:
        raise ValueError("full gene annotation is required")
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
    for source, target in [("gene_symbol", "gene_name"), ("gene_type", "gene_biotype")]:
        if target not in annotation and source in annotation:
            annotation[target] = annotation[source]
    for key in ("gene_name", "gene_biotype", "strand"):
        if key not in annotation:
            annotation[key] = pd.NA
    e = calls.assess_regions()
    statuses = e.metrics_table().status.to_numpy()
    b = calls.prepared.bundle
    selected = calls.region_mask(region_filter=region_filter)
    used = dict(zip(b.gene_ids, b.gene_markers))
    # For whole-span containment only the innermost supported cut on each side
    # matters, including when a profile has several disconnected intervals.
    profiles = calls.profiles
    supported = profiles.loc[profiles.in_support.eq(True)]
    limits = supported.groupby("boundary_id").agg(
        leftmost=("gap_start", "min"), rightmost=("gap_end", "max")
    )
    inferred = set(
        calls.boundaries.loc[calls.boundaries.kind == "inferred_change", "boundary_id"]
    )
    rows = []
    for r, (a, z) in enumerate(zip(e.marker_starts, e.marker_stops)):
        if not selected[a:z].any():
            continue
        # Grid coordinates are 1-based inclusive. Include the last observed base.
        left = int(b.grid.start[a]) - 1
        right = int(b.grid.end[z - 1])
        segment = calls.segments.iloc[r]
        core_left, core_right = left, right
        for key in (segment.left_boundary, segment.right_boundary):
            if key in inferred and key not in limits.index:
                core_left = core_right = None
                break
            if key in limits.index:
                if key == segment.left_boundary:
                    core_left = max(core_left, limits.at[key, "rightmost"])
                else:
                    core_right = min(core_right, limits.at[key, "leftmost"])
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
                    pd.NA
                    if core_left is None
                    else core_left <= gleft and gright <= core_right,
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
