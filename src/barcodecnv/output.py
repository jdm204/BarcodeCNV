"""Full-gene annotation of assessed intervals, independent of expression filtering.

Annotation input follows GTF: 1-based inclusive start/end. Output overlap
coordinates are explicitly 0-based half-open. Region bounds are the assessed
marker span, not inferred base-pair-precise biological breakpoints.
"""

import numpy as np
import pandas as pd

from .core.gene_overlap import (
    REGION_GENES_COLUMNS,
    normalize_annotation_columns,
    overlap_intervals_with_genes,
)
from .core.genome import DEFAULT_GENOME
from .io.loading import (
    normalize_gene_annotation,
    read_gene_coordinates,
    unwrap_gene_annotation,
)
from .io.prepared_io import verified_provenance_genes_path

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


def gene_spans(genes, *, genome: str | None = None):
    """Read gene annotations with validated one-based inclusive intervals."""
    return normalize_gene_annotation(
        genes, require_gene=True, require_spans=True, genome=genome
    )


def _full_annotation(genes, genome):
    if genes is None:
        raise ValueError("full gene annotation is required")
    return normalize_annotation_columns(gene_spans(genes, genome=genome))


def region_genes(calls, genes, *, region_filter="all"):
    """One row per interval/gene overlap; retain all annotated gene biotypes."""
    calls._require_prepared("region_genes")
    annotation = _full_annotation(genes, calls.prepared.genome)
    e = calls.assess_regions()
    statuses = e.metrics_table().status.to_numpy()
    b = calls.prepared.bundle
    selected = calls.region_mask(region_filter=region_filter)

    region_rows = []
    status_by_rid = {}
    bounds_by_rid = {}
    for r, (a, z) in enumerate(zip(e.marker_starts, e.marker_stops)):
        if not selected[a:z].any():
            continue
        rid = f"R{r + 1:03d}"
        # Grid coordinates are 1-based inclusive. Include the last observed base.
        region_rows.append(
            (rid, b.grid.chrom[a], int(b.grid.start[a]) - 1, int(b.grid.end[z - 1]))
        )
        status_by_rid[rid] = statuses[r]
        bounds_by_rid[rid] = (a, z)

    regions_df = pd.DataFrame(
        region_rows, columns=["region_id", "chromosome", "start", "end"]
    )
    ov = overlap_intervals_with_genes(
        regions_df, annotation, expression_genes=b.gene_ids
    )
    if ov.empty:
        return pd.DataFrame(columns=COLUMNS)

    used = dict(zip(b.gene_ids, b.gene_markers))
    ov["region_status"] = ov["region_id"].map(status_by_rid)
    ov["used_in_region"] = [
        gene in used and bounds_by_rid[rid][0] <= used[gene] < bounds_by_rid[rid][1]
        for rid, gene in zip(ov["region_id"], ov["gene"])
    ]
    return ov[COLUMNS]


def composed_gene_states(states, mapping):
    """Keep each intersection separately when a breakpoint runs through a gene."""
    columns = [
        "group",
        "state",
        "conditional_support",
        "call_source",
        "region_id",
        "segment_region_id",
        "chromosome",
    ]
    keys = ["region_id", "segment_region_id", "chromosome"]
    return states[columns].merge(mapping, on=keys, how="inner", sort=False)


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


def _coerce_export_annotation(genes, genome: str) -> pd.DataFrame:
    """Load gene spans for region_genes.tsv, accepting position-only gene tables too."""
    try:
        return _full_annotation(genes, genome)
    except ValueError as exc:
        if "start/end spans" not in str(exc):
            raise
        src = unwrap_gene_annotation(genes, genome=genome)
        ann = read_gene_coordinates(src).copy()
        pos = pd.to_numeric(ann["position"], errors="raise").to_numpy(dtype=np.int64)
        ann["start"] = pos
        ann["end"] = pos
        return normalize_annotation_columns(ann)


def _resolve_gene_annotation_for_export(
    prepared, *, genes=None, genome: str = DEFAULT_GENOME
) -> tuple[pd.DataFrame, str]:
    """Resolve gene span annotation from explicit input, verified provenance GTF, or bundle."""
    eff_genome = prepared.genome if prepared is not None else genome
    if genes is not None:
        return _coerce_export_annotation(genes, eff_genome), "explicit"

    if prepared is not None:
        # Propagates ValueError if the recorded file's SHA-256 changed since preparation.
        verified_path = verified_provenance_genes_path(prepared)
        if verified_path is not None:
            try:
                return _coerce_export_annotation(
                    verified_path, eff_genome
                ), "provenance"
            except (ValueError, OSError):
                pass

        b = prepared.bundle
        chroms = [str(b.grid.chrom[int(m)]) for m in b.gene_markers]
        starts = (
            np.asarray(b.gene_starts, dtype=np.int64)
            if b.gene_starts is not None
            else np.asarray(b.grid.start[b.gene_markers], dtype=np.int64)
        )
        ends = (
            np.asarray(b.gene_ends, dtype=np.int64)
            if b.gene_ends is not None
            else np.asarray(b.grid.end[b.gene_markers], dtype=np.int64)
        )
        ann = pd.DataFrame(
            {
                "gene": list(b.gene_ids),
                "chromosome": chroms,
                "start": starts,
                "end": ends,
                "gene_name": pd.NA,
                "gene_biotype": pd.NA,
                "strand": pd.NA,
            }
        )
        return ann, "bundle"

    raise ValueError("region_genes requires prepared evidence or explicit genes")


def interval_genes(
    regions_df: pd.DataFrame,
    prepared,
    *,
    genes=None,
    genome: str = DEFAULT_GENOME,
    expression_genes=None,
) -> tuple[pd.DataFrame, str]:
    """Map unique 0-based half-open regions to overlapping genes (one row per pair).

    ``regions_df`` must contain ``region_id``, ``chromosome``, ``start``, and
    ``end``. Output includes both ``region_id`` (matching ``clone_states.tsv``)
    and ``segment_region_id`` (base Stage-2 ID matching ``subclonal_states.tsv``
    and ``informativeness.tsv``).
    """
    annotation, source = _resolve_gene_annotation_for_export(
        prepared, genes=genes, genome=genome
    )
    if regions_df.empty or annotation.empty:
        return pd.DataFrame(columns=REGION_GENES_COLUMNS), source

    if prepared is not None:
        expression_genes = prepared.bundle.gene_ids
    return (
        overlap_intervals_with_genes(
            regions_df, annotation, expression_genes=expression_genes
        ),
        source,
    )
