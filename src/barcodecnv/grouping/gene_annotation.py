"""Full-gene annotation of assessed intervals, independent of expression filtering.

Annotation input follows GTF: 1-based inclusive start/end. Output overlap
coordinates are explicitly 0-based half-open. Region bounds are the assessed
marker span, not inferred base-pair-precise biological breakpoints.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from ..genome import normalize_chromosome
from ..io.loading import read_gene_coordinates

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

REGION_GENES_COLUMNS = [
    "region_id",
    "segment_region_id",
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
    from ..prep.resource_set import Resources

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


def _coerce_export_annotation(genes, genome: str) -> pd.DataFrame:
    """Load gene spans for region_genes.tsv, accepting position-only gene tables too."""
    try:
        return _full_annotation(genes, genome)
    except ValueError as exc:
        if "start/end spans" not in str(exc):
            raise
        from ..prep.resource_set import Resources

        src = genes.genes if isinstance(genes, Resources) else genes
        ann = read_gene_coordinates(src)
        pos = pd.to_numeric(ann["position"], errors="raise").to_numpy(dtype=np.int64)
        ann = ann.copy()
        ann["start"] = pos
        ann["end"] = pos
        for s_col, t_col in [
            ("gene_symbol", "gene_name"),
            ("gene_type", "gene_biotype"),
        ]:
            if t_col not in ann and s_col in ann:
                ann[t_col] = ann[s_col]
        for key in ("gene_name", "gene_biotype", "strand"):
            if key not in ann:
                ann[key] = pd.NA
        return ann


def _resolve_gene_annotation_for_export(
    prepared, *, genes=None, genome: str = "hg38"
) -> tuple[pd.DataFrame, str]:
    """Resolve gene span annotation from explicit input, provenance GTF, or bundle."""
    eff_genome = prepared.genome if prepared is not None else genome
    if genes is not None:
        return _coerce_export_annotation(genes, eff_genome), "explicit"

    if prepared is not None:
        prov = getattr(prepared, "provenance", None) or {}
        counts = getattr(prepared, "counts", None)
        counts_prov = getattr(counts, "provenance", None) or {}
        candidates = []
        for src in (prov, counts_prov):
            if not isinstance(src, dict):
                continue
            inputs = src.get("inputs")
            if isinstance(inputs, dict):
                g_info = inputs.get("genes")
                if isinstance(g_info, dict) and isinstance(g_info.get("path"), str):
                    candidates.append(g_info["path"])
        for path_str in dict.fromkeys(candidates):
            p = Path(path_str)
            if p.is_file():
                try:
                    return _coerce_export_annotation(p, eff_genome), "provenance"
                except (ValueError, OSError):
                    continue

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
    genome: str = "hg38",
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

    expr_set = set(prepared.bundle.gene_ids) if prepared is not None else set()

    # Pre-index gene arrays by normalized chromosome for fast vectorized overlap
    ann_chrom_norm = annotation["chromosome"].map(
        lambda c: normalize_chromosome(str(c))
    )
    by_chrom: dict[str, tuple] = {}
    for ch_norm, grp in annotation.groupby(ann_chrom_norm, sort=False):
        g_start0 = grp["start"].to_numpy(dtype=np.int64) - 1
        g_end = grp["end"].to_numpy(dtype=np.int64)
        g_len = np.maximum(1, g_end - g_start0).astype(np.float64)
        g_ids = grp["gene"].to_numpy(dtype=object)
        g_names = grp["gene_name"].to_numpy(dtype=object)
        g_biotypes = grp["gene_biotype"].to_numpy(dtype=object)
        g_strands = grp["strand"].to_numpy(dtype=object)
        g_in_expr = np.fromiter(
            (g in expr_set for g in g_ids), dtype=bool, count=len(g_ids)
        )
        by_chrom[str(ch_norm)] = (
            g_start0,
            g_end,
            g_len,
            g_ids,
            g_names,
            g_biotypes,
            g_strands,
            g_in_expr,
        )

    frames: list[pd.DataFrame] = []
    uniq_regions = regions_df.drop_duplicates(
        subset=["region_id", "chromosome", "start", "end"]
    )
    for row in uniq_regions.itertuples(index=False):
        ch_norm = normalize_chromosome(str(row.chromosome))
        bucket = by_chrom.get(ch_norm)
        if bucket is None:
            continue
        r_start = int(row.start)
        r_end = int(row.end)
        if r_end <= r_start:
            continue
        (
            g_start0,
            g_end,
            g_len,
            g_ids,
            g_names,
            g_biotypes,
            g_strands,
            g_in_expr,
        ) = bucket
        idx = np.flatnonzero((g_start0 < r_end) & (g_end > r_start))
        if not len(idx):
            continue
        ov_start = np.maximum(r_start, g_start0[idx])
        ov_end = np.minimum(r_end, g_end[idx])
        ov_bp = ov_end - ov_start
        ov_frac = ov_bp / g_len[idx]
        fully = (r_start <= g_start0[idx]) & (g_end[idx] <= r_end)
        rid = str(row.region_id)
        seg_rid = rid.split(".", 1)[0]
        n_hit = len(idx)
        frames.append(
            pd.DataFrame(
                {
                    "region_id": [rid] * n_hit,
                    "segment_region_id": [seg_rid] * n_hit,
                    "chromosome": [str(row.chromosome)] * n_hit,
                    "region_start": np.full(n_hit, r_start, dtype=np.int64),
                    "region_end": np.full(n_hit, r_end, dtype=np.int64),
                    "gene": g_ids[idx],
                    "gene_name": g_names[idx],
                    "gene_biotype": g_biotypes[idx],
                    "strand": g_strands[idx],
                    "gene_start": g_start0[idx],
                    "gene_end": g_end[idx],
                    "overlap_bp": ov_bp,
                    "gene_overlap_fraction": ov_frac,
                    "fully_contained": fully,
                    "in_expression": g_in_expr[idx],
                }
            )
        )
    if not frames:
        return pd.DataFrame(columns=REGION_GENES_COLUMNS), source
    return pd.concat(frames, ignore_index=True)[REGION_GENES_COLUMNS], source
