"""Pure interval-vs-gene genomic overlap primitives."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .genome import normalize_chromosome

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


def normalize_annotation_columns(annotation: pd.DataFrame) -> pd.DataFrame:
    """Ensure standard optional annotation columns (``gene_name``, ``gene_biotype``, ``strand``)."""
    out = annotation.copy()
    for source, target in [("gene_symbol", "gene_name"), ("gene_type", "gene_biotype")]:
        if target not in out and source in out:
            out[target] = out[source]
    for key in ("gene_name", "gene_biotype", "strand"):
        if key not in out:
            out[key] = pd.NA
    return out


def overlap_intervals_with_genes(
    regions_df: pd.DataFrame,
    annotation: pd.DataFrame,
    *,
    expression_genes=None,
) -> pd.DataFrame:
    """Vectorized overlap between 0-based half-open intervals and 1-based inclusive genes."""
    if regions_df.empty or annotation.empty:
        return pd.DataFrame(columns=REGION_GENES_COLUMNS)

    expr_set: set[str] | None = (
        set(expression_genes) if expression_genes is not None else None
    )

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
        g_in_expr = (
            np.fromiter((g in expr_set for g in g_ids), dtype=bool, count=len(g_ids))
            if expr_set is not None
            else None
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
        in_expr_col = (
            g_in_expr[idx]
            if g_in_expr is not None
            else pd.array([pd.NA] * n_hit, dtype="boolean")
        )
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
                    "in_expression": in_expr_col,
                }
            )
        )
    if not frames:
        return pd.DataFrame(columns=REGION_GENES_COLUMNS)
    return pd.concat(frames, ignore_index=True)[REGION_GENES_COLUMNS]
