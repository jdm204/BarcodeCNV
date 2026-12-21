"""Owned expression inputs shared by Python workflows and file adapters."""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix

from .bundle import sparse_counts
from .data import owned


@dataclass(frozen=True)
class ExpressionInput:
    """Gene-by-cell raw counts, whole-library totals and optional lineage labels.

    Arrays are copied and made read-only. Gene/cell IDs must be unique. Lineage
    labels are optional for reference fitting and cell assignment, and required
    for bundle preparation.
    """

    counts: csc_matrix
    genes: tuple[str, ...]
    cells: tuple[str, ...]
    libraries: np.ndarray
    barcode_labels: tuple[str, ...] | None = None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        from .loading import canonical_genes

        for name in ("genes", "cells"):
            values = tuple(getattr(self, name))
            if (
                not values
                or any(not isinstance(v, str) or not v for v in values)
                or len(set(values)) != len(values)
            ):
                raise ValueError(f"{name} must be unique nonempty string IDs")
            object.__setattr__(self, name, values)
        object.__setattr__(self, "genes", tuple(canonical_genes(self.genes)))
        counts = sparse_counts(self.counts, (len(self.genes), len(self.cells)))
        libraries = owned(self.libraries, float)
        if (
            libraries.shape != (len(self.cells),)
            or not np.isfinite(libraries).all()
            or np.any(libraries <= 0)
            or np.any(libraries != np.floor(libraries))
            or np.any(libraries < np.asarray(counts.sum(axis=0)).ravel())
        ):
            raise ValueError(
                "library sizes must be positive integer whole-assay totals covering retained counts"
            )
        if self.barcode_labels is not None:
            labels = tuple(self.barcode_labels)
            if len(labels) != len(self.cells) or any(
                not isinstance(v, str) or not v for v in labels
            ):
                raise ValueError(
                    "barcode labels must be nonempty and match the cell axis"
                )
            object.__setattr__(self, "barcode_labels", labels)
        object.__setattr__(self, "counts", counts)
        object.__setattr__(self, "libraries", libraries)
        object.__setattr__(self, "metadata", dict(self.metadata))

    def cell_table(self, *, require_barcodes=False):
        if require_barcodes and self.barcode_labels is None:
            raise ValueError(
                "lineage barcode labels are required for preparation/inference"
            )
        result = pd.DataFrame({"cell": self.cells})
        if self.barcode_labels is not None:
            result["barcode"] = self.barcode_labels
        return result

    def provenance(self):
        digest = hashlib.sha256()
        digest.update(
            json.dumps([self.genes, self.cells, self.barcode_labels]).encode()
        )
        for values, dtype in (
            (self.counts.data, "<f8"),
            (self.counts.indices, "<i8"),
            (self.counts.indptr, "<i8"),
            (self.libraries, "<f8"),
        ):
            digest.update(np.asarray(values, dtype=dtype).tobytes())
        return dict(self.metadata, sha256=digest.hexdigest())


def from_10x(
    matrix,
    *,
    lineage_barcodes=None,
    na_barcodes=None,
    min_barcode_cells=1,
):
    """Read counts once; select a cell table strictly, or retain all cells.

    lineage_barcodes accepts a DataFrame or CSV/TSV path. Library totals include all assayed genes.
    Requested cells missing from the matrix raise, matching the CLI contract.
    """
    from .anndata_input import (
        normalize_na_barcodes,
        validate_barcode_sentinels,
        validate_min_barcode_cells,
    )
    from .loading import read_10x, rename_columns_safe, table

    min_barcode_cells = validate_min_barcode_cells(min_barcode_cells)
    na_set, allow_sentinels = normalize_na_barcodes(na_barcodes)
    counts, genes, ids = read_10x(matrix)
    labels = (
        pd.DataFrame({"cell": ids})
        if lineage_barcodes is None
        else rename_columns_safe(
            table(lineage_barcodes),
            {"cell_barcode": "cell", "lineage_barcode": "barcode"},
            context="cell table",
        )
    )
    if (
        "cell" not in labels
        or labels.cell.isna().any()
        or labels.cell.eq("").any()
        or labels.cell.duplicated().any()
    ):
        raise ValueError("expression input requires nonempty unique selected cells")
    skipped_na_cells = 0
    if "barcode" not in labels:
        if na_barcodes is not None:
            raise ValueError("na_barcodes requires lineage_barcodes")
        if min_barcode_cells > 1:
            raise ValueError("min_barcode_cells > 1 requires lineage_barcodes")
    elif na_set:
        skip = labels["barcode"].isin(na_set)
        skipped_na_cells = int(skip.sum())
        if skipped_na_cells:
            labels = labels.loc[~skip].reset_index(drop=True)
    if labels.empty:
        raise ValueError("expression input requires nonempty unique selected cells")
    selected = pd.Index(ids).get_indexer(labels.cell)
    if np.any(selected < 0):
        raise ValueError("annotated cells are missing from expression matrix")
    dropped_small_barcodes = 0
    dropped_small_barcode_cells = 0
    if "barcode" in labels:
        validate_barcode_sentinels(labels["barcode"], allow_sentinels=allow_sentinels)
        if min_barcode_cells > 1:
            counts_by_bc = labels["barcode"].value_counts()
            keep_bc = set(counts_by_bc[counts_by_bc >= min_barcode_cells].index)
            if not keep_bc:
                largest = int(counts_by_bc.max()) if len(counts_by_bc) else 0
                raise ValueError(
                    f"no barcodes have at least min_barcode_cells={min_barcode_cells} "
                    f"cells (largest barcode has {largest})"
                )
            keep_rows = labels["barcode"].isin(keep_bc).to_numpy()
            dropped_small_barcodes = int((counts_by_bc < min_barcode_cells).sum())
            dropped_small_barcode_cells = int((~keep_rows).sum())
            selected = selected[keep_rows]
            labels = labels.loc[keep_rows].reset_index(drop=True)
    counts = counts[:, selected]
    metadata = dict(
        kind="10x",
        path=str(Path(matrix).resolve()),
        selected_cells=len(selected),
    )
    if na_barcodes is not None:
        metadata["na_barcodes"] = sorted(na_set)
        metadata["skipped_na_barcode_cells"] = skipped_na_cells
    if min_barcode_cells > 1:
        metadata["min_barcode_cells"] = min_barcode_cells
        metadata["dropped_small_barcodes"] = dropped_small_barcodes
        metadata["dropped_small_barcode_cells"] = dropped_small_barcode_cells
    return ExpressionInput(
        counts,
        tuple(genes),
        tuple(labels.cell),
        np.asarray(counts.sum(axis=0)).ravel(),
        tuple(labels.barcode) if "barcode" in labels else None,
        metadata,
    )


def from_anndata(
    adata,
    *,
    lineage_barcodes=None,
    layer=None,
    use_raw=False,
    gene_id_key=None,
    library_size_key=None,
    filter_obs=None,
    gene_prefix=None,
    na_barcodes=None,
    min_barcode_cells=1,
):
    """Copy selected AnnData counts without changing the source object.

    ``lineage_barcodes`` may be an ``obs`` column name (``str``), a cell/barcode
    ``DataFrame``, or a table file (``pathlib.Path``). When reading from an
    ``obs`` column, missing values (``NaN``, ``None``, ``pd.NA``), empty strings
    ``""``, and any labels in ``na_barcodes`` are skipped, retaining barcoded
    observations in AnnData order. Literal sentinel strings (``"NA"``, ``"NaN"``,
    ``"None"``, ``"null"``, ``"N/A"``) raise ``ValueError`` unless excluded via
    ``na_barcodes`` or explicitly allowed with ``na_barcodes=()``. Explicit
    table/DataFrame inputs select their intersection with AnnData and reject
    missing or empty labels. With ``lineage_barcodes=None`` all (optionally
    filtered) observations are retained without lineage labels.

    Optional AnnData filters include ``filter_obs`` (column-value mapping or
    boolean observation mask), ``gene_prefix`` (retain genes matching this
    prefix and strip it before canonicalization, recomputing whole-library
    totals unless ``library_size_key`` is supplied), and ``min_barcode_cells``
    (retain barcodes with at least this many selected cells).
    """
    from .anndata_input import from_anndata as adapt

    return adapt(
        adata,
        lineage_barcodes,
        layer=layer,
        use_raw=use_raw,
        gene_id_key=gene_id_key,
        library_size_key=library_size_key,
        filter_obs=filter_obs,
        gene_prefix=gene_prefix,
        na_barcodes=na_barcodes,
        min_barcode_cells=min_barcode_cells,
    )


def resolve_expression(
    input=None,
    *,
    matrix=None,
    lineage_barcodes=None,
    adata=None,
    layer=None,
    use_raw=False,
    gene_id_key=None,
    library_size_key=None,
    filter_obs=None,
    gene_prefix=None,
    na_barcodes=None,
    min_barcode_cells=1,
):
    """One source-selection boundary for all workflows."""
    if sum(v is not None for v in (input, matrix, adata)) != 1:
        raise ValueError("provide exactly one ExpressionInput, matrix or adata")
    options = dict(
        layer=layer,
        use_raw=use_raw,
        gene_id_key=gene_id_key,
        library_size_key=library_size_key,
        filter_obs=filter_obs,
        gene_prefix=gene_prefix,
        na_barcodes=na_barcodes,
        min_barcode_cells=min_barcode_cells,
    )
    if input is not None:
        if not isinstance(input, ExpressionInput):
            raise TypeError(
                "input must be an ExpressionInput; use from_anndata or from_10x"
            )
        if (
            lineage_barcodes is not None
            or layer is not None
            or use_raw
            or gene_id_key is not None
            or library_size_key is not None
            or filter_obs is not None
            or gene_prefix is not None
            or na_barcodes is not None
            or min_barcode_cells != 1
        ):
            raise ValueError(
                "ExpressionInput already defines cell selection and count source"
            )
        return input
    if adata is not None:
        return from_anndata(adata, lineage_barcodes=lineage_barcodes, **options)
    if (
        layer is not None
        or use_raw
        or gene_id_key is not None
        or library_size_key is not None
        or filter_obs is not None
        or gene_prefix is not None
    ):
        raise ValueError("AnnData source options require adata")
    return from_10x(
        matrix,
        lineage_barcodes=lineage_barcodes,
        na_barcodes=na_barcodes,
        min_barcode_cells=min_barcode_cells,
    )
