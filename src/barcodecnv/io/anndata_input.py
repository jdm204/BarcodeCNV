"""Adapt AnnData counts to the shared loaders without importing Scanpy."""

from collections import Counter
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix, issparse

from .expression import ExpressionInput

BARCODE_SENTINELS = frozenset({"na", "nan", "none", "null", "n/a"})


def apply_filter_obs(obs: pd.DataFrame, filter_obs) -> np.ndarray:
    """Evaluate a column-value mapping or boolean mask against AnnData ``obs``."""
    n_obs = len(obs)
    if filter_obs is None:
        return np.ones(n_obs, dtype=bool)
    if isinstance(filter_obs, Mapping):
        mask = np.ones(n_obs, dtype=bool)
        for col, allowed in filter_obs.items():
            if col not in obs.columns:
                raise ValueError(f"AnnData obs has no filter column {col!r}")
            col_s = obs[col]
            if not isinstance(col_s, pd.Series):
                raise ValueError(f"AnnData obs filter column {col!r} is duplicated")
            not_na = (~col_s.isna()).to_numpy()
            if isinstance(allowed, (str, bytes)) or not isinstance(
                allowed, (Sequence, set, frozenset, np.ndarray, pd.Series, pd.Index)
            ):
                mask &= not_na & (col_s.astype(str).to_numpy() == str(allowed))
            else:
                allowed_list = [str(v) for v in allowed]
                mask &= not_na & col_s.astype(str).isin(allowed_list).to_numpy()
        return mask
    if isinstance(filter_obs, pd.Series) and not filter_obs.index.equals(obs.index):
        raise ValueError("filter_obs Series index must match AnnData obs_names")
    raw_mask = np.asarray(filter_obs)
    if not np.issubdtype(raw_mask.dtype, np.bool_):
        raise ValueError(
            f"filter_obs mask must be a boolean array, got dtype {raw_mask.dtype}"
        )
    mask_arr = np.array(raw_mask, dtype=bool, copy=True)
    if mask_arr.shape != (n_obs,):
        raise ValueError(
            f"filter_obs mask must match AnnData observation count ({n_obs})"
        )
    return mask_arr


def serialize_filter_obs(filter_obs):
    """Return a JSON-serializable representation of ``filter_obs`` for metadata."""
    if filter_obs is None:
        return None
    if isinstance(filter_obs, Mapping):
        out = {}
        for col, allowed in filter_obs.items():
            if isinstance(allowed, (str, bytes)) or not isinstance(
                allowed, (Sequence, set, frozenset, np.ndarray, pd.Series, pd.Index)
            ):
                out[str(col)] = str(allowed)
            elif isinstance(allowed, (set, frozenset)):
                out[str(col)] = sorted(str(v) for v in allowed)
            else:
                out[str(col)] = [str(v) for v in allowed]
        return out
    return "<boolean-mask>"


def normalize_na_barcodes(na_barcodes) -> tuple[frozenset[str], bool]:
    """Return ``(skip_set, allow_sentinels)`` for ``na_barcodes``."""
    if na_barcodes is None:
        return frozenset(), False
    if isinstance(na_barcodes, str):
        if not na_barcodes:
            raise ValueError("na_barcodes entries must be nonempty strings")
        return frozenset({na_barcodes}), False
    items: list[str] = []
    for val in na_barcodes:
        if not isinstance(val, str) or not val:
            raise ValueError("na_barcodes entries must be nonempty strings")
        items.append(val)
    if not items:
        return frozenset(), True
    return frozenset(items), False


def validate_barcode_sentinels(barcodes, *, allow_sentinels: bool) -> None:
    """Reject accidental R/Python NA sentinel strings unless explicitly allowed or skipped."""
    if allow_sentinels:
        return
    counts = Counter(
        label
        for label in barcodes
        if isinstance(label, str) and label.strip().lower() in BARCODE_SENTINELS
    )
    if counts:
        bad, n = counts.most_common(1)[0]
        raise ValueError(
            f"barcode label {bad!r} ({n} cells) looks like a missing-value sentinel "
            f"(e.g. from R/Seurat export); pass --na-barcodes {bad} "
            f"(or na_barcodes=[{bad!r}]) to skip those cells, or na_barcodes=() "
            "to keep literal sentinel strings"
        )


def validate_min_barcode_cells(min_barcode_cells: int) -> int:
    """Validate the minimum-cells-per-barcode filter threshold."""
    if (
        isinstance(min_barcode_cells, bool)
        or not isinstance(min_barcode_cells, int)
        or min_barcode_cells < 1
    ):
        raise ValueError("min_barcode_cells must be a positive integer")
    return int(min_barcode_cells)


def _select_anndata_labels(
    adata,
    ids: pd.Index,
    lineage_barcodes,
    obs_mask: np.ndarray,
    na_set: frozenset[str],
    na_barcodes,
    min_barcode_cells: int,
):
    from .loading import rename_columns_safe, table

    skipped_na_cells = 0
    if isinstance(lineage_barcodes, str):
        if lineage_barcodes not in adata.obs:
            raise ValueError(
                f"AnnData obs has no lineage-barcode column {lineage_barcodes!r}; "
                "use a pathlib.Path to read a barcode table file"
            )
        barcodes = adata.obs[lineage_barcodes]
        if not isinstance(barcodes, pd.Series):
            raise ValueError(
                f"AnnData obs lineage-barcode column {lineage_barcodes!r} is duplicated"
            )
        kept_cells: list[str] = []
        kept_barcodes: list[str] = []
        for keep, cell_id, val in zip(obs_mask, ids, barcodes.tolist()):
            if not keep or pd.isna(val) or (isinstance(val, str) and val == ""):
                continue
            if (isinstance(val, (int, np.integer)) and not isinstance(val, bool)) or (
                isinstance(val, (float, np.floating))
                and np.isfinite(val)
                and float(val).is_integer()
            ):
                label = str(int(val))
            elif isinstance(val, str):
                label = val
            else:
                raise ValueError(
                    f"AnnData obs lineage-barcode column {lineage_barcodes!r} must "
                    f"contain string or integer labels, got {type(val).__name__}"
                )
            if label in na_set:
                skipped_na_cells += 1
                continue
            kept_cells.append(cell_id)
            kept_barcodes.append(label)
        if not kept_cells:
            raise ValueError(
                f"no barcoded cells found in AnnData obs column {lineage_barcodes!r}"
            )
        return pd.DataFrame(
            {"cell": kept_cells, "barcode": kept_barcodes}
        ), skipped_na_cells

    if lineage_barcodes is None:
        if na_barcodes is not None:
            raise ValueError("na_barcodes requires lineage_barcodes")
        if min_barcode_cells > 1:
            raise ValueError("min_barcode_cells > 1 requires lineage_barcodes")
        return pd.DataFrame({"cell": ids[obs_mask]}), 0

    labels = rename_columns_safe(
        table(lineage_barcodes),
        {"cell_barcode": "cell", "lineage_barcode": "barcode"},
        context="cell table",
    )
    if "cell" not in labels:
        raise ValueError("cell table needs a cell column")
    labels = labels[["cell", "barcode"] if "barcode" in labels else ["cell"]]
    if labels.cell.duplicated().any():
        raise ValueError(
            "cell table must have unique cells and nonempty cell/barcode labels"
        )
    if "barcode" not in labels:
        if na_barcodes is not None:
            raise ValueError("na_barcodes requires barcode labels")
        if min_barcode_cells > 1:
            raise ValueError("min_barcode_cells > 1 requires barcode labels")
    elif na_set:
        skip = labels["barcode"].isin(na_set)
        skipped_na_cells = int(skip.sum())
        if skipped_na_cells:
            labels = labels.loc[~skip].reset_index(drop=True)
    if labels.isna().any().any() or labels.eq("").any().any():
        raise ValueError(
            "cell table must have unique cells and nonempty cell/barcode labels"
        )
    return labels, skipped_na_cells


def from_anndata(
    adata,
    lineage_barcodes,
    *,
    layer=None,
    use_raw=False,
    gene_id_key=None,
    library_size_key=None,
    filter_obs=None,
    gene_prefix=None,
    na_barcodes=None,
    min_barcode_cells=1,
):
    """Select mapped observations and copy integer counts, retaining full exposures."""
    from .loading import canonical_genes

    if layer is not None and use_raw:
        raise ValueError("choose either layer or use_raw, not both")
    if gene_prefix is not None and (
        not isinstance(gene_prefix, str) or not gene_prefix
    ):
        raise ValueError("gene_prefix must be a nonempty string")
    min_barcode_cells = validate_min_barcode_cells(min_barcode_cells)
    na_set, allow_sentinels = normalize_na_barcodes(na_barcodes)
    if getattr(adata, "obs_names", None) is None:
        raise TypeError("adata must be an AnnData object")
    ids = pd.Index(adata.obs_names)
    if (
        ids.has_duplicates
        or ids.hasnans
        or any(not isinstance(x, str) or not x for x in ids)
    ):
        raise ValueError(
            "AnnData cell IDs must be unique, nonempty strings matching BAM CB tags"
        )
    obs_mask = apply_filter_obs(adata.obs, filter_obs)
    if filter_obs is not None and not obs_mask.any():
        raise ValueError("no observations in AnnData matched filter_obs")
    labels, skipped_na_cells = _select_anndata_labels(
        adata, ids, lineage_barcodes, obs_mask, na_set, na_barcodes, min_barcode_cells
    )
    table_cells = len(labels)
    selected = np.flatnonzero(obs_mask & ids.isin(labels.cell))
    if not len(selected):
        raise ValueError("no shared cells between AnnData and barcode table")
    selected_ids = ids[selected]
    labels = (
        labels.set_index("cell").loc[selected_ids].rename_axis("cell").reset_index()
    )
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
            selected_ids = ids[selected]
            labels = labels.loc[keep_rows].reset_index(drop=True)
    source = adata.raw if use_raw else adata
    if source is None:
        raise ValueError("use_raw requires adata.raw containing unnormalized counts")
    if layer is not None and layer not in adata.layers:
        raise ValueError(f"AnnData has no layer {layer!r}")
    values = source.X if layer is None else adata.layers[layer]
    if values is None:
        raise ValueError("the selected AnnData count matrix is empty")
    values = values[selected, :]
    if not isinstance(values, np.ndarray) and not issparse(values):
        raise TypeError(
            "AnnData counts must be NumPy or SciPy sparse arrays; load lazy data into memory first"
        )
    if gene_id_key is not None:
        if gene_id_key not in source.var:
            raise ValueError(
                f"selected AnnData var has no gene ID column {gene_id_key!r}"
            )
        gene_ids = source.var[gene_id_key]
        if not isinstance(gene_ids, pd.Series):
            raise ValueError(
                f"selected AnnData var gene ID column {gene_id_key!r} is duplicated"
            )
    else:
        gene_ids = source.var_names
    if pd.isna(gene_ids).any() or any(
        not isinstance(x, str) or not x for x in gene_ids
    ):
        raise ValueError("AnnData gene IDs must be nonempty strings")
    unfiltered_genes = len(gene_ids)
    if gene_prefix is not None:
        gene_list = list(gene_ids)
        keep_genes = np.fromiter(
            (g.startswith(gene_prefix) for g in gene_list),
            dtype=bool,
            count=len(gene_list),
        )
        if not keep_genes.any():
            raise ValueError(f"no genes in AnnData match gene_prefix {gene_prefix!r}")
        values = values[:, keep_genes]
        stripped_genes = [
            g.removeprefix(gene_prefix) for g, k in zip(gene_list, keep_genes) if k
        ]
        if any(not g for g in stripped_genes):
            raise ValueError(
                f"stripping gene_prefix {gene_prefix!r} produced an empty gene ID"
            )
        gene_ids = stripped_genes
    counts = csc_matrix(values.T, dtype=np.float64, copy=True)
    if (
        np.any(~np.isfinite(counts.data))
        or np.any(counts.data < 0)
        or np.any(counts.data != np.floor(counts.data))
    ):
        raise ValueError(
            "AnnData expression must contain raw nonnegative integer counts, not normalized/log counts"
        )
    counts.sum_duplicates()
    counts.sort_indices()
    genes = tuple(canonical_genes(gene_ids))
    if counts.shape != (len(genes), len(selected)) or not len(genes):
        raise ValueError("AnnData count axes disagree or contain no genes")
    totals = np.asarray(counts.sum(axis=0)).ravel()
    if library_size_key is None:
        libraries = totals.copy()
    else:
        if library_size_key not in adata.obs:
            raise ValueError(
                f"AnnData obs has no library-size column {library_size_key!r}"
            )
        lib_col = adata.obs[library_size_key]
        if not isinstance(lib_col, pd.Series):
            raise ValueError(
                f"AnnData obs library-size column {library_size_key!r} is duplicated"
            )
        libraries = np.asarray(lib_col.iloc[selected], dtype=float).copy()
    if (
        not np.isfinite(libraries).all()
        or np.any(libraries <= 0)
        or np.any(libraries != np.floor(libraries))
        or np.any(libraries < totals)
    ):
        raise ValueError(
            "library sizes must be positive integer whole-assay totals, at least the sum of retained counts"
        )
    metadata = dict(
        kind="anndata",
        source="raw.X"
        if use_raw
        else f"layers[{layer!r}]"
        if layer is not None
        else "X",
        gene_id_key=gene_id_key,
        barcode_key=lineage_barcodes if isinstance(lineage_barcodes, str) else None,
        library_size_key=library_size_key,
        observations=len(ids),
        filtered_observations=int(obs_mask.sum()),
        selected_cells=len(selected),
        unmapped_observations=int(obs_mask.sum()) - len(selected),
        excluded_table_cells=table_cells - len(selected),
        genes=len(genes),
    )
    if filter_obs is not None:
        metadata["filter_obs"] = serialize_filter_obs(filter_obs)
    if gene_prefix is not None:
        metadata["gene_prefix"] = gene_prefix
        metadata["unfiltered_genes"] = unfiltered_genes
    if na_barcodes is not None:
        metadata["na_barcodes"] = sorted(na_set)
        metadata["skipped_na_barcode_cells"] = skipped_na_cells
    if min_barcode_cells > 1:
        metadata["min_barcode_cells"] = min_barcode_cells
        metadata["dropped_small_barcodes"] = dropped_small_barcodes
        metadata["dropped_small_barcode_cells"] = dropped_small_barcode_cells
    return ExpressionInput(
        counts,
        genes,
        tuple(selected_ids),
        libraries,
        tuple(labels.barcode) if "barcode" in labels else None,
        metadata,
    )
