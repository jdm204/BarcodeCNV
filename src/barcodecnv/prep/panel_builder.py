"""Build ReferencePanel and single-profile expression references from AnnData or tables."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, issparse

from ..core.genome import canonical_gene, canonical_genes
from ..io.loading import read_gene_coordinates, unwrap_gene_annotation
from .reference import (
    PANEL_METADATA_COLUMNS,
    ReferencePanel,
    _normalize_panel_metadata,
    read_panel,
    write_panel,
)

LOG = logging.getLogger(__name__)

_OBS_METADATA_ALIASES: dict[str, tuple[str, ...]] = {
    "study": ("study", "dataset"),
    "donor": ("donor", "donor_id", "subject_id", "subject"),
    "tissue": ("tissue",),
    "cell_type": ("cell_type",),
    "cell_state": ("cell_state",),
    "capture": ("capture", "assay"),
    "platform": ("platform", "sequencing_platform"),
}


def _sanitize_token(value: str) -> str:
    cleaned = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(value))
    return cleaned.strip("_") or "group"


def _open_anndata_selection(
    adata_or_path, *, layer: str | None = None, use_raw: bool = False
):
    """Read obs/var and select the count matrix without eager H5AD layer loading.

    For ``.h5ad`` paths, opens the HDF5 file directly and reads only ``obs``,
    the requested ``var``, and the single selected matrix node (keeping sparse
    and dense matrices disk-backed) without touching ``X`` or unused layers.
    """
    if isinstance(adata_or_path, (str, Path)):
        try:
            from anndata.io import read_elem, sparse_dataset
        except ImportError:  # pragma: no cover - older anndata fallback
            from anndata.experimental import read_elem, sparse_dataset

        h5f = h5py.File(adata_or_path, "r")
        try:
            if "obs" not in h5f:
                raise ValueError("H5AD file is missing 'obs' metadata")
            obs = read_elem(h5f["obs"])
            if use_raw:
                if (
                    "raw" not in h5f
                    or not isinstance(h5f["raw"], h5py.Group)
                    or "X" not in h5f["raw"]
                    or "var" not in h5f["raw"]
                ):
                    raise ValueError(
                        "use_raw requires adata.raw containing unnormalized counts"
                    )
                var = read_elem(h5f["raw"]["var"])
                node = h5f["raw"]["X"]
            else:
                if "var" not in h5f:
                    raise ValueError("H5AD file is missing 'var' metadata")
                var = read_elem(h5f["var"])
                if layer is not None:
                    if "layers" not in h5f or layer not in h5f["layers"]:
                        raise ValueError(f"AnnData has no layer {layer!r}")
                    node = h5f["layers"][layer]
                else:
                    if "X" not in h5f:
                        raise ValueError("the selected AnnData count matrix is empty")
                    node = h5f["X"]

            if node.attrs.get("encoding-type") == "null":
                raise ValueError("the selected AnnData count matrix is empty")
            if isinstance(node, h5py.Group):
                X = sparse_dataset(node)
            else:
                if node.shape is None:
                    raise ValueError("the selected AnnData count matrix is empty")
                X = node
            return obs, var, X, h5f
        except Exception:
            h5f.close()
            raise

    if getattr(adata_or_path, "obs", None) is None:
        raise TypeError("adata must be an AnnData object or a path to a .h5ad file")
    obs = adata_or_path.obs
    if use_raw:
        source = adata_or_path.raw
        if source is None:
            raise ValueError(
                "use_raw requires adata.raw containing unnormalized counts"
            )
        var = source.var
        X = source.X
    else:
        var = adata_or_path.var
        if layer is not None:
            if layer not in adata_or_path.layers:
                raise ValueError(f"AnnData has no layer {layer!r}")
            X = adata_or_path.layers[layer]
        else:
            X = adata_or_path.X
    if X is None:
        raise ValueError("the selected AnnData count matrix is empty")
    return obs, var, X, None


def _resolve_gene_mapping(
    raw_gene_ids, genes=None, *, genome: str | None = None
) -> tuple[np.ndarray, tuple[str, ...], tuple[str, ...]]:
    """Resolve gene IDs per row to canonical Ensembl IDs, optionally mapping via GTF/table."""
    raw_seq = list(raw_gene_ids)
    if not raw_seq:
        raise ValueError("gene ID list is empty")
    if pd.isna(raw_seq).any() or any(
        not isinstance(g, str) or not g.strip() for g in raw_seq
    ):
        raise ValueError("gene IDs must be nonempty strings")

    if genes is None:
        canon = tuple(canonical_genes(raw_seq))
        seen_raw: dict[str, str] = {}
        collisions: list[str] = []
        for raw_g, ens_g in zip(raw_seq, canon):
            if ens_g in seen_raw:
                collisions.append(f"{ens_g} ({seen_raw[ens_g]!r}, {raw_g!r})")
            else:
                seen_raw[ens_g] = raw_g
        if collisions:
            preview = ", ".join(collisions[:5])
            raise ValueError(
                f"duplicate canonical gene IDs in input ({len(collisions)} collision(s): {preview})"
            )
        idx = np.arange(len(canon), dtype=int)
        return idx, canon, tuple(raw_seq)

    genes = unwrap_gene_annotation(genes, genome=genome)
    coords = (
        genes.copy()
        if isinstance(genes, pd.DataFrame)
        else read_gene_coordinates(genes, genome=genome)
    )
    if "gene" not in coords.columns:
        raise ValueError("gene annotation must contain a 'gene' column")
    coords_genes = [canonical_gene(str(g)) for g in coords["gene"]]
    valid_genes = set(coords_genes)

    sym_to_ens: dict[str, str] = {}
    ambiguous_syms: set[str] = set()
    ens_to_sym: dict[str, str] = {}
    if "gene_name" in coords.columns:
        raw_names = coords["gene_name"]
        valid_mask = raw_names.notna() & raw_names.astype(str).str.strip().ne("")
        sym_df = pd.DataFrame(
            {
                "gene": [g for g, ok in zip(coords_genes, valid_mask) if ok],
                "gene_name": raw_names[valid_mask].astype(str).str.strip().to_numpy(),
            }
        )
        if not sym_df.empty:
            sym_counts = sym_df.groupby("gene_name")["gene"].nunique()
            unique_syms = set(sym_counts[sym_counts == 1].index)
            ambiguous_syms = set(sym_counts[sym_counts > 1].index)
            sym_to_ens = (
                sym_df[sym_df["gene_name"].isin(unique_syms)]
                .drop_duplicates("gene_name")
                .set_index("gene_name")["gene"]
                .to_dict()
            )
            ens_to_sym = (
                sym_df.drop_duplicates("gene").set_index("gene")["gene_name"].to_dict()
            )

    keep_cols: list[int] = []
    mapped_genes: list[str] = []
    mapped_syms: list[str] = []
    seen_map: dict[str, str] = {}
    collisions: list[str] = []
    unmatched: list[str] = []
    ambiguous_hits: list[str] = []

    for i, raw_g in enumerate(raw_seq):
        ens_cand = canonical_gene(raw_g)
        if ens_cand in valid_genes:
            ens_g = ens_cand
            sym_g = ens_to_sym.get(ens_g, raw_g)
        elif raw_g in sym_to_ens:
            ens_g = sym_to_ens[raw_g]
            sym_g = raw_g
        elif raw_g in ambiguous_syms:
            ambiguous_hits.append(raw_g)
            continue
        else:
            unmatched.append(raw_g)
            continue

        if ens_g in seen_map:
            collisions.append(f"{ens_g} ({seen_map[ens_g]!r}, {raw_g!r})")
            continue
        seen_map[ens_g] = raw_g
        keep_cols.append(i)
        mapped_genes.append(ens_g)
        mapped_syms.append(sym_g)

    if collisions:
        preview = ", ".join(collisions[:5])
        raise ValueError(
            f"multiple input rows mapped to the same canonical gene ID "
            f"({len(collisions)} collision(s): {preview}); deduplicate or aggregate before building panel"
        )
    if ambiguous_hits or unmatched:
        LOG.warning(
            "Gene mapping retained %d/%d input genes (%d unmatched, %d ambiguous symbol(s) skipped)",
            len(keep_cols),
            len(raw_seq),
            len(unmatched),
            len(ambiguous_hits),
        )

    if len(keep_cols) < 2:
        raise ValueError("fewer than two genes matched the gene annotation")

    return np.asarray(keep_cols, dtype=int), tuple(mapped_genes), tuple(mapped_syms)


def _apply_filter_obs(obs: pd.DataFrame, filter_obs) -> np.ndarray:
    n_obs = len(obs)
    if filter_obs is None:
        return np.ones(n_obs, dtype=bool)
    if isinstance(filter_obs, Mapping):
        mask = np.ones(n_obs, dtype=bool)
        for col, allowed in filter_obs.items():
            if col not in obs.columns:
                raise ValueError(f"AnnData obs has no filter column {col!r}")
            col_s = obs[col]
            if isinstance(allowed, (str, bytes)) or not isinstance(
                allowed, (Sequence, set, frozenset, np.ndarray, pd.Series, pd.Index)
            ):
                mask &= col_s.astype(str).to_numpy() == str(allowed)
            else:
                allowed_list = [str(v) for v in allowed]
                mask &= col_s.astype(str).isin(allowed_list).to_numpy()
        return mask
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


def _validate_nonneg_int(sub_X) -> None:
    data = sub_X.data if issparse(sub_X) else np.asarray(sub_X)
    if data.size == 0:
        return
    if (
        np.any(~np.isfinite(data))
        or np.any(data < 0)
        or np.any(np.abs(data - np.rint(data)) > 1e-6)
    ):
        raise ValueError(
            "AnnData expression must contain raw nonnegative integer counts "
            "(not log-normalized); pass use_raw=True or layer='counts'"
        )


def _chunked_group_sum(
    X,
    group_assignments: list[np.ndarray],
    n_groups: int,
    keep_cols: np.ndarray,
    *,
    chunk_size: int = 20_000,
) -> np.ndarray:
    """Aggregate raw integer counts into (n_groups, n_kept_genes) in memory-bounded chunks.

    Uses contiguous column blocks for CSC matrices (avoiding repeated full-matrix
    HDF5 scans on disk-backed CSC layers) and contiguous row blocks for CSR and
    dense matrices.
    """
    n_obs, n_var = X.shape
    keep_cols = np.asarray(keep_cols, dtype=int)
    n_kept = len(keep_cols)
    all_cols = n_kept == n_var and np.array_equal(keep_cols, np.arange(n_var))
    accum = np.zeros((n_groups, n_kept), dtype=np.float64)
    any_assigned = np.zeros(n_obs, dtype=bool)
    for arr in group_assignments:
        any_assigned |= arr >= 0
    if not np.any(any_assigned) or n_kept == 0:
        return accum

    is_csc = getattr(X, "format", None) == "csc"
    if is_csc:
        assigned_rows = np.flatnonzero(any_assigned)
        rows_ind: list[np.ndarray] = []
        cols_ind: list[np.ndarray] = []
        for arr in group_assignments:
            loc_g = arr[assigned_rows]
            hit = np.flatnonzero(loc_g >= 0)
            if len(hit):
                rows_ind.append(hit.astype(np.int32, copy=False))
                cols_ind.append(loc_g[hit].astype(np.int32, copy=False))
        if not rows_ind:
            return accum
        r_idx = np.concatenate(rows_ind)
        c_idx = np.concatenate(cols_ind)
        ind_sel = csr_matrix(
            (np.ones(len(r_idx), dtype=np.float64), (r_idx, c_idx)),
            shape=(len(assigned_rows), n_groups),
        )

        # Ensure strictly ascending keep_cols for O(1) contiguous block lookup
        if n_kept > 1 and np.any(np.diff(keep_cols) < 0):
            col_order = np.argsort(keep_cols, kind="mergesort")
            sorted_keep = keep_cols[col_order]
        else:
            col_order = None
            sorted_keep = keep_cols

        col_chunk = max(
            1, min(n_var, int(np.ceil(n_var * (int(chunk_size) / max(1, n_obs)))))
        )
        for c_start in range(0, n_var, col_chunk):
            c_end = min(c_start + col_chunk, n_var)
            lo = int(np.searchsorted(sorted_keep, c_start, side="left"))
            hi = int(np.searchsorted(sorted_keep, c_end, side="left"))
            if lo == hi:
                continue
            chunk_X = X[:, c_start:c_end]
            local_cols = sorted_keep[lo:hi] - c_start
            if len(local_cols) < (c_end - c_start):
                chunk_X = chunk_X[:, local_cols]
            sub_X = (
                chunk_X.tocsr()[assigned_rows, :]
                if issparse(chunk_X)
                else np.asarray(chunk_X)[assigned_rows, :]
            )
            _validate_nonneg_int(sub_X)
            if issparse(sub_X):
                chunk_sums = ind_sel.T @ sub_X.astype(np.float64)
                if issparse(chunk_sums):
                    chunk_sums = chunk_sums.toarray()
            else:
                chunk_sums = ind_sel.T @ np.asarray(sub_X, dtype=np.float64)
            target_idx = col_order[lo:hi] if col_order is not None else slice(lo, hi)
            accum[:, target_idx] += np.asarray(chunk_sums, dtype=np.float64)
        return accum

    for start in range(0, n_obs, int(chunk_size)):
        end = min(start + int(chunk_size), n_obs)
        keep_local = np.flatnonzero(any_assigned[start:end])
        if len(keep_local) == 0:
            continue

        chunk_X = X[start:end, :]
        sub_X = chunk_X[keep_local, :]
        if not all_cols:
            sub_X = sub_X[:, keep_cols]
        _validate_nonneg_int(sub_X)

        rows_ind = []
        cols_ind = []
        for arr in group_assignments:
            loc_g = arr[start:end][keep_local]
            hit = np.flatnonzero(loc_g >= 0)
            if len(hit):
                rows_ind.append(hit.astype(np.int32, copy=False))
                cols_ind.append(loc_g[hit].astype(np.int32, copy=False))

        if not rows_ind:
            continue
        r_idx = np.concatenate(rows_ind)
        c_idx = np.concatenate(cols_ind)
        ind = csr_matrix(
            (np.ones(len(r_idx), dtype=np.float64), (r_idx, c_idx)),
            shape=(len(keep_local), n_groups),
        )
        if issparse(sub_X):
            chunk_sums = ind.T @ sub_X.astype(np.float64)
            if issparse(chunk_sums):
                chunk_sums = chunk_sums.toarray()
        else:
            chunk_sums = ind.T @ np.asarray(sub_X, dtype=np.float64)
        accum += np.asarray(chunk_sums, dtype=np.float64)
    return accum


def _infer_group_metadata(
    obs: pd.DataFrame,
    row_positions: np.ndarray,
    *,
    profile_id: str,
    n_cells: int,
    processing: str,
    group_overrides: Mapping[str, str],
    metadata_map: Mapping[str, str] | None = None,
) -> dict[str, str]:
    sub = obs.iloc[row_positions]
    row: dict[str, str] = {"id": profile_id}

    def _single_or_empty(col_name: str) -> str:
        vals = sub[col_name].dropna().astype(str).str.strip()
        vals = vals[vals != ""]
        uniq = vals.unique()
        return str(uniq[0]) if len(uniq) == 1 else ""

    for field in (
        "study",
        "donor",
        "tissue",
        "cell_type",
        "cell_state",
        "capture",
        "platform",
    ):
        if metadata_map and field in metadata_map:
            spec = metadata_map[field]
            row[field] = _single_or_empty(spec) if spec in obs.columns else str(spec)
            continue
        if field in group_overrides:
            row[field] = group_overrides[field]
            continue
        val = ""
        for alias in _OBS_METADATA_ALIASES.get(field, (field,)):
            if alias in obs.columns:
                val = _single_or_empty(alias)
                if val:
                    break
        row[field] = val

    row["processing"] = processing
    row["n_cells"] = str(int(n_cells))
    return row


def _deduplicate_ids(ids: list[str]) -> list[str]:
    """Disambiguate duplicate profile IDs without colliding with existing IDs."""
    reserved: set[str] = set(ids)
    seen: set[str] = set()
    out: list[str] = []
    for pid in ids:
        if pid not in seen:
            seen.add(pid)
            out.append(pid)
        else:
            n = 2
            while f"{pid}_{n}" in reserved or f"{pid}_{n}" in seen:
                n += 1
            cand = f"{pid}_{n}"
            seen.add(cand)
            reserved.add(cand)
            out.append(cand)
    return out


def _serialize_filter_obs(filter_obs):
    if filter_obs is None:
        return "none"
    if isinstance(filter_obs, Mapping):
        out = {}
        for k, val in filter_obs.items():
            if isinstance(val, (str, bytes)) or not isinstance(
                val, (Sequence, set, frozenset, np.ndarray, pd.Series, pd.Index)
            ):
                out[str(k)] = str(val)
            else:
                out[str(k)] = [str(v) for v in val]
        return out
    return "boolean_mask"


def _selected_cells_sha256(obs_index: pd.Index, sel_pos: np.ndarray) -> str:
    payload = "\n".join(str(x) for x in obs_index[sel_pos]).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def panel_from_anndata(
    adata,
    *,
    groupby: str | Sequence[str],
    min_cells: int = 30,
    layer: str | None = None,
    use_raw: bool = False,
    gene_id_key: str | None = None,
    genes=None,
    filter_obs=None,
    include_pooled: bool = False,
    id: str = "custom",
    genome: str = "hg38",
    annotation: str = "GENCODE v44",
    metadata_map: Mapping[str, str] | None = None,
    chunk_size: int = 20_000,
    out=None,
) -> ReferencePanel:
    """Aggregate raw integer AnnData counts into normalized pseudobulk ReferencePanel columns."""
    if layer is not None and use_raw:
        raise ValueError("choose either layer or use_raw, not both")
    if isinstance(min_cells, bool) or not isinstance(min_cells, int) or min_cells < 1:
        raise ValueError("min_cells must be a positive integer")
    if (
        isinstance(chunk_size, bool)
        or not isinstance(chunk_size, int)
        or chunk_size < 1
    ):
        raise ValueError("chunk_size must be a positive integer")

    groupby_cols = (
        (groupby,) if isinstance(groupby, str) else tuple(str(c) for c in groupby)
    )
    if not groupby_cols or any(not c.strip() for c in groupby_cols):
        raise ValueError("groupby must contain at least one obs column name")

    genes = unwrap_gene_annotation(genes, genome=genome)
    obs, var, X, h5_handle = _open_anndata_selection(
        adata, layer=layer, use_raw=use_raw
    )
    try:
        missing_cols = [c for c in groupby_cols if c not in obs.columns]
        if missing_cols:
            raise ValueError(
                f"AnnData obs is missing groupby column(s): {missing_cols}"
            )

        if gene_id_key is not None and gene_id_key not in var.columns:
            raise ValueError(f"AnnData var has no gene ID column {gene_id_key!r}")
        raw_gene_ids = var.index if gene_id_key is None else var[gene_id_key]
        keep_cols, canon_genes, sym_genes = _resolve_gene_mapping(
            raw_gene_ids, genes=genes
        )

        mask = _apply_filter_obs(obs, filter_obs)
        gb_frame = obs[list(groupby_cols)].copy()
        for c in groupby_cols:
            na = gb_frame[c].isna()
            s = gb_frame[c].astype(str).str.strip()
            mask &= (
                (~na.to_numpy())
                & (s.to_numpy() != "")
                & (s.str.lower().to_numpy() != "nan")
            )

        sel_pos = np.flatnonzero(mask)
        if not len(sel_pos):
            raise ValueError("no cells matched filter_obs with nonempty groupby labels")

        sel_gb = gb_frame.iloc[sel_pos].astype(str)
        fine_keys_series = list(zip(*(sel_gb[c].tolist() for c in groupby_cols)))

        # Deterministic ordering of groups meeting min_cells
        fine_positions: dict[tuple[str, ...], list[int]] = {}
        for pos, key in zip(sel_pos.tolist(), fine_keys_series):
            fine_positions.setdefault(key, []).append(pos)
        valid_fine = sorted(
            k for k, lst in fine_positions.items() if len(lst) >= min_cells
        )
        fine_cell_sets = {tuple(fine_positions[k]) for k in valid_fine}

        pooled_col = groupby_cols[-1]
        valid_pooled: list[str] = []
        pooled_positions: dict[str, list[int]] = {}
        if include_pooled and len(groupby_cols) > 1:
            for pos, pval in zip(sel_pos.tolist(), sel_gb[pooled_col].tolist()):
                pooled_positions.setdefault(pval, []).append(pos)
            valid_pooled = sorted(
                k
                for k, lst in pooled_positions.items()
                if len(lst) >= min_cells and tuple(lst) not in fine_cell_sets
            )

        if not valid_fine and not valid_pooled:
            raise ValueError(f"no groups had at least min_cells={min_cells} cells")

        n_obs = len(obs)
        fine_idx_arr = np.full(n_obs, -1, dtype=np.int32)
        for gi, key in enumerate(valid_fine):
            fine_idx_arr[np.asarray(fine_positions[key], dtype=int)] = gi

        assignments = [fine_idx_arr]
        offset_pooled = len(valid_fine)
        if valid_pooled:
            pooled_idx_arr = np.full(n_obs, -1, dtype=np.int32)
            for pi, pkey in enumerate(valid_pooled):
                pooled_idx_arr[np.asarray(pooled_positions[pkey], dtype=int)] = (
                    offset_pooled + pi
                )
            assignments.append(pooled_idx_arr)

        n_groups = len(valid_fine) + len(valid_pooled)
        sums = _chunked_group_sum(
            X, assignments, n_groups, keep_cols, chunk_size=chunk_size
        )

        # Build profile IDs & metadata, skipping zero-sum columns
        processing = (
            "raw.X" if use_raw else (f"layers[{layer!r}]" if layer is not None else "X")
        )

        raw_pids: list[str] = []
        group_rows: list[tuple[int, np.ndarray, dict[str, str]]] = []
        col_totals = sums.sum(axis=1)

        alias_reverse = {
            alias: field
            for field, aliases in _OBS_METADATA_ALIASES.items()
            for alias in aliases
        }

        for gi, key in enumerate(valid_fine):
            if col_totals[gi] <= 0:
                continue
            pid = "_".join(_sanitize_token(v) for v in key)
            raw_pids.append(pid)
            overrides = {
                alias_reverse[col]: str(val)
                for col, val in zip(groupby_cols, key)
                if col in alias_reverse
            }
            group_rows.append(
                (gi, np.asarray(fine_positions[key], dtype=int), overrides)
            )

        for pi, pkey in enumerate(valid_pooled):
            gi = offset_pooled + pi
            if col_totals[gi] <= 0:
                continue
            pid = f"pooled_{_sanitize_token(pkey)}"
            raw_pids.append(pid)
            overrides = {"donor": "pooled", "study": "pooled"}
            if pooled_col in alias_reverse:
                overrides[alias_reverse[pooled_col]] = str(pkey)
            group_rows.append(
                (gi, np.asarray(pooled_positions[pkey], dtype=int), overrides)
            )

        if not group_rows:
            raise ValueError("all aggregated reference profiles had zero total counts")

        pids = _deduplicate_ids(raw_pids)
        keep_gi = np.asarray([r[0] for r in group_rows], dtype=int)
        counts_kept = sums[keep_gi, :].T  # (n_genes, n_profiles)
        fracs = counts_kept / counts_kept.sum(axis=0, keepdims=True)

        meta_rows = [
            _infer_group_metadata(
                obs,
                pos_arr,
                profile_id=pid,
                n_cells=len(pos_arr),
                processing=processing,
                group_overrides=overrides,
                metadata_map=metadata_map,
            )
            for pid, (_, pos_arr, overrides) in zip(pids, group_rows)
        ]
        meta_df = pd.DataFrame(meta_rows)[list(PANEL_METADATA_COLUMNS)]

        input_source = str(adata) if isinstance(adata, (str, Path)) else "anndata"
        prov = {
            "source": input_source,
            "input_source": input_source,
            "groupby": list(groupby_cols),
            "min_cells": int(min_cells),
            "include_pooled": bool(include_pooled),
            "processing": processing,
            "gene_id_key": str(gene_id_key) if gene_id_key is not None else "var_names",
            "gene_mapping": (
                str(genes)
                if isinstance(genes, (str, Path))
                else ("dataframe" if genes is not None else "direct")
            ),
            "filter_obs": _serialize_filter_obs(filter_obs),
            "selected_cells_count": int(len(sel_pos)),
            "selected_cells_sha256": _selected_cells_sha256(obs.index, sel_pos),
            "gene_symbols": list(sym_genes),
        }
        panel = ReferencePanel(
            id=id,
            genome=genome,
            annotation=annotation,
            genes=canon_genes,
            profiles=tuple(pids),
            expression=fracs,
            metadata=meta_df,
            provenance=prov,
        )
        if out is not None:
            write_panel(out, panel)
        return panel
    finally:
        if h5_handle is not None:
            h5_handle.close()


def reference_from_anndata(
    adata,
    *,
    layer: str | None = None,
    use_raw: bool = False,
    gene_id_key: str | None = None,
    genes=None,
    filter_obs=None,
    chunk_size: int = 20_000,
    out=None,
) -> dict[str, float]:
    """Pool selected raw-count AnnData cells into a single normalized gene-fraction reference."""
    if layer is not None and use_raw:
        raise ValueError("choose either layer or use_raw, not both")
    if (
        isinstance(chunk_size, bool)
        or not isinstance(chunk_size, int)
        or chunk_size < 1
    ):
        raise ValueError("chunk_size must be a positive integer")
    if out is not None and Path(out).exists():
        raise FileExistsError(f"output file already exists: {out}")

    genes = unwrap_gene_annotation(genes)
    obs, var, X, h5_handle = _open_anndata_selection(
        adata, layer=layer, use_raw=use_raw
    )
    try:
        mask = _apply_filter_obs(obs, filter_obs)
        if not np.any(mask):
            raise ValueError("no cells matched filter_obs")

        if gene_id_key is not None and gene_id_key not in var.columns:
            raise ValueError(f"AnnData var has no gene ID column {gene_id_key!r}")
        raw_gene_ids = var.index if gene_id_key is None else var[gene_id_key]
        keep_cols, canon_genes, _ = _resolve_gene_mapping(raw_gene_ids, genes=genes)

        group_idx = np.where(mask, 0, -1).astype(np.int32)
        pooled = _chunked_group_sum(
            X, [group_idx], 1, keep_cols, chunk_size=chunk_size
        )[0]
        total = float(pooled.sum())
        if total <= 0:
            raise ValueError("pooled reference expression must sum to a positive total")
        fractions = pooled / total
        profile = dict(zip(canon_genes, fractions.tolist()))
        if out is not None:
            out_path = Path(out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(
                {"gene": list(profile.keys()), "fraction": list(profile.values())}
            ).to_csv(out_path, sep="\t", index=False)
        return profile
    finally:
        if h5_handle is not None:
            h5_handle.close()


def panel_from_table(
    table,
    *,
    id: str = "custom",
    genome: str = "hg38",
    annotation: str = "GENCODE v44",
    gene_column: str | None = None,
    genes=None,
    metadata: pd.DataFrame | None = None,
    provenance: dict | None = None,
    out=None,
) -> ReferencePanel:
    """Construct a ReferencePanel from a gene x profile counts/fractions table or file."""
    if isinstance(table, (str, Path)):
        path = Path(table)
        name = str(path).lower()
        sep = (
            "\t"
            if name.endswith((".tsv", ".tsv.gz"))
            else ","
            if name.endswith((".csv", ".csv.gz"))
            else None
        )
        # Validate original header as literal strings before pandas renames duplicates
        # (e.g. B, B -> B, B.1) or coerces numeric/NA-like tokens (e.g. 001 vs 1, NA).
        hdr_df = pd.read_csv(
            path,
            sep=sep,
            engine="python",
            nrows=1,
            header=None,
            dtype=str,
            keep_default_na=False,
        )
        if not hdr_df.empty:
            raw_hdr = hdr_df.iloc[0].tolist()
            seen_hdr: set[str] = set()
            dup_hdr: list[str] = []
            for idx_h, val_h in enumerate(raw_hdr):
                col_s = str(val_h)
                if idx_h == 0 and not col_s.strip():
                    continue  # leading unnamed gene index column
                if not col_s.strip():
                    raise ValueError(
                        "profile column names must be unique nonempty strings"
                    )
                if col_s in seen_hdr:
                    dup_hdr.append(col_s)
                else:
                    seen_hdr.add(col_s)
            if dup_hdr:
                raise ValueError(
                    "profile column names must be unique nonempty strings "
                    f"(duplicate header(s): {dup_hdr[:5]})"
                )
        df = pd.read_csv(
            path, sep=sep, engine="python", dtype=str, keep_default_na=False
        )
        from_file = True
    elif isinstance(table, pd.DataFrame):
        df = table.copy()
        from_file = False
    else:
        raise TypeError("table must be a file path or pandas DataFrame")

    if df.empty:
        raise ValueError("reference table is empty")

    if gene_column is not None:
        if gene_column not in df.columns:
            raise ValueError(f"table has no gene column {gene_column!r}")
        raw_genes = df[gene_column].astype(str).tolist()
        df = df.drop(columns=[gene_column])
    else:
        for candidate in ("gene", "gene_id", "Unnamed: 0"):
            if candidate in df.columns:
                raw_genes = df[candidate].astype(str).tolist()
                df = df.drop(columns=[candidate])
                break
        else:
            if (
                not isinstance(df.index, pd.RangeIndex)
                and df.index.dtype == object
                or pd.api.types.is_string_dtype(df.index)
            ):
                raw_genes = df.index.astype(str).tolist()
            elif df.shape[1] >= 2 and (
                (
                    from_file
                    and pd.to_numeric(df.iloc[:, 0], errors="coerce").isna().any()
                )
                or (not from_file and not pd.api.types.is_numeric_dtype(df.iloc[:, 0]))
            ):
                first_col = df.columns[0]
                raw_genes = df[first_col].astype(str).tolist()
                df = df.drop(columns=[first_col])
            else:
                raise ValueError(
                    "could not identify gene ID column; pass gene_column= or index by gene IDs"
                )

    if df.shape[1] == 0:
        raise ValueError("reference table has no profile columns")

    profiles = tuple(str(c) for c in df.columns)
    if len(set(profiles)) != len(profiles) or any(not p.strip() for p in profiles):
        raise ValueError("profile column names must be unique nonempty strings")

    try:
        mat = df.to_numpy(dtype=np.float64, copy=True)
    except ValueError as exc:
        raise ValueError(
            "reference table values must be finite and nonnegative"
        ) from exc
    if not np.isfinite(mat).all() or np.any(mat < 0):
        raise ValueError("reference table values must be finite and nonnegative")

    genes = unwrap_gene_annotation(genes, genome=genome)
    keep_rows, canon_genes, sym_genes = _resolve_gene_mapping(
        raw_genes, genes=genes, genome=genome
    )
    sub = mat[keep_rows, :]
    col_sums = sub.sum(axis=0, keepdims=True)
    if np.any(col_sums <= 0):
        raise ValueError(
            "every reference profile column must have positive total weight"
        )
    fracs = sub / col_sums

    if metadata is None:
        meta_df = pd.DataFrame(
            {
                "id": list(profiles),
                "study": id,
                "donor": "",
                "tissue": "",
                "cell_type": list(profiles),
                "cell_state": "",
                "capture": "",
                "platform": "",
                "processing": "table",
                "n_cells": "",
            }
        )[list(PANEL_METADATA_COLUMNS)]
    else:
        meta_df = metadata.copy()

    prov = dict(provenance or {})
    input_source = str(table) if isinstance(table, (str, Path)) else "dataframe"
    prov.setdefault("source", input_source)
    prov.setdefault("input_source", input_source)
    prov.setdefault(
        "gene_column", str(gene_column) if gene_column is not None else "auto"
    )
    prov.setdefault(
        "gene_mapping",
        str(genes)
        if isinstance(genes, (str, Path))
        else ("dataframe" if genes is not None else "direct"),
    )
    prov["gene_symbols"] = list(sym_genes)

    panel = ReferencePanel(
        id=id,
        genome=genome,
        annotation=annotation,
        genes=canon_genes,
        profiles=profiles,
        expression=fracs,
        metadata=meta_df,
        provenance=prov,
    )
    if out is not None:
        write_panel(out, panel)
    return panel


def merge_panels(
    panels: Sequence[ReferencePanel | str | Path],
    *,
    id: str = "merged",
    genome: str | None = None,
    annotation: str | None = None,
    out=None,
) -> ReferencePanel:
    """Intersect shared genes, re-normalize columns, and combine multiple ReferencePanels."""
    if len(panels) < 2:
        raise ValueError("merge_panels requires at least two panels")
    loaded = [p if isinstance(p, ReferencePanel) else read_panel(p) for p in panels]
    genomes = {p.genome for p in loaded}
    if len(genomes) != 1:
        raise ValueError(
            f"cannot merge panels with differing genomes: {sorted(genomes)}"
        )
    target_genome = loaded[0].genome if genome is None else genome
    if target_genome != loaded[0].genome:
        raise ValueError(
            f"requested genome {target_genome} differs from panel genome {loaded[0].genome}"
        )
    target_ann = loaded[0].annotation if annotation is None else annotation

    shared_sets = [set(p.genes) for p in loaded[1:]]
    common_genes = tuple(g for g in loaded[0].genes if all(g in s for s in shared_sets))
    if len(common_genes) < 2:
        raise ValueError("fewer than two shared genes across panels to merge")

    all_raw_ids = [pid for p in loaded for pid in p.profiles]
    has_collision = len(set(all_raw_ids)) != len(all_raw_ids)

    mats: list[np.ndarray] = []
    meta_parts: list[pd.DataFrame] = []
    for p in loaded:
        g_idx = {g: i for i, g in enumerate(p.genes)}
        rows = np.asarray([g_idx[g] for g in common_genes], dtype=int)
        sub = p.expression[rows, :].astype(np.float64, copy=True)
        sums = sub.sum(axis=0, keepdims=True)
        if np.any(sums <= 0):
            raise ValueError(
                f"panel {p.id!r} has zero total expression on shared genes"
            )
        sub /= sums
        mats.append(sub)

        pm = _normalize_panel_metadata(p.metadata, p.profiles)
        if has_collision:
            pm["id"] = [f"{p.id}:{pid}" for pid in p.profiles]
        else:
            pm["id"] = list(p.profiles)
        meta_parts.append(pm)

    combined_mat = np.hstack(mats)
    combined_meta = pd.concat(meta_parts, ignore_index=True)
    if combined_meta["id"].duplicated().any():
        combined_meta["id"] = _deduplicate_ids(combined_meta["id"].tolist())
    profiles = tuple(combined_meta["id"].tolist())

    sym_lookup: dict[str, str] = {}
    for p in loaded:
        raw_syms = (
            p.provenance.get("gene_symbols")
            if isinstance(p.provenance, Mapping)
            else None
        )
        if raw_syms is not None and len(raw_syms) == len(p.genes):
            for g, sym in zip(p.genes, raw_syms):
                sym_lookup.setdefault(g, str(sym))
    common_syms = [sym_lookup.get(g, g) for g in common_genes]

    prov = {
        "merged_panels": [p.id for p in loaded],
        "gene_symbols": common_syms,
    }
    merged = ReferencePanel(
        id=id,
        genome=target_genome,
        annotation=target_ann,
        genes=common_genes,
        profiles=profiles,
        expression=combined_mat,
        metadata=combined_meta,
        provenance=prov,
    )
    if out is not None:
        write_panel(out, merged)
    return merged
