"""Exact-ID annotation of single-cell workflows with frozen clone assignments."""

import hashlib
import json
from dataclasses import asdict

import numpy as np
import pandas as pd


def _json_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def to_anndata(result, adata, *, key, clone_names, copy, overwrite):
    import anndata as ad

    if not isinstance(adata, ad.AnnData):
        raise TypeError("adata must be an AnnData object")
    if adata.isbacked:
        raise ValueError("load backed AnnData into memory with to_memory() first")
    if adata.is_view and not copy:
        raise ValueError("in-place annotation requires an actual AnnData, not a view")
    if not isinstance(key, str) or not key.strip() or "/" in key or "\x00" in key:
        raise ValueError("key must be a nonempty string without '/' or NUL")
    ids = adata.obs_names
    if (
        not ids.is_unique
        or ids.hasnans
        or any(not isinstance(c, str) or not c for c in ids)
        or not adata.obs.columns.is_unique
    ):
        raise ValueError("AnnData needs unique cell IDs and observation columns")

    model = result.model
    names = (
        {c: str(c) for c in model.clones} if clone_names is None else dict(clone_names)
    )
    if (
        set(names) != set(model.clones)
        or any(
            isinstance(c, bool) or not isinstance(c, (int, np.integer)) for c in names
        )
        or any(not isinstance(n, str) or not n.strip() for n in names.values())
        or len(set(names.values())) != len(names)
    ):
        raise ValueError(
            "clone_names must map every clone ID to a unique nonempty string"
        )
    labels = [names[c] for c in model.clones]
    categories = pd.Index(labels, dtype=object)
    training = pd.Index(model.training_cells)
    groups = model.metadata.get("training_groups", ())
    barcodes = model.metadata.get("training_barcodes", ())
    if (
        not training.is_unique
        or len(groups) != len(training)
        or len(barcodes) != len(training)
        or set(groups) - set(model.clones)
    ):
        raise ValueError("model lacks consistent training-cell clone/barcode metadata")
    calls = result.table().set_index("cell_id")
    if not calls.index.is_unique or tuple(calls.index) != result.observations.cell_ids:
        raise ValueError("assignment cell IDs must be unique and match the score axis")
    if len(calls.index.intersection(training)):
        raise ValueError("reference and predicted cells overlap")
    if set(calls.group) - {0, *model.clones}:
        raise ValueError("assignments contain unknown clone IDs")
    reference = ids.isin(training)
    scored = ids.isin(calls.index)
    if not np.any(reference | scored):
        raise ValueError(
            "no shared cells between AnnData and assignment/reference cells"
        )

    aligned = calls.reindex(ids)
    reference_clone = pd.Series(groups, index=training).reindex(ids).map(names)
    inferred_clone = aligned.group.map(names)  # Group zero becomes missing.
    annotations = pd.DataFrame(index=ids)
    for name, values in (
        ("clone", reference_clone.fillna(inferred_clone)),
        ("reference_clone", reference_clone),
        ("inferred_clone", inferred_clone),
    ):
        annotations[f"{key}_{name}"] = pd.Categorical(values, categories=categories)
    origin = np.full(len(ids), "not_scored", dtype=object)
    origin[scored] = "unassigned"
    origin[inferred_clone.notna().to_numpy()] = "inferred"
    origin[reference] = "barcode_reference"
    annotations[f"{key}_source"] = pd.Categorical(
        origin, categories=["barcode_reference", "inferred", "unassigned", "not_scored"]
    )
    annotations[f"{key}_lineage_barcode"] = pd.Categorical(
        pd.Series(barcodes, index=training).reindex(ids),
        categories=pd.Index(sorted(set(barcodes)), dtype=object),
    )
    for column in calls.columns.drop("group"):
        values = aligned[column]
        if column in ("preference", "runner_up", "evidence_preference"):
            values = pd.Categorical(values.map(names), categories=categories)
        elif column in ("informative", "prior_changed_preference"):
            values = pd.Categorical(values, categories=[False, True])
        elif column == "reason":
            values = pd.Categorical(
                values,
                categories=pd.Index(sorted(calls[column].unique()), dtype=object),
            )
        annotations[f"{key}_{column}"] = values

    score_key, weight_key = f"{key}_scores", f"{key}_score_weights"
    if not overwrite and (
        len(adata.obs.columns.intersection(annotations.columns))
        or key in adata.uns
        or score_key in adata.obsm
        or weight_key in adata.obsm
    ):
        raise ValueError(
            "export fields already exist; choose another key or overwrite=True"
        )
    positions = calls.index.get_indexer(ids[scored])
    scores = np.full((len(ids), len(model.clones)), np.nan)
    weights = np.full_like(scores, np.nan)
    scores[scored] = result.scores[positions]
    weights[scored] = result.score_weights[positions]

    # Signature is shared across CV folds; fingerprint also identifies the fitted parameters.
    fingerprint = hashlib.sha256(model.signature.encode())
    fingerprint.update(json.dumps(model.training_cells).encode())
    for name, array in sorted(model.parameters.items()):
        fingerprint.update(json.dumps([name, str(array.dtype), array.shape]).encode())
        fingerprint.update(array.tobytes())
    provenance = dict(
        schema="barcodecnv-anndata-cell-assignment-v1",
        model_signature=model.signature,
        model_fingerprint=fingerprint.hexdigest(),
        feature_schema_id=model.schema.identity,
        options=asdict(model.options),
        decision=result.decision,
        clone_ids=np.asarray(model.clones, dtype=int),
        clone_names=np.asarray(labels, dtype=object),
        clone_prior=model.clone_prior,
        score_key=score_key,
        score_weight_key=weight_key,
        score_weight_interpretation="uncalibrated relative weights, not posterior probabilities",
        model_metadata_json=json.dumps(model.metadata, default=_json_default),
        training_cell_ids=np.asarray(model.training_cells, dtype=object),
        join_counts=dict(
            anndata_cells=len(ids),
            reference_cells=int(reference.sum()),
            scored_cells=int(scored.sum()),
            assigned_cells=int(inferred_clone.notna().sum()),
            unassigned_cells=int((origin == "unassigned").sum()),
            not_scored_cells=int((origin == "not_scored").sum()),
            excluded_reference_cells=int((~training.isin(ids)).sum()),
            excluded_prediction_cells=int((~calls.index.isin(ids)).sum()),
        ),
    )
    if result.calibration is not None:
        policy = result.calibration
        provenance["calibration"] = dict(
            signature=policy.signature,
            clone_ids=np.array(list(policy.thresholds), dtype=int),
            thresholds=np.array(list(policy.thresholds.values()), dtype=float),
            ood_thresholds_json=json.dumps(
                policy.ood_thresholds, sort_keys=True, default=_json_default
            ),
            metadata_json=json.dumps(policy.metadata, default=_json_default),
        )

    # Validate and prepare everything before mutating the caller's object.
    target = adata.copy() if copy else adata
    obs = target.obs.copy()
    for column in annotations:
        obs[column] = annotations[column]
    target.obs = obs
    target.obsm[score_key] = scores
    target.obsm[weight_key] = weights
    target.uns[key] = provenance
    return target
