"""Versioned stage snapshots alongside human-readable reports.

The manifest is published last. Its checksums cover authoritative state and
child manifests; each child verifies its own state. Loading never runs boundary
search, calibration, calling or grouping, and never imports a type named by an
input file.
"""

import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .core.genome import DEFAULT_GENOME
from .io.fs import (
    atomic_json,
)
from .io.fs import (
    file_digest as _digest,
)
from .io.fs import (
    package_version as _package_version,
)
from .io.stage_codec import Decoder, Encoder

SCHEMA = "barcodecnv-stage"
SCHEMA_VERSION = 2
SUPPORTED_SCHEMA_VERSIONS = (SCHEMA_VERSION,)
STAGES = {
    "shared_boundaries",
    "grouping",
    "clone_states",
    "composed_clone_states",
}


class LoadableStage:
    @classmethod
    def load(cls, path, *, prepared=None):
        """Restore a saved stage of this type without rerunning analysis."""
        result = load_result(path, prepared=prepared)
        if not isinstance(result, cls):
            raise ValueError(f"expected {cls.__name__}, found {type(result).__name__}")
        return result


def _models():
    from .calling.model import HaplotypeCNModel1, HaplotypeCNModelLarge
    from .calling.total_cn import TotalCNModel3States, TotalCNModel6States

    return {
        c.__name__: c
        for c in (
            HaplotypeCNModel1,
            HaplotypeCNModelLarge,
            TotalCNModel3States,
            TotalCNModel6States,
        )
    }


def _parameters():
    from .calling.model import Parameters
    from .calling.workspaces import DepthParameters

    return {c.__name__: c for c in (Parameters, DepthParameters)}


def _configuration(value, registry):
    if value is None:
        return None
    name = type(value).__name__
    if registry.get(name) is not type(value):
        raise ValueError(f"unsupported snapshot configuration: {name}")
    return {"type": name, "fields": asdict(value)}


def _restore_configuration(data, registry):
    if data is None:
        return None
    if data["type"] not in registry:
        raise ValueError(f"unsupported snapshot configuration: {data['type']}")
    fields = dict(data["fields"])
    # Pre-0.5.0 HaplotypeCNModel1(baseline_ploidy=3) snapshots used the legacy
    # 10-state catalogue and did not serialize catalogue_version.
    if (
        data["type"] == "HaplotypeCNModel1"
        and "catalogue_version" not in fields
        and int(fields.get("baseline_ploidy", 2)) == 3
    ):
        fields["catalogue_version"] = 1
    return registry[data["type"]](**fields)


def _encode_clonal_profile(cp):
    if cp is None:
        return None
    return dict(
        segments=cp.segments,
        ploidy=float(cp.ploidy),
        ploidy_log_evidence={
            float(k): float(v) for k, v in cp.ploidy_log_evidence.items()
        },
        kind=str(cp.kind),
        metadata=cp.metadata,
    )


def _decode_clonal_profile(cp_data):
    if cp_data is None:
        return None
    from .calling.clonal_hmm import ClonalProfileResult

    return ClonalProfileResult(
        segments=cp_data["segments"],
        ploidy=float(cp_data["ploidy"]),
        ploidy_log_evidence={
            float(k): float(v) for k, v in cp_data["ploidy_log_evidence"].items()
        },
        kind=str(cp_data["kind"]),
        metadata=cp_data["metadata"],
    )


def _data(result, stage):
    if stage == "shared_boundaries":
        from .calling.shared_boundary_result import TABLE_COLUMNS, _rle_chroms

        evidence = result.assess_regions()
        grid = result.grid
        return dict(
            model=_configuration(result.model, _models()),
            parameters=_configuration(result.parameters, _parameters()),
            probabilities=result.probabilities,
            assessed=result.assessed,
            metadata=result.metadata,
            shared_phase=result.shared_phase,
            phase_paths=asdict(result.phase_paths)
            if result.phase_paths is not None
            else None,
            state_evidence=asdict(evidence),
            genome=result.genome,
            barcodes=tuple(result.barcodes),
            barcode_cell_counts=result.barcode_cell_counts,
            grid_chrom_rle=_rle_chroms(grid.chrom),
            grid_start=grid.start,
            grid_end=grid.end,
            gene_markers=result.gene_markers,
            gene_ids=(
                np.asarray(result.gene_ids, dtype=str)
                if result.gene_ids is not None
                else None
            ),
            effective_reference_fractions=result._effective_reference_fractions,
            prepared_fingerprint=result._prepared_fingerprint,
            is_self_referenced=result.is_self_referenced,
            **{name: getattr(result, name) for name in TABLE_COLUMNS},
        )
    if stage == "clone_states":
        return {
            k: getattr(result, k)
            for k in (
                "groups",
                "probabilities",
                "state_prior",
                "clone_metrics",
                "member_metrics",
                "metadata",
            )
        }
    if stage == "grouping":
        payload = dict(
            groups=result.groups,
            support=result.support,
            method=result.method,
            metadata=result._export_metadata(),
            barcodes=tuple(result.calls.barcodes),
        )
        clonal_profile = getattr(result, "clonal_profile", None)
        if clonal_profile is not None:
            payload["clonal_profile"] = _encode_clonal_profile(clonal_profile)
        seg_ll = getattr(result, "segment_log_likelihoods", None)
        if seg_ll is not None:
            payload["segment_log_likelihoods"] = seg_ll
        off_ll = getattr(result, "segment_offset_log_likelihoods", None)
        off_w = getattr(result, "segment_offset_log_weights", None)
        if off_ll is not None and off_w is not None:
            payload["segment_offset_log_likelihoods"] = off_ll
            payload["segment_offset_log_weights"] = off_w
        gene_islands = getattr(result, "gene_islands", None)
        if gene_islands is not None:
            gi_rows = [
                pd.DataFrame(
                    {
                        "chromosome": str(ch),
                        "start": np.asarray(st, dtype=np.int64),
                        "end": np.asarray(en, dtype=np.int64),
                    }
                )
                for ch, (st, en) in gene_islands.items()
            ]
            payload["gene_islands"] = (
                pd.concat(gi_rows, ignore_index=True)
                if gi_rows
                else pd.DataFrame(columns=["chromosome", "start", "end"])
            )
            payload["gene_islands_chroms"] = [str(ch) for ch in gene_islands]
        composed = getattr(result, "composed_clone_states", None)
        sub_states = getattr(result, "subclonal_states", None)
        if sub_states is None and composed is not None:
            sub_states = getattr(composed, "clone_states", None)
        if sub_states is not None:
            payload["subclonal_states"] = {
                k: getattr(sub_states, k)
                for k in (
                    "groups",
                    "probabilities",
                    "state_prior",
                    "clone_metrics",
                    "member_metrics",
                    "metadata",
                )
            }
        if composed is not None:
            comp_payload = dict(
                composed=composed.composed,
                metadata=composed.metadata,
            )
            if (
                getattr(result, "clonal_profile", None) is None
                and getattr(composed, "clonal_profile", None) is not None
            ):
                comp_payload["clonal_profile"] = _encode_clonal_profile(
                    composed.clonal_profile
                )
            payload["composed_clone_states"] = comp_payload
        return payload
    if stage == "composed_clone_states":
        return dict(
            composed=result.composed,
            clonal_profile=_encode_clonal_profile(result.clonal_profile),
            metadata=result.metadata,
        )
    raise ValueError(f"unknown stage: {stage}")


def _dependencies(stage, data):
    if stage == "composed_clone_states":
        return ("clone_states/stage.json",)
    if stage == "clone_states":
        return ("grouping/stage.json",)
    if stage == "shared_boundaries":
        return ()
    if stage == "grouping":
        return ("calls/stage.json",)
    raise ValueError(f"unknown stage: {stage}")


def write_snapshot(result, out, stage):
    """Finish an existing report directory with exact state and a v2 manifest."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if stage == "grouping":
        write_snapshot(result.calls, out / "calls", "shared_boundaries")
    elif stage == "clone_states":
        write_snapshot(result.original, out / "grouping", "grouping")
    elif stage == "composed_clone_states":
        write_snapshot(result.clone_states, out / "clone_states", "clone_states")
    data = _data(result, stage)
    encoder = Encoder()
    payload = encoder.encode(data)
    array_path = out / "stage_arrays.npz"
    fd, tmp_name = tempfile.mkstemp(prefix=".stage_arrays.", suffix=".npz", dir=out)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        np.savez_compressed(tmp_path, **encoder.arrays)
        os.replace(tmp_path, array_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    files = ("stage_arrays.npz", *_dependencies(stage, data))
    manifest = dict(
        schema=SCHEMA,
        version=SCHEMA_VERSION,
        stage=stage,
        kind=result.kind,
        writer_version=_package_version(),
        payload=payload,
        files={name: _digest(out / name) for name in files},
    )
    atomic_json(out / "stage.json", manifest, indent=2, allow_nan=False)


def load_result(path, *, prepared=None):
    """Restore a versioned v2 boundary, grouping or clone-state snapshot.

    Parameters
    ----------
    path:
        Directory containing ``snapshot/stage.json`` or ``stage.json``.
    prepared:
        Optional path to ``prepared.h5`` or a loaded ``PreparedEvidence``
        object to reattach for raw-evidence methods (e.g. ``plot_signals()``,
        ``barcode_cn_table()``, ``group_clones()``, ``fit_cell_assigner()``).
        When omitted, tables, metadata, trees, clonal segments, clone states,
        and summary plots remain directly available.
    """
    out = Path(path)
    manifest_path = out / "stage.json"
    if not manifest_path.is_file() and (out / "snapshot" / "stage.json").is_file():
        out = out / "snapshot"
        manifest_path = out / "stage.json"
    if not manifest_path.is_file():
        raise ValueError(
            f"no versioned stage manifest at {out}; unversioned or incomplete snapshot"
        )
    try:
        spec = json.loads(manifest_path.read_text())
        if not isinstance(spec, dict) or not isinstance(spec.get("files"), dict):
            raise ValueError("manifest and dependency list must be objects")
        if any(
            not isinstance(name, str) or not isinstance(digest, str)
            for name, digest in spec["files"].items()
        ):
            raise ValueError("invalid dependency name or checksum")
        if (
            spec["schema"] != SCHEMA
            or type(spec["version"]) is not int
            or spec["version"] not in SUPPORTED_SCHEMA_VERSIONS
        ):
            if spec.get("schema") == SCHEMA and spec.get("version") == 1:
                raise ValueError(
                    "snapshot schema version 1 is no longer supported in v0.7.0; "
                    "re-run inference to generate a v2 snapshot"
                )
            raise ValueError(
                f"unsupported stage schema/version: {spec.get('schema')!r}/{spec.get('version')!r}"
            )
        if spec["stage"] not in STAGES or spec["kind"] not in ("counts", "dual"):
            raise ValueError("unsupported stage or evidence kind")
        if "stage_arrays.npz" not in spec["files"]:
            raise ValueError("snapshot array dependency is missing")
        for name, expected in spec["files"].items():
            file = out / name
            if not file.resolve().is_relative_to(out.resolve()):
                raise ValueError("snapshot dependency escapes its directory")
            if not file.is_file() or _digest(file) != expected:
                raise ValueError(f"missing or changed snapshot dependency: {name}")
        with np.load(out / "stage_arrays.npz", allow_pickle=False) as arrays:
            data = Decoder(arrays).decode(spec["payload"])
        if not isinstance(data, dict):
            raise ValueError("stage payload must be a field mapping")
        required = {
            "stage_arrays.npz",
            *_dependencies(spec["stage"], data),
        }
        if set(spec["files"]) != required:
            raise ValueError("snapshot dependency manifest is incomplete")
        return _restore(
            out,
            spec["stage"],
            spec["kind"],
            data,
            prepared=prepared,
        )
    except (KeyError, TypeError, ValueError, OSError, IndexError) as exc:
        raise ValueError(f"invalid stage snapshot at {out}: {exc}") from exc


def _restore_grouping_options(metadata):
    """Consume serialized settings once, including earlier v2 snapshot layouts."""
    from .grouping.options import (
        GROUPING_ALIASES,
        GroupingPriorOptions,
        SegmentNuisanceOptions,
        SubclonalMixtureOptions,
    )

    raw = metadata.pop("method_options", None)
    if raw is not None and metadata.get("options") == raw:
        # Some direct fits persisted the same grouping options twice.
        metadata.pop("options")
    if raw is None:
        # Direct fits used options. An inference request can also wrap a nested
        # grouping configuration with top-level overrides.
        request = metadata.get("options", {})
        if "grouping_options" in request:
            raw = dict(request["grouping_options"] or {})
            for alias, field in GROUPING_ALIASES:
                if request.get(alias) is not None:
                    raw[field] = request[alias]
        else:
            raw = metadata.pop("options", {})

    # Snapshots predating regulatory ASE used only the ordinary ASE outlier.
    values = dict(raw)
    values.setdefault("regulatory_probability", 0.0)
    for name, cls in (
        ("nuisance", SegmentNuisanceOptions),
        ("prior", GroupingPriorOptions),
    ):
        nested = dict(values.pop(name, {}))
        for key in cls.__dataclass_fields__.keys() & values.keys():
            nested[key] = values.pop(key)
        values[name] = cls(**nested)
    return SubclonalMixtureOptions(**values)


def _restore(out, stage, kind, data, *, prepared=None):
    if stage == "shared_boundaries":
        from .calling.phase_paths import PhasePathPosterior
        from .calling.region_states import RegionStateEvidence
        from .calling.shared_boundary_result import (
            SharedBoundaryResult,
            _decode_rle_chroms,
        )
        from .io.data import Grid

        if data.get("phase_paths") is not None:
            data["phase_paths"] = PhasePathPosterior(**data["phase_paths"])
        if data.get("state_evidence") is not None:
            data["state_evidence"] = RegionStateEvidence(**data["state_evidence"])
        if "options" in data.get("metadata", {}):
            data["metadata"]["options"].setdefault("centromere_policy", "split")

        genome = data.pop("genome", DEFAULT_GENOME)
        barcodes = data.pop("barcodes", None)
        barcode_cell_counts = data.pop("barcode_cell_counts", None)
        grid_chrom_rle = data.pop("grid_chrom_rle", None)
        grid_start = data.pop("grid_start", None)
        grid_end = data.pop("grid_end", None)
        gene_markers = data.pop("gene_markers", None)
        gene_ids = data.pop("gene_ids", None)
        effective_ref = data.pop("effective_reference_fractions", None)
        fingerprint = data.pop("prepared_fingerprint", None)
        is_self_ref = data.pop("is_self_referenced", None)

        grid = None
        if (
            grid_chrom_rle is not None
            and grid_start is not None
            and grid_end is not None
        ):
            grid = Grid(
                _decode_rle_chroms(grid_chrom_rle),
                grid_start,
                grid_end,
            )

        res = SharedBoundaryResult(
            prepared=None,
            _kind=kind,
            _genome=genome,
            _barcodes=tuple(barcodes) if barcodes is not None else None,
            _barcode_cell_counts=barcode_cell_counts,
            _grid=grid,
            _gene_markers=gene_markers,
            _gene_ids=tuple(str(x) for x in gene_ids) if gene_ids is not None else None,
            _effective_reference_fractions=effective_ref,
            _prepared_fingerprint=fingerprint,
            _is_self_referenced=is_self_ref,
            **{
                **data,
                "model": _restore_configuration(data["model"], _models()),
                "parameters": _restore_configuration(data["parameters"], _parameters()),
            },
        )
        if prepared is not None:
            res = res.with_prepared(prepared)
        return res
    if stage == "clone_states":
        from .grouping.clone_states import CloneStateCallResult

        original = load_result(out / "grouping", prepared=prepared)
        if original.kind != kind:
            raise ValueError("clone-state evidence kind disagrees with grouping")
        return CloneStateCallResult(original=original, **data)
    if stage == "grouping":
        from .calling.shared_boundary_result import SharedBoundaryResult
        from .grouping import grouping_result as stages

        calls = load_result(out / "calls", prepared=prepared)
        if not isinstance(calls, SharedBoundaryResult) or calls.kind != kind:
            raise ValueError("grouping requires a matching shared_boundaries snapshot")
        if data.pop("barcodes") != tuple(calls.barcodes):
            raise ValueError("grouping barcode order disagrees with boundary calls")
        clonal_profile = _decode_clonal_profile(data.pop("clonal_profile", None))
        seg_ll = data.pop("segment_log_likelihoods", None)
        off_ll = data.pop("segment_offset_log_likelihoods", None)
        off_w = data.pop("segment_offset_log_weights", None)
        gi_df = data.pop("gene_islands", None)
        gi_chroms = data.pop("gene_islands_chroms", None)
        gene_islands = None
        if isinstance(gi_df, pd.DataFrame):
            gene_islands = {}
            if isinstance(gi_chroms, (list, tuple)):
                for ch in gi_chroms:
                    gene_islands[str(ch)] = (
                        np.empty(0, dtype=np.int64),
                        np.empty(0, dtype=np.int64),
                    )
            if not gi_df.empty:
                for ch, grp in gi_df.groupby("chromosome", sort=False):
                    gene_islands[str(ch)] = (
                        grp["start"].to_numpy(dtype=np.int64),
                        grp["end"].to_numpy(dtype=np.int64),
                    )
        sub_spec = data.pop("subclonal_states", None)
        composed_spec = data.pop("composed_clone_states", None)
        cls = (
            stages.CountsCloneGroupingResult
            if kind == "counts"
            else stages.DualCloneGroupingResult
        )
        grouping = cls(
            calls=calls,
            fitted_options=_restore_grouping_options(data["metadata"]),
            clonal_profile=clonal_profile,
            segment_log_likelihoods=seg_ll,
            segment_offset_log_likelihoods=off_ll,
            segment_offset_log_weights=off_w,
            gene_islands=gene_islands,
            **data,
        )
        sub_states = None
        if sub_spec is not None:
            from .grouping.clone_states import CloneStateCallResult

            sub_states = CloneStateCallResult(original=grouping, **sub_spec)
            grouping.subclonal_states = sub_states
        if composed_spec is not None:
            composed_cp = clonal_profile
            if composed_cp is None and composed_spec.get("clonal_profile") is not None:
                composed_cp = _decode_clonal_profile(composed_spec["clonal_profile"])
            if composed_cp is not None:
                from .grouping.compose import ComposedCloneStatesResult

                grouping.composed_clone_states = ComposedCloneStatesResult(
                    composed=composed_spec["composed"],
                    clonal_profile=composed_cp,
                    clone_states=sub_states,
                    metadata=composed_spec["metadata"],
                )
        return grouping
    if stage == "composed_clone_states":
        from .grouping.clone_states import CloneStateCallResult
        from .grouping.compose import ComposedCloneStatesResult

        clone_states = load_result(out / "clone_states", prepared=prepared)
        if (
            not isinstance(clone_states, CloneStateCallResult)
            or clone_states.kind != kind
        ):
            raise ValueError(
                "composed clone states require a matching clone_states snapshot"
            )
        clonal_profile = _decode_clonal_profile(data["clonal_profile"])
        if clonal_profile.kind != kind:
            raise ValueError(
                "composed clone states clonal_profile kind disagrees with stage kind"
            )
        return ComposedCloneStatesResult(
            composed=data["composed"],
            clonal_profile=clonal_profile,
            clone_states=clone_states,
            metadata=data["metadata"],
        )
    raise ValueError(f"unknown stage: {stage}")
