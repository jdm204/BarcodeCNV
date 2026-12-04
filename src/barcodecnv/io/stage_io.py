"""Versioned stage snapshots alongside human-readable reports.

The manifest is published last. Its checksums cover authoritative state and
child manifests; each child verifies its own state. Loading never runs boundary
search, calibration, calling or grouping, and never imports a type named by an
input file.
"""

import hashlib
import json
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from .stage_codec import Decoder, Encoder


def _package_version():
    try:
        return version("barcodecnv")
    except PackageNotFoundError:
        return "0+unknown"


SCHEMA = "barcodecnv-stage"
SCHEMA_VERSION = 1
STAGES = {
    "shared_boundaries",
    "grouping",
    "clone_states",
    "composed_clone_states",
}


class LoadableStage:
    @classmethod
    def load(cls, path):
        """Restore a saved stage of this type without rerunning analysis."""
        result = load_result(path)
        if not isinstance(result, cls):
            raise ValueError(f"expected {cls.__name__}, found {type(result).__name__}")
        return result


def _digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _models():
    from ..calling.model import HaplotypeCNModel1, HaplotypeCNModelLarge
    from ..calling.total_cn import TotalCNModel3States, TotalCNModel6States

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
    from ..calling.model import Parameters
    from ..calling.workspaces import DepthParameters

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


def _data(result, stage):
    if stage == "shared_boundaries":
        from ..calling.shared_boundary_result import TABLE_COLUMNS

        evidence = result.assess_regions()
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
        return dict(
            groups=result.groups,
            support=result.support,
            method=result.method,
            metadata=result.metadata,
            barcodes=tuple(result.calls.barcodes),
        )
    if stage == "composed_clone_states":
        cp = result.clonal_profile
        return dict(
            composed=result.composed,
            clonal_profile=dict(
                segments=cp.segments,
                ploidy=float(cp.ploidy),
                ploidy_log_evidence={
                    float(k): float(v) for k, v in cp.ploidy_log_evidence.items()
                },
                kind=str(cp.kind),
                metadata=cp.metadata,
            ),
            metadata=result.metadata,
        )
    raise ValueError(f"unknown stage: {stage}")


def _dependencies(stage, data):
    if stage == "composed_clone_states":
        return ("clone_states/stage.json",)
    if stage == "clone_states":
        return ("grouping/stage.json",)
    if stage == "shared_boundaries":
        return ("prepared.h5",)
    if stage == "grouping":
        return ("calls/stage.json",)
    raise ValueError(f"unknown stage: {stage}")


def write_snapshot(result, out, stage):
    """Finish an existing report directory with exact state and a v1 manifest."""
    out = Path(out)
    data = _data(result, stage)
    encoder = Encoder()
    payload = encoder.encode(data)
    array_path = out / "stage_arrays.npz"
    np.savez_compressed(array_path, **encoder.arrays)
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
    temporary = out / "stage.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    temporary.replace(out / "stage.json")


def load_result(path):
    """Restore a versioned boundary, grouping or clone-state result."""
    out = Path(path)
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
            or spec["version"] != SCHEMA_VERSION
        ):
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
        required = {"stage_arrays.npz", *_dependencies(spec["stage"], data)}
        if set(spec["files"]) != required:
            raise ValueError("snapshot dependency manifest is incomplete")
        return _restore(out, spec["stage"], spec["kind"], data)
    except (KeyError, TypeError, ValueError, OSError, IndexError) as exc:
        raise ValueError(f"invalid stage snapshot at {out}: {exc}") from exc


def _restore(out, stage, kind, data):
    if stage == "shared_boundaries":
        from ..calling.phase_paths import PhasePathPosterior
        from ..calling.region_states import RegionStateEvidence
        from ..calling.shared_boundary_result import SharedBoundaryResult
        from .evidence import load_prepared

        prepared = load_prepared(out / "prepared.h5")
        if prepared.kind != kind:
            raise ValueError("boundary snapshot and prepared evidence kinds disagree")
        if data.get("phase_paths") is not None:
            data["phase_paths"] = PhasePathPosterior(**data["phase_paths"])
        if data.get("state_evidence") is not None:
            data["state_evidence"] = RegionStateEvidence(**data["state_evidence"])
        if "options" in data.get("metadata", {}):
            data["metadata"]["options"].setdefault("centromere_policy", "split")
        return SharedBoundaryResult(
            prepared=prepared,
            **{
                **data,
                "model": _restore_configuration(data["model"], _models()),
                "parameters": _restore_configuration(data["parameters"], _parameters()),
            },
        )
    if stage == "clone_states":
        from ..grouping.clone_states import CloneStateCallResult

        original = load_result(out / "grouping")
        if original.kind != kind:
            raise ValueError("clone-state evidence kind disagrees with grouping")
        return CloneStateCallResult(original=original, **data)
    if stage == "grouping":
        from ..calling.shared_boundary_result import SharedBoundaryResult
        from . import stages

        calls = load_result(out / "calls")
        if not isinstance(calls, SharedBoundaryResult) or calls.kind != kind:
            raise ValueError("grouping requires a matching shared_boundaries snapshot")
        if data.pop("barcodes") != tuple(calls.barcodes):
            raise ValueError("grouping barcode order disagrees with boundary calls")
        data.pop("has_selection", None)
        cls = (
            stages.CountsCloneGroupingResult
            if kind == "counts"
            else stages.DualCloneGroupingResult
        )
        return cls(calls=calls, **data)
    if stage == "composed_clone_states":
        from ..calling.clonal_hmm import (
            ClonalProfileResult,
            ComposedCloneStatesResult,
        )
        from ..grouping.clone_states import CloneStateCallResult

        clone_states = load_result(out / "clone_states")
        if (
            not isinstance(clone_states, CloneStateCallResult)
            or clone_states.kind != kind
        ):
            raise ValueError(
                "composed clone states require a matching clone_states snapshot"
            )
        cp_data = data["clonal_profile"]
        clonal_profile = ClonalProfileResult(
            segments=cp_data["segments"],
            ploidy=float(cp_data["ploidy"]),
            ploidy_log_evidence={
                float(k): float(v) for k, v in cp_data["ploidy_log_evidence"].items()
            },
            kind=str(cp_data["kind"]),
            metadata=cp_data["metadata"],
        )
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
