"""Versioned stage snapshots alongside human-readable reports.

The manifest is published last. Its checksums cover authoritative state and
child manifests; each child verifies its own state. Loading never runs discovery,
calibration, calling or grouping, and never imports a type named by an input file.
"""

import hashlib
import json
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .stage_codec import Decoder, Encoder

SCHEMA = "barcodecnv-stage"
SCHEMA_VERSION = 1
STAGES = {
    "discovery",
    "assessment",
    "selection",
    "calling",
    "grouping",
    "clone_states",
    "count_boundaries",
    "shared_boundaries",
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
    from .model import HaplotypeCNModel1, HaplotypeCNModelLarge
    from .total_cn import TotalCNModel3States, TotalCNModel6States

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
    from .model import Parameters
    from .workspaces import DepthParameters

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
    return registry[data["type"]](**data["fields"])


def _data(result, stage):
    if stage in ("count_boundaries", "shared_boundaries"):
        from .shared_boundary_result import TABLE_COLUMNS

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
            **{name: getattr(result, name) for name in TABLE_COLUMNS},
        )
    if stage == "discovery":
        data = {
            k: getattr(result, k)
            for k in (
                "metadata",
                "windows",
                "expression_sampling",
                "extensions",
                "extension_profiles",
            )
        }
        data["regions"] = [asdict(r) for r in result.regions]
        if result.kind == "dual":
            data.update(
                shared_phase=result.shared_phase,
                phase_paths=asdict(result.phase_paths)
                if result.phase_paths is not None
                else None,
                hf_confirmation=result.hf_confirmation,
                hf_partitions=result.hf_partitions,
            )
        return data
    if stage == "assessment":
        return {
            k: getattr(result, k)
            for k in ("metrics", "templates", "barcodes", "metadata")
        }
    if stage == "selection":
        return {k: getattr(result, k) for k in ("region_ids", "metadata")}
    if stage == "calling":
        evidence = result.assess_regions()
        return dict(
            model=_configuration(result.model, _models()),
            states=[asdict(s) for s in result.model.states],
            parameters=_configuration(result.parameters, _parameters()),
            probabilities=result.probabilities,
            assessed=result.assessed,
            barcodes=tuple(result.barcodes),
            metadata=result.metadata,
            state_evidence=asdict(evidence),
            state_metrics=evidence.metrics_table(),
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
            has_selection=result.selection is not None,
        )
    raise ValueError(f"unknown stage: {stage}")


def _dependencies(stage, data):
    if stage == "clone_states":
        return ("grouping/stage.json",)
    if stage in ("discovery", "count_boundaries", "shared_boundaries"):
        return ("prepared.h5",)
    if stage in ("assessment", "calling"):
        return ("discovery/stage.json",)
    if stage == "selection":
        return ("assessment/stage.json",)
    if stage == "grouping":
        return ("calls/stage.json",) + (
            ("selection/stage.json",) if data["has_selection"] else ()
        )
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
        writer_version=version("barcodecnv"),
        payload=payload,
        files={name: _digest(out / name) for name in files},
    )
    temporary = out / "stage.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    temporary.replace(out / "stage.json")


def load_result(path):
    """Load a versioned discovery, assessment, selection, call or grouping directory.

    Unversioned historical reports are not guessed into objects. Regenerate them
    with the versioned saver. TSV/plot exports are not authoritative load inputs.
    """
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
    if stage in ("count_boundaries", "shared_boundaries"):
        from .evidence import load_prepared
        from .phase_paths import PhasePathPosterior
        from .shared_boundary_result import SharedBoundaryResult

        if stage == "count_boundaries" and kind != "counts":
            raise ValueError("count-boundary snapshots must have counts evidence")
        prepared = load_prepared(out / "prepared.h5")
        if prepared.kind != kind:
            raise ValueError("boundary snapshot and prepared evidence kinds disagree")
        if data.get("phase_paths") is not None:
            data["phase_paths"] = PhasePathPosterior(**data["phase_paths"])
        # Snapshots predating the policy option always split at centromeres.
        # Retain that meaning when callers reconstruct options for a rerun.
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
    from . import stages
    from .event_evidence import (
        CountsEventEvidenceResult,
        CountsEventSelectionResult,
        DualEventEvidenceResult,
        DualEventSelectionResult,
    )
    from .evidence import load_prepared
    from .phase_paths import PhasePathPosterior
    from .region_states import RegionStateEvidence

    if stage == "clone_states":
        from .clone_states import CloneStateCallResult

        original = load_result(out / "grouping")
        if original.kind != kind:
            raise ValueError("clone-state evidence kind disagrees with grouping")
        return CloneStateCallResult(original=original, **data)

    classes = {
        "discovery": (
            stages.CountsSubclonalDiscoveryResult,
            stages.DualSubclonalDiscoveryResult,
        ),
        "assessment": (CountsEventEvidenceResult, DualEventEvidenceResult),
        "selection": (CountsEventSelectionResult, DualEventSelectionResult),
        "calling": (stages.CountsRegionalCallResult, stages.DualRegionalCallResult),
        "grouping": (stages.CountsCloneGroupingResult, stages.DualCloneGroupingResult),
    }
    cls = classes[stage][kind == "dual"]
    if stage == "discovery":
        data["regions"] = tuple(stages.SubclonalRegion(**r) for r in data["regions"])
        if kind == "dual" and data["phase_paths"] is not None:
            data["phase_paths"] = PhasePathPosterior(**data["phase_paths"])
        return cls(prepared=load_prepared(out / "prepared.h5"), **data)
    if stage == "assessment":
        discovery = load_result(out / "discovery")
        if not isinstance(discovery, stages.SubclonalDiscoveryResult):
            raise ValueError("assessment requires discovery snapshot")
        if data["barcodes"] != tuple(
            b for b in discovery.prepared.bundle.barcodes if b in data["barcodes"]
        ) or len(data["metrics"]) != len(discovery.regions):
            raise ValueError("event assessment axes disagree with discovery")
        if not data["metrics"].region_id.is_unique:
            raise ValueError("event assessment candidate IDs must be unique")
        if list(
            zip(data["metrics"].chrom, data["metrics"].start, data["metrics"].end)
        ) != [(r.chromosome, r.start, r.end) for r in discovery.regions]:
            raise ValueError("event assessment coordinates disagree with discovery")
        return cls(discovery=discovery, **data)
    if stage == "selection":
        return cls(assessment=load_result(out / "assessment"), **data)
    if stage == "calling":
        discovery = load_result(out / "discovery")
        if not isinstance(discovery, stages.SubclonalDiscoveryResult):
            raise ValueError("calling requires discovery snapshot")
        if data.pop("barcodes") != tuple(discovery.prepared.bundle.barcodes):
            raise ValueError("posterior barcode order disagrees with prepared evidence")
        data["model"] = _restore_configuration(data["model"], _models())
        if data["model"] is None:
            raise ValueError("regional calls require a model")
        if data.pop("states") != [asdict(s) for s in data["model"].states]:
            raise ValueError("saved state catalogue disagrees with model")
        data["parameters"] = _restore_configuration(data["parameters"], _parameters())
        evidence = RegionStateEvidence(**data["state_evidence"])
        metrics = data.pop("state_metrics")
        if (
            len(metrics) != len(evidence.starts)
            or list(metrics.region_id)
            != [f"R{i + 1:03d}" for i in range(len(evidence.starts))]
            or list(zip(metrics.chromosome, metrics.start, metrics.end))
            != list(zip(evidence.chromosomes, evidence.starts, evidence.ends))
        ):
            raise ValueError("regional metrics disagree with interval axis")
        b = discovery.prepared.bundle
        for chrom, start, end, a, z in zip(
            evidence.chromosomes,
            evidence.starts,
            evidence.ends,
            evidence.marker_starts,
            evidence.marker_stops,
        ):
            if (
                z > len(b.grid)
                or any(c != chrom for c in b.grid.chrom[a:z])
                or start != b.grid.start[a]
                or end != max(b.grid.end[z - 1], b.grid.start[z - 1] + 1)
            ):
                raise ValueError(
                    "regional evidence coordinates disagree with prepared markers"
                )
        if data["assessed"].dtype != np.dtype(bool):
            raise ValueError("assessed mask must be boolean")
        evidence.__dict__["_metrics"] = metrics
        data["state_evidence"] = evidence
        return cls(discovery=discovery, **data)
    calls = load_result(out / "calls")
    if not isinstance(calls, stages.RegionalCallResult):
        raise ValueError("grouping requires regional-call snapshot")
    if data.pop("barcodes") != tuple(calls.barcodes):
        raise ValueError("grouping barcode order disagrees with calls")
    selection = load_result(out / "selection") if data.pop("has_selection") else None
    if selection is not None and selection.discovery.regions != calls.discovery.regions:
        raise ValueError("selection disagrees with called regions")
    return cls(calls=calls, selection=selection, **data)
