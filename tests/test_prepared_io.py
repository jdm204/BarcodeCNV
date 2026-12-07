"""Completed artifacts are portable, integrity-checked and published once."""

import json

import h5py
import numpy as np
import pytest
from test_cli import example_bundle

from barcodecnv import api
from barcodecnv.io import prepared_io
from barcodecnv.io.bundle import write_bundle
from barcodecnv.prep.evidence import prepared_from_bundle


def prepared():
    return prepared_from_bundle(example_bundle())


def test_complete_envelope_and_portable_roundtrip(tmp_path):
    result = prepared()
    path = tmp_path / "prepared.h5"
    result.write(path)
    with h5py.File(path) as f:
        assert f.attrs["prepared_schema"] == "barcodecnv-prepared"
        assert f.attrs["bundle_schema"] == "barcodecnv-bundle-v1"
        assert "pbpc_schema" not in f.attrs
        assert f["counts/expression/data"].compression == "gzip"
        assert "population_phase" not in f["snps"]
        assert f.attrs["prepared_schema_version"] == 1
        assert f.attrs["prepared_status"] == "complete"
        assert f.attrs["producer_version"]
        software = json.loads(f.attrs["producer_software_identity"])
        assert software["package_version"] == f.attrs["producer_version"]
        assert software["source"]["files"]["prep/preprocessing.py"]
    moved = tmp_path / "moved.h5"
    path.rename(moved)
    restored = api.load_prepared(moved, require_versioned=True)
    np.testing.assert_array_equal(
        restored.bundle.expression.toarray(), result.bundle.expression.toarray()
    )
    before = moved.read_bytes()
    with pytest.raises(FileExistsError):
        result.write(moved)
    assert moved.read_bytes() == before


@pytest.mark.parametrize(
    "change",
    [
        "counts",
        "metadata",
        "software",
        "missing",
        "extra",
        "external",
        "schema",
        "incomplete",
    ],
)
def test_reject_corruption(tmp_path, change):
    path = tmp_path / "prepared.h5"
    prepared().write(path)
    with h5py.File(path, "a") as f:
        if change == "counts":
            f["counts/expression/data"][0] += 1
        elif change == "software":
            f.attrs["producer_software_identity"] = "{}"
        elif change == "metadata":
            f.attrs["genome"] = "wrong"
        elif change == "missing":
            del f["preparation_provenance"]
        elif change == "extra":
            f.create_dataset("unexpected", data=[1])
        elif change == "external":
            f["external"] = h5py.ExternalLink("other.h5", "data")
        elif change == "schema":
            f.attrs["prepared_schema_version"] = 999
        else:
            del f.attrs["prepared_manifest"]
    with pytest.raises(ValueError, match="integrity|self-contained|schema|incomplete"):
        api.load_prepared(path)


def test_failed_build_never_publishes(tmp_path, monkeypatch):
    p = prepared()
    path = tmp_path / "prepared.h5"

    def fail(*args, **kwargs):
        raise RuntimeError("injected context failure")

    monkeypatch.setattr(p, "_write_context", fail)
    with pytest.raises(RuntimeError, match="injected"):
        p.write(path)
    assert not path.exists()
    assert not list(tmp_path.iterdir())
    monkeypatch.undo()
    monkeypatch.setattr(prepared_io, "seal", fail)
    with pytest.raises(RuntimeError, match="injected"):
        p.write(path)
    assert not list(tmp_path.iterdir())


def test_legacy_is_explicitly_distinguishable(tmp_path):
    path = tmp_path / "legacy.h5"
    write_bundle(path, example_bundle())
    assert api.load_prepared(path).bundle.cell_ids
    with pytest.raises(ValueError, match="legacy"):
        api.load_prepared(path, require_versioned=True)


def test_complete_artifact_load_does_not_require_producer_software(
    monkeypatch, tmp_path
):
    path = tmp_path / "prepared.h5"
    prepared().write(path)

    def unavailable():
        raise AssertionError(
            "loading finished artifacts must not require current software identity"
        )

    monkeypatch.setattr(prepared_io, "software_identity", unavailable)
    assert api.load_prepared(path, require_versioned=True).kind == "counts"


def test_seal_supports_custom_schema_without_prepared_evidence_fields(tmp_path):
    custom_path = tmp_path / "custom.h5"

    def write_custom(temp):
        with h5py.File(temp, "w") as f:
            f.create_dataset("payload", data='{"ok": true}')

    def require_payload(handle):
        if "payload" not in handle:
            raise ValueError("missing payload")

    prepared_io.publish(
        custom_path, write_custom, schema="barcodecnv-custom", validate=require_payload
    )
    with h5py.File(custom_path, "r") as f:
        assert prepared_io.verify(f, schema="barcodecnv-custom") is True
        assert "preparation_provenance" not in f
        assert "evidence_kind" not in f.attrs
