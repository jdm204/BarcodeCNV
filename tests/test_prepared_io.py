"""Completed artifacts are portable, integrity-checked and published once."""

import json
from dataclasses import replace

import h5py
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csc_matrix
from test_cli import example_bundle

from barcodecnv import api
from barcodecnv.io import prepared_io
from barcodecnv.io.bundle import sparse_counts, write_bundle
from barcodecnv.io.data import owned
from barcodecnv.prep.evidence import (
    prepared_from_bundle,
    project_reference_fractions,
    with_sex_info,
)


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


def test_evidence_with_sex_info_clears_output_dir_and_project_fractions_rejects_nan_neg(
    tmp_path,
):
    from test_cli import example_bundle

    prep = prepared_from_bundle(example_bundle(), kind="counts")
    prep = replace(prep, output_directory=tmp_path)
    updated = with_sex_info(prep, {"sex": "XX", "karyotype": "XX"})
    assert updated.output_directory is None

    with pytest.raises(ValueError, match="finite and nonnegative"):
        project_reference_fractions({"G1": float("nan")}, ["G1"])
    with pytest.raises(ValueError, match="finite and nonnegative"):
        project_reference_fractions({"G1": -0.05}, ["G1"])


def test_data_owned_and_sparse_counts_reject_bool_and_overflow():
    with pytest.raises(ValueError, match="booleans"):
        owned([True, False], np.int64)
    with pytest.raises(ValueError, match="overflow"):
        owned([1e30], np.int64)
    with pytest.raises(ValueError, match="booleans"):
        sparse_counts(csc_matrix(np.array([[True]])), (1, 1))
    with pytest.raises(ValueError, match="overflow"):
        sparse_counts(csc_matrix(np.array([[1e30]])), (1, 1))


def test_load_cells_allele_validation():
    """load_cells rejects float positions, partial-NaN het, and duplicate allele rows."""

    from scipy.sparse import csc_matrix

    from barcodecnv.io.expression import ExpressionInput
    from barcodecnv.io.loading import load_cells

    genes_df = pd.DataFrame(
        [("G1", "chr1", 10_000, 15_000)],
        columns=["gene", "chromosome", "start", "end"],
    )
    expr = ExpressionInput(
        csc_matrix(np.array([[10, 12]], dtype=np.int64)),
        ("G1",),
        ("c1", "c2"),
        np.array([10.0, 12.0]),
        ("B1", "B2"),
    )
    labels = pd.DataFrame([("c1", "B1"), ("c2", "B2")], columns=["cell", "barcode"])

    # 1. Float position truncation rejected
    float_pos = pd.DataFrame(
        [
            dict(
                cell="c1",
                chromosome="chr1",
                position=1234.5,
                h1=5,
                h2=5,
                genetic_cm=0.1,
            )
        ]
    )
    with pytest.raises(ValueError, match="integer"):
        load_cells(expr, labels, genes_df, alleles=float_pos)

    # 2. Partial-NaN het rejected (pandas nunique() previously ignored NaN)
    partial_nan_het = pd.DataFrame(
        [
            dict(
                cell="c1",
                chromosome="chr1",
                position=12000,
                h1=5,
                h2=5,
                het=1.0,
                genetic_cm=0.1,
            ),
            dict(
                cell="c2",
                chromosome="chr1",
                position=12000,
                h1=3,
                h2=7,
                het=np.nan,
                genetic_cm=0.1,
            ),
        ]
    )
    with pytest.raises(ValueError, match="het"):
        load_cells(expr, labels, genes_df, alleles=partial_nan_het)

    # 3. Duplicate (cell, chromosome, position) rejected instead of silently summed
    dup_rows = pd.DataFrame(
        [
            dict(
                cell="c1", chromosome="chr1", position=12000, h1=5, h2=5, genetic_cm=0.1
            ),
            dict(
                cell="c1", chromosome="chr1", position=12000, h1=2, h2=3, genetic_cm=0.1
            ),
        ]
    )
    with pytest.raises(ValueError, match="duplicate allele rows"):
        load_cells(expr, labels, genes_df, alleles=dup_rows)


def test_prepared_from_bundle_noncanonical_contigs_and_unoccupied_bins(tmp_path):
    """prepared_from_bundle and load_prepared preserve non-canonical contig order and unoccupied bins."""

    from scipy.sparse import csc_matrix

    from barcodecnv.calling.shared_boundary_result import prepared_fingerprint
    from barcodecnv.io.bundle import CellBundle
    from barcodecnv.io.data import Grid, Loci
    from barcodecnv.prep.evidence import load_prepared, prepared_from_bundle

    # Non-canonical contig order: chr2 BEFORE chr1, plus unoccupied bin 1 (chr2:50000-50000)
    grid = Grid(
        chrom=("chr2", "chr2", "chr2", "chr1"),
        start=np.array([10_000, 50_000, 80_000, 10_000], dtype=np.int64),
        end=np.array([15_000, 50_000, 80_000, 15_000], dtype=np.int64),
    )
    loci = Loci(
        marker=np.array([2, 3], dtype=np.int64),
        position=np.array([80_000, 12_000], dtype=np.int64),
        genetic_cm=np.array([0.1, 0.2], dtype=np.float64),
    )
    bundle = CellBundle(
        grid=grid,
        loci=loci,
        gene_ids=("G_CHR2", "G_CHR1"),
        gene_markers=np.array([0, 3], dtype=np.int64),
        reference_fractions=np.array([0.5, 0.5], dtype=np.float64),
        cell_ids=("c1", "c2"),
        barcode_labels=("B1", "B2"),
        libraries=np.array([100.0, 100.0], dtype=np.float64),
        expression=csc_matrix(np.array([[50, 50], [50, 50]], dtype=np.int64)),
        h1=csc_matrix(np.array([[5, 5], [5, 5]], dtype=np.int64)),
        h2=csc_matrix(np.array([[5, 5], [5, 5]], dtype=np.int64)),
        het=np.array([1.0, 1.0], dtype=np.float64),
    )
    prep = prepared_from_bundle(bundle, kind="dual")
    assert prep.bundle.grid.chrom == ("chr2", "chr2", "chr2", "chr1")
    assert len(prep.bundle.grid) == 4
    fp_orig = prepared_fingerprint(prep)

    out_h5 = tmp_path / "prepared.h5"
    prep.write(out_h5)
    reloaded = load_prepared(out_h5)
    assert reloaded.bundle.grid.chrom == ("chr2", "chr2", "chr2", "chr1")
    assert len(reloaded.bundle.grid) == 4
    assert prepared_fingerprint(reloaded) == fp_orig
