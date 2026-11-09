"""Exercise real h5ad files through CLI selection, preparation and analysis."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from test_anndata import fixture_anndata, subset_cellsnp
from test_cli import example_bundle
from test_cli import preprocessing_inputs as preprocessing_inputs
from test_cli import raw_inputs as raw_inputs
from test_reference import write_panel

from barcodecnv.bundle import read_bundle
from barcodecnv.cli import main


@pytest.fixture
def h5ad(tmp_path, raw_inputs):
    data = fixture_anndata()
    data.obs["LB"] = pd.Categorical(example_bundle().barcode_labels)
    data.var["gene_ids"] = data.var_names
    data.var_names = [f"symbol{i}" for i in range(data.n_vars)]
    data.raw = data.copy()
    data.layers["counts"] = data.X.copy()
    data.X = np.log1p(data.X.toarray())
    path = tmp_path / "sample.h5ad"
    data.write_h5ad(path)
    return data, path


def expression_flags(path, labels="LB"):
    return [
        "--anndata",
        str(path),
        "--lineage-barcodes",
        str(labels),
        "--gene-id-key",
        "gene_ids",
        "--library-size-key",
        "total_counts",
    ]


@pytest.mark.parametrize("raw", [False, True])
def test_filtered_h5ad_preserves_axes_counts_and_exposure(tmp_path, h5ad, raw):
    data, path = h5ad
    selected = [42, 2, 87]
    data[selected, [4, 1, 50]].copy().write_h5ad(path)
    before = hashlib.sha256(path.read_bytes()).digest()
    out = tmp_path / "prepared"
    selector = ["--use-raw"] if raw else ["--layer", "counts"]
    assert (
        main(
            [
                "prepare",
                *expression_flags(path),
                *selector,
                "--genes",
                str(tmp_path / "genes.tsv"),
                "--reference",
                str(tmp_path / "reference.tsv"),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    bundle = read_bundle(out / "prepared.h5")
    genes = list(range(60)) if raw else [1, 4, 50]
    assert bundle.cell_ids == tuple(data.obs_names[selected])
    assert bundle.barcode_labels == ("02", "00", "04")
    assert bundle.gene_ids == tuple(f"g{i}" for i in genes)
    np.testing.assert_array_equal(
        bundle.expression.toarray(),
        data.layers["counts"][selected][:, genes].toarray().T,
    )
    np.testing.assert_array_equal(bundle.libraries, [10000] * 3)
    meta = json.loads((out / "preprocessing.json").read_text())["inputs"]["expression"]
    assert meta["path"] == str(path.resolve())
    assert meta["source"] == ("raw.X" if raw else "layers['counts']")
    assert hashlib.sha256(path.read_bytes()).digest() == before


@pytest.mark.parametrize("command", ["run", "infer", "signal", "fit-reference"])
def test_h5ad_analysis_commands(tmp_path, h5ad, command):
    _, path = h5ad
    out = tmp_path / command
    flags = [
        *expression_flags(path),
        "--layer",
        "counts",
        "--genes",
        str(tmp_path / "genes.tsv"),
    ]
    if command == "fit-reference":
        panel = tmp_path / "panel"
        write_panel(
            panel,
            [*example_bundle().gene_ids, "other"],
            np.tile([*([0.002] * 60), 0.88], (2, 1)).T,
        )
        flags += ["--reference-panel", str(panel)]
    else:
        flags += ["--reference", str(tmp_path / "reference.tsv")]
        if command == "signal":
            flags += ["--permutations", "19"]
        else:
            flags += ["--bootstraps", "20", "--extension-bootstraps", "16"]
    assert main([command, *flags, "--out", str(out)]) == 0
    if command == "fit-reference":
        assert (out / "fit.json").exists()
    elif command == "signal":
        assert json.loads((out / "signal.json").read_text())["pvalue"] == 0.05
    else:
        result_dir = out / "inference" if command == "run" else out
        metadata = json.loads((result_dir / "grouping.json").read_text())
        assert metadata["method"] == "clone_profile"
        assert metadata["metadata"]["options"]["clone_method"] == "clone_profile"
        groups = pd.read_csv(
            result_dir / "groups.tsv", sep="\t", dtype={"barcode": str}
        )
        assert groups.barcode.tolist() == list(example_bundle().barcodes)
        assert (result_dir / "calls/posterior.npz").exists()


def test_h5ad_dual_preprocessing_with_external_labels(
    tmp_path, h5ad, preprocessing_inputs
):
    data, path = h5ad
    selected = [42, 2, 87]
    data[selected].copy().write_h5ad(path)
    subset_cellsnp(
        tmp_path / "cellsnp", tmp_path / "selected_snps", data.obs_names[selected]
    )
    out = tmp_path / "dual"
    assert (
        main(
            [
                "preprocess",
                "--evidence",
                "dual",
                "--bam",
                str(tmp_path / "sample.bam"),
                *expression_flags(path, tmp_path / "cells.tsv"),
                "--layer",
                "counts",
                "--genes",
                str(tmp_path / "genes.tsv"),
                "--reference",
                str(tmp_path / "reference.tsv"),
                "--genetic-map",
                str(tmp_path / "maps"),
                "--chromosomes",
                "1,2,3",
                "--cellsnp-dir",
                str(tmp_path / "selected_snps"),
                "--phased-vcf",
                str(tmp_path / "phased.vcf.gz"),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    bundle = read_bundle(out / "prepared.h5")
    assert bundle.cell_ids == tuple(data.obs_names[selected])
    assert bundle.barcode_labels == ("02", "00", "04")
    np.testing.assert_array_equal(bundle.h1.toarray(), np.full((3, 3), 5))
    np.testing.assert_array_equal(bundle.libraries, [10000] * 3)


@pytest.mark.parametrize(
    "flags, message",
    [
        ([], "raw nonnegative integer"),
        (
            ["--layer", "counts", "--lineage-barcodes", "missing"],
            "neither an AnnData obs column",
        ),
    ],
)
def test_h5ad_bad_inputs_fail_before_output(tmp_path, h5ad, caplog, flags, message):
    _, path = h5ad
    out = tmp_path / "invalid"
    assert (
        main(
            [
                "prepare",
                *expression_flags(path),
                *flags,
                "--genes",
                str(tmp_path / "genes.tsv"),
                "--out",
                str(out),
            ]
        )
        == 1
    )
    assert message in caplog.text
    assert not out.exists()


@pytest.mark.parametrize(
    "flags",
    [
        ["--anndata", "sample.h5ad", "--matrix", "10x"],
        ["--anndata", "sample.h5ad", "--layer", "counts", "--use-raw"],
        ["prepared.h5", "--layer", "counts"],
        ["--matrix", "10x", "--layer", "counts"],
    ],
)
def test_incompatible_input_flags_rejected(tmp_path, flags):
    out = tmp_path / "invalid"
    with pytest.raises(SystemExit) as error:
        main(["infer", *flags, "--out", str(out)])
    assert error.value.code == 2
    assert not out.exists()
