"""Shared pytest fixtures for integration and CLI tests."""

import gzip
import urllib.request

import numpy as np
import pandas as pd
import pytest
from _helpers import example_bundle
from scipy.io import mmwrite
from scipy.sparse import csc_matrix, vstack


@pytest.fixture(autouse=True)
def _isolate_resource_cache(tmp_path, monkeypatch):
    """Isolate tests from user resource caches and block live network fetches."""
    monkeypatch.setenv(
        "BARCODECNV_RESOURCE_DIR", str(tmp_path / "_isolated_resource_cache")
    )

    def _forbid_network(url, *args, **kwargs):
        raise AssertionError(f"Tests must not perform live network requests ({url!r})")

    monkeypatch.setattr(urllib.request, "urlopen", _forbid_network)


@pytest.fixture
def raw_inputs(tmp_path):
    """10x counts with unselected RNA, annotations and phased per-cell SNPs."""
    data = example_bundle()
    source = tmp_path / "10x"
    source.mkdir()
    unused = data.libraries - np.asarray(data.expression.sum(axis=0)).ravel()
    raw = vstack([data.expression, csc_matrix(unused[None, :])], format="csc")
    mmwrite(source / "matrix.mtx", raw)
    genes = [*data.gene_ids, "unannotated"]
    pd.DataFrame({0: genes, 1: genes, 2: ["Gene Expression"] * len(genes)}).to_csv(
        source / "features.tsv", sep="\t", header=False, index=False
    )
    (source / "barcodes.tsv").write_text("\n".join(data.cell_ids) + "\n")
    pd.DataFrame(dict(cell=data.cell_ids, barcode=data.barcode_labels)).to_csv(
        tmp_path / "cells.tsv", sep="\t", index=False
    )
    pd.DataFrame(
        dict(gene=data.gene_ids, chromosome=data.grid.chrom, position=data.grid.start)
    ).to_csv(tmp_path / "genes.tsv", sep="\t", index=False)
    pd.DataFrame(dict(gene=data.gene_ids, fraction=data.reference_fractions)).to_csv(
        tmp_path / "reference.tsv", sep="\t", index=False
    )
    # Explicit per-locus genetic positions exercise allele loading without a map.
    rows = [
        dict(cell=cell, chromosome=c, position=1_500_000, h1=5, h2=5, genetic_cm=0.1)
        for cell in data.cell_ids
        for c in ("chr1", "chr2", "chr3")
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "alleles.tsv", sep="\t", index=False)
    return [
        "--matrix",
        str(source),
        "--lineage-barcodes",
        str(tmp_path / "cells.tsv"),
        "--genes",
        str(tmp_path / "genes.tsv"),
        "--reference",
        str(tmp_path / "reference.tsv"),
        "--alleles",
        str(tmp_path / "alleles.tsv"),
    ]


@pytest.fixture
def preprocessing_inputs(tmp_path, raw_inputs):
    """Real adapters with supplied cellSNP/phase outputs; no external tools needed."""
    outs = tmp_path / "outs"
    outs.mkdir()
    (outs / "filtered_feature_bc_matrix").symlink_to(
        tmp_path / "10x", target_is_directory=True
    )
    cellsnp = tmp_path / "cellsnp"
    cellsnp.mkdir()
    data = example_bundle()
    (cellsnp / "cellSNP.samples.tsv").write_text("\n".join(data.cell_ids) + "\n")
    mmwrite(
        cellsnp / "cellSNP.tag.AD.mtx", csc_matrix(np.full((3, len(data.cell_ids)), 5))
    )
    mmwrite(
        cellsnp / "cellSNP.tag.DP.mtx", csc_matrix(np.full((3, len(data.cell_ids)), 10))
    )
    phased = tmp_path / "phased.vcf.gz"
    with (
        gzip.open(cellsnp / "cellSNP.base.vcf.gz", "wt") as a,
        gzip.open(phased, "wt") as b,
    ):
        for chrom in ("chr1", "chr2", "chr3"):
            prefix = f"{chrom}\t1500000\t.\tA\tG\t.\tPASS\t"
            a.write(prefix + "AD=800;DP=1600;OTH=0\n")
            b.write(prefix + ".\tGT\t0|1\n")
    maps = tmp_path / "maps"
    maps.mkdir()
    for chrom in ("chr1", "chr2", "chr3"):
        (maps / f"{chrom}.map").write_text(
            f"{chrom} a 0 500000\n{chrom} b 0.2 2500000\n"
        )
    return [
        "--outs",
        str(outs),
        "--lineage-barcodes",
        str(tmp_path / "cells.tsv"),
        "--reference",
        str(tmp_path / "reference.tsv"),
        "--genes",
        str(tmp_path / "genes.tsv"),
        "--genetic-map",
        str(maps),
        "--chromosomes",
        "1,2,3",
        "--cellsnp-dir",
        str(cellsnp),
        "--phased-vcf",
        str(phased),
    ]
