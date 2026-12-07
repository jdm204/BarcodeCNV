"""Unlabelled collection is an independent measurement and persistence boundary."""

import shutil
import sys
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
from _helpers import preprocessing_fixtures as fixtures
from scipy.sparse import csc_matrix, hstack

from barcodecnv import api
from barcodecnv.cells.cell_evidence import PreparedCellEvidence
from barcodecnv.cli import main
from barcodecnv.io.expression import ExpressionInput
from barcodecnv.prep.measured_alleles import MeasuredAlleles


def expression():
    return ExpressionInput(
        csc_matrix([[2, 4], [1, 0]]), ("g1", "g2"), ("c1", "c2"), np.array([10, 12])
    )


@pytest.mark.parametrize("persistent", [False, True])
def test_counts_without_lineages_resources_or_reference(
    tmp_path, monkeypatch, persistent
):
    from barcodecnv.cells import cell_evidence

    def forbidden(*args, **kwargs):
        pytest.fail("counts-only collection must not request external resources")

    monkeypatch.setattr(cell_evidence, "discover_config", forbidden)
    result = api.collect_cell_evidence(
        expression(), cells=["c2", "c1"], out=tmp_path / "work" if persistent else None
    )
    assert result.kind == "counts"
    assert result.cell_ids == ("c2", "c1")
    assert result.expression.barcode_labels is None
    assert result.expression.libraries.tolist() == [12, 10]
    assert result.cell_qc().retained_gene_counts.tolist() == [4, 3]
    assert result.output_directory == (tmp_path / "work" if persistent else None)
    assert Path(result.provenance["workspace"]["path"]).exists() == persistent
    assert result.provenance["workspace"]["retained"] == persistent
    saved = result.save(tmp_path / "export")
    loaded = PreparedCellEvidence.load(saved)
    assert loaded.provenance == result.provenance
    assert loaded.cell_ids == result.cell_ids
    assert (loaded.expression.counts != result.expression.counts).nnz == 0
    assert not loaded.expression.counts.data.flags.writeable
    with pytest.raises(FileExistsError):
        result.write(saved / "cell_evidence.h5")
    with pytest.raises(ValueError, match="schema"):
        api.load_prepared(saved / "cell_evidence.h5")
    with h5py.File(saved / "cell_evidence.h5", "a") as f:
        f["expression/libraries"][0] += 1
    with pytest.raises(ValueError, match="integrity"):
        PreparedCellEvidence.load(saved)


@pytest.mark.parametrize("phase", [False, True])
def test_measured_and_frozen_phase_identity_joins(tmp_path, phase):
    source, phased = fixtures(tmp_path)
    result = api.collect_cell_evidence(
        expression(),
        cellsnp_dir=source,
        phased_vcf=phased if phase else None,
        out=tmp_path / "work",
    )
    assert result.kind == "dual"
    assert result.measured_alleles.cell_ids == ("c1", "c2")
    np.testing.assert_array_equal(
        result.measured_alleles.alt.toarray(), [[3, 1], [2, 5], [2, 2]]
    )
    assert len(result.measured_alleles.records) == 3
    assert (result.allele_derivation is not None) == phase
    assert result.provenance["counting_settings"] is None
    if phase:
        assert result.allele_derivation.source_rows.tolist() == [0, 1]
        assert result.allele_derivation.h1_is_alt.tolist() == [False, True]
        assert result.cell_qc().derived_observed_sites.tolist() == [2, 2]
    restored = PreparedCellEvidence.load(tmp_path / "work")
    assert restored.measured_alleles.records == result.measured_alleles.records
    assert restored.provenance == result.provenance
    assert restored.cell_qc().equals(result.cell_qc())


def test_zero_allele_cell_is_retained(tmp_path):
    source, phase = fixtures(tmp_path)
    measured = MeasuredAlleles.from_cellsnp(source, cell_ids=["c1", "c2"])
    measured = replace(
        measured,
        cell_ids=("c1", "c2", "empty"),
        ref=hstack([measured.ref, csc_matrix((3, 1))]),
        alt=hstack([measured.alt, csc_matrix((3, 1))]),
    )
    source = measured.write_cellsnp(tmp_path / "three-cells")
    e = ExpressionInput(
        csc_matrix([[1, 2, 3]]), ("g",), measured.cell_ids, np.array([1, 2, 3])
    )
    result = api.collect_cell_evidence(e, cellsnp_dir=source, phased_vcf=phase)
    assert result.cell_ids == measured.cell_ids
    assert result.cell_qc().measured_ref_alt_counts.iloc[-1] == 0
    assert result.cell_qc().derived_ref_alt_counts.iloc[-1] == 0


def test_empty_observed_phase_intersection_remains_a_measurement(tmp_path):
    source, phase = fixtures(tmp_path)
    measured = MeasuredAlleles.from_cellsnp(source, cell_ids=["c1", "c2"])
    measured = replace(measured, ref=measured.ref * 0, alt=measured.alt * 0)
    # The CN preparation path remains strict; collection can represent no data.
    with pytest.raises(ValueError, match="no phased alleles"):
        measured.derive(phase)
    source = measured.write_cellsnp(tmp_path / "zero-counts")
    result = api.collect_cell_evidence(
        expression(), cellsnp_dir=source, phased_vcf=phase, out=tmp_path / "work"
    )
    assert result.cell_qc().derived_observed_sites.tolist() == [0, 0]
    assert len(result.allele_derivation.source_rows) == 0
    loaded = PreparedCellEvidence.load(tmp_path / "work")
    assert loaded.cell_ids == ("c1", "c2")
    assert loaded.cell_qc().equals(result.cell_qc())


@pytest.mark.parametrize("cells", [["missing"], ["c1", "c1"], [], [""]])
def test_cell_selection_fails_before_creating_run(tmp_path, cells):
    with pytest.raises(ValueError, match="cells"):
        api.collect_cell_evidence(expression(), cells=cells, out=tmp_path / "work")
    assert not (tmp_path / "work").exists()


def test_imported_count_set_must_match(tmp_path):
    source, _ = fixtures(tmp_path)
    with pytest.raises(ValueError, match="sample IDs"):
        api.collect_cell_evidence(expression(), cells=["c1"], cellsnp_dir=source)


def test_resume_recovers_counting_after_publication_failure(tmp_path, monkeypatch):
    from barcodecnv.cells import cell_evidence

    source, phase = fixtures(tmp_path)
    bam = tmp_path / "sample.bam"
    bam.write_bytes(b"alignment")
    Path(str(bam) + ".bai").write_bytes(b"index")
    resources = api.Resources.from_paths(
        genes=None,
        snp_vcf=source / "cellSNP.base.vcf.gz",
        tools={k: sys.executable for k in ("bcftools", "cellsnp-lite", "samtools")},
    )
    calls = []

    def command(self, name, *args):
        args = list(map(str, args))
        calls.append(name)
        if name == "bcftools":
            shutil.copyfile(source / "cellSNP.base.vcf.gz", args[args.index("-o") + 1])
        else:
            assert args[args.index("--cellTAG") + 1] == "XC"
            assert args[args.index("--UMItag") + 1] == "XM"
            assert args[args.index("--minMAPQ") + 1] == "25"
            assert "--countORPHAN" in args
            assert Path(args[args.index("-b") + 1]).read_text() == "c1\nc2\n"
            shutil.copytree(source, args[args.index("-O") + 1], dirs_exist_ok=True)

    from barcodecnv.prep import read_patterns

    monkeypatch.setattr(cell_evidence.Commands, "__call__", command)
    monkeypatch.setattr(
        read_patterns,
        "collect_counted_patterns",
        lambda *a, **k: calls.append("samtools"),
    )
    real_write = PreparedCellEvidence.write

    def fail(*args, **kwargs):
        raise RuntimeError("injected publication failure")

    monkeypatch.setattr(PreparedCellEvidence, "write", fail)
    kwargs = dict(
        bam=bam,
        resources=resources,
        phased_vcf=phase,
        out=tmp_path / "work",
        options=api.CellEvidenceOptions(
            chromosomes="1",
            cell_tag="XC",
            umi_tag="XM",
            cellsnp_min_mapq=25,
            cellsnp_count_orphan=True,
        ),
    )
    with pytest.raises(RuntimeError, match="injected"):
        api.collect_cell_evidence(expression(), **kwargs)
    assert not (tmp_path / "work/cell_evidence.h5").exists()
    monkeypatch.setattr(PreparedCellEvidence, "write", real_write)
    recovered = api.collect_cell_evidence(expression(), **kwargs, resume=True)
    assert calls == ["bcftools", "cellsnp-lite", "samtools"]
    assert recovered.provenance["checkpoints"] == [
        {"stage": "counting", "action": "reused"}
    ]
    again = api.collect_cell_evidence(expression(), **kwargs, resume=True)
    assert again.provenance == recovered.provenance
    before = (tmp_path / "work/collection.json").read_bytes()
    with pytest.raises(ValueError, match="changed"):
        api.collect_cell_evidence(
            replace(expression(), libraries=np.array([11, 12])), **kwargs, resume=True
        )
    assert (tmp_path / "work/collection.json").read_bytes() == before
    # Corrupted completed artifacts cannot be silently reused.
    with h5py.File(tmp_path / "work/cell_evidence.h5", "a") as f:
        f["expression/libraries"][0] += 1
    with pytest.raises(ValueError, match="integrity"):
        api.collect_cell_evidence(expression(), **kwargs, resume=True)


def test_cli_counts_and_dual_without_lineage_labels(tmp_path):
    import anndata

    source, phase = fixtures(tmp_path)
    adata = anndata.AnnData(expression().counts.T.copy())
    adata.obs_names = expression().cells
    adata.var_names = expression().genes
    path = tmp_path / "counts.h5ad"
    adata.write(path)
    common = ["collect-cells", "--anndata", str(path)]
    assert main([*common, "--out", str(tmp_path / "counts")]) == 0
    assert (
        PreparedCellEvidence.load(tmp_path / "counts").expression.barcode_labels is None
    )
    assert (
        main(
            [
                *common,
                "--evidence",
                "dual",
                "--cellsnp-dir",
                str(source),
                "--phased-vcf",
                str(phase),
                "--out",
                str(tmp_path / "dual"),
            ]
        )
        == 0
    )
    assert PreparedCellEvidence.load(tmp_path / "dual").allele_derivation is not None
    assert main([*common, "--evidence", "dual", "--out", str(tmp_path / "bad")]) == 1
    assert not (tmp_path / "bad").exists()
    assert main(["collect-cells", "--out", str(tmp_path / "missing")]) == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"threads": 0},
        {"threads": True},
        {"chromosomes": "1,1"},
        {"cell_tag": "invalid"},
        {"cellsnp_min_count": -1},
    ],
)
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        api.CellEvidenceOptions(**kwargs)


def test_no_phasing_without_measurements(tmp_path):
    _, phase = fixtures(tmp_path)
    with pytest.raises(ValueError, match="requires"):
        api.collect_cell_evidence(expression(), phased_vcf=phase)
    with pytest.raises(ValueError, match="resume"):
        api.collect_cell_evidence(expression(), resume=True)


def test_collect_cell_evidence_out_none_skips_h5_and_duplicate_vcf_parse(
    tmp_path, monkeypatch
):
    """collect_cell_evidence(out=None) skips temp HDF5 write and parses phased_vcf once."""
    from scipy.sparse import csc_matrix

    from barcodecnv.cells import cell_evidence as ce
    from barcodecnv.io.expression import ExpressionInput

    expr = ExpressionInput(
        csc_matrix(np.array([[10, 12], [20, 18]], dtype=np.int64)),
        ("G1", "G2"),
        ("c1", "c2"),
        np.array([30.0, 30.0]),
    )
    monkeypatch.setattr(
        ce.PreparedCellEvidence,
        "write",
        lambda *a, **k: pytest.fail("out=None must not serialize temp HDF5"),
    )
    res_expr = ce.collect_cell_evidence(expr, out=None)
    assert res_expr.kind == "counts"
    assert res_expr.output_directory is None
    assert res_expr.provenance["workspace"]["retained"] is False

    # Dual mode with cellsnp_dir + phased_vcf: phased_sites called only once, no HDF5 write
    vcf = tmp_path / "phased.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS\n"
        "chr1\t12000\t.\tA\tG\t.\tPASS\t.\tGT\t0|1\n"
    )
    cellsnp = tmp_path / "cellsnp"
    cellsnp.mkdir()
    import gzip

    (cellsnp / "cellSNP.samples.tsv").write_text("c1\nc2\n")
    with gzip.open(cellsnp / "cellSNP.base.vcf.gz", "wt") as handle:
        handle.write(
            "##fileformat=VCFv4.2\n"
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\n"
            "chr1\t12000\t.\tA\tG\t.\tPASS\tAD=1;DP=2;OTH=0\t.\n"
        )
    from scipy.io import mmwrite

    mmwrite(cellsnp / "cellSNP.tag.AD.mtx", csc_matrix(np.array([[1, 0]])))
    mmwrite(cellsnp / "cellSNP.tag.DP.mtx", csc_matrix(np.array([[2, 2]])))
    mmwrite(cellsnp / "cellSNP.tag.OTH.mtx", csc_matrix(np.array([[0, 0]])))

    vcf_parse_calls = 0
    orig_phased_sites = ce.phased_sites

    def spy_phased_sites(path):
        nonlocal vcf_parse_calls
        vcf_parse_calls += 1
        return orig_phased_sites(path)

    monkeypatch.setattr(ce, "phased_sites", spy_phased_sites)
    res_dual = ce.collect_cell_evidence(
        expr,
        cellsnp_dir=cellsnp,
        phased_vcf=vcf,
        options=ce.CellEvidenceOptions(chromosomes=("chr1",)),
        out=None,
    )
    assert res_dual.kind == "dual"
    assert res_dual.output_directory is None
    assert vcf_parse_calls == 1
