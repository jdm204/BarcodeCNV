"""Unlabelled collection is an independent measurement and persistence boundary."""

import shutil
import sys
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
from _helpers import preprocessing_fixtures as fixtures
from scipy.sparse import csc_matrix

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


def bam_inputs(root):
    return dict(
        bam=root / "cached.bam",
        resources=api.Resources.from_paths(genes=None, snp_vcf=root / "panel.vcf.gz"),
        options=api.CellEvidenceOptions(chromosomes="1"),
    )


@pytest.mark.parametrize("phase", [False, True])
def test_measured_and_frozen_phase_identity_joins(tmp_path, phase):
    source, phased = fixtures(tmp_path)
    result = api.collect_cell_evidence(
        expression(),
        **bam_inputs(tmp_path),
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
    assert result.provenance["counting_settings"] is not None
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
    cells = ("c1", "c2", "empty")
    e = ExpressionInput(csc_matrix([[1, 2, 3]]), ("g",), cells, np.array([1, 2, 3]))
    result = api.collect_cell_evidence(e, **bam_inputs(tmp_path), phased_vcf=phase)
    assert result.cell_ids == cells
    assert result.cell_qc().measured_ref_alt_counts.iloc[-1] == 0
    assert result.cell_qc().derived_ref_alt_counts.iloc[-1] == 0


def test_empty_observed_phase_intersection_remains_a_measurement(tmp_path):
    source, phase = fixtures(tmp_path)
    from _helpers import write_vcf

    write_vcf(phase, ["chr1\t600\t.\tA\tG\t.\tPASS\t.\tGT\t0|1"], True)
    with pytest.raises(ValueError, match="no phased alleles"):
        MeasuredAlleles.from_native(source).derive(phase)
    result = api.collect_cell_evidence(
        expression(), **bam_inputs(tmp_path), phased_vcf=phase, out=tmp_path / "work"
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


def test_legacy_count_option_is_removed(tmp_path):
    with pytest.raises(TypeError, match="cellsnp_dir"):
        api.collect_cell_evidence(expression(), cellsnp_dir=tmp_path)
    with pytest.raises(TypeError, match="cellsnp_dir"):
        api.preprocess(expression(), cellsnp_dir=tmp_path)


def test_resume_recovers_counting_after_publication_failure(tmp_path, monkeypatch):
    from barcodecnv.cells import cell_evidence

    source, phase = fixtures(tmp_path)
    bam = tmp_path / "sample.bam"
    bam.write_bytes(b"alignment")
    Path(str(bam) + ".bai").write_bytes(b"index")
    resources = api.Resources.from_paths(
        genes=None,
        snp_vcf=tmp_path / "panel.vcf.gz",
        tools={"bcnv-allele-counter": sys.executable},
    )
    calls = []

    def command(self, name, *args):
        calls.append(name)
        assert name == "bcnv-allele-counter"
        assert args[0] == bam
        assert args[1].read_text() == "c1\nc2\n"
        assert args[2] == resources.snp_vcf
        assert args[4:] == (3, "chr1", "XC", "XM", 25, 16, 3)
        shutil.copytree(source, args[3])

    monkeypatch.setattr(cell_evidence.Commands, "__call__", command)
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
            threads=3,
            cell_tag="XC",
            umi_tag="XM",
            min_mapq=25,
            min_read_length=16,
            min_site_umis=3,
        ),
    )
    with pytest.raises(RuntimeError, match="injected"):
        api.collect_cell_evidence(expression(), **kwargs)
    assert not (tmp_path / "work/cell_evidence.h5").exists()
    monkeypatch.setattr(PreparedCellEvidence, "write", real_write)
    recovered = api.collect_cell_evidence(expression(), **kwargs, resume=True)
    assert calls == ["bcnv-allele-counter"]
    assert recovered.provenance["counting_source"] == "bcnv-allele-counter"
    assert recovered.provenance["counting_settings"]["min_site_umis"] == 3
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
    config = tmp_path / "config.json"
    config.write_text('{"genome":"hg38","resources":{"snp_vcf":"panel.vcf.gz"}}')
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
                "--bam",
                str(tmp_path / "cached.bam"),
                "--chromosomes",
                "1",
                "--config",
                str(config),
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
        {"min_site_umis": -1},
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

    _, vcf = fixtures(tmp_path)
    vcf_parse_calls = 0
    orig_phased_sites = ce.phased_sites

    def spy_phased_sites(path):
        nonlocal vcf_parse_calls
        vcf_parse_calls += 1
        return orig_phased_sites(path)

    monkeypatch.setattr(ce, "phased_sites", spy_phased_sites)
    res_dual = ce.collect_cell_evidence(
        expr,
        **bam_inputs(tmp_path),
        phased_vcf=vcf,
        out=None,
    )
    assert res_dual.kind == "dual"
    assert res_dual.output_directory is None
    assert vcf_parse_calls == 1


def test_native_count_failure_and_resume_validate_counter_and_panel_index(tmp_path):
    from barcodecnv.prep.tools import CommandError

    bam = tmp_path / "reads.bam"
    bam.touch()
    Path(str(bam) + ".bai").touch()
    panel = tmp_path / "sites.vcf.gz"
    panel.touch()
    index = Path(str(panel) + ".tbi")
    index.write_bytes(b"original")
    counter = tmp_path / "counter"
    counter.write_text("#!/bin/sh\nexit 42\n")
    counter.chmod(0o755)
    out = tmp_path / "work"
    resources = api.Resources.from_paths(
        snp_vcf=panel, tools={"bcnv-allele-counter": str(counter)}
    )
    kwargs = dict(bam=bam, resources=resources, out=out)
    with pytest.raises(CommandError, match="bcnv-allele-counter failed") as exc:
        api.collect_cell_evidence(expression(), **kwargs)
    assert "Exit status: 42" in exc.value.log.read_text()
    assert not (out / "checkpoints/counting").exists()
    assert not (out / "cell_evidence.h5").exists()
    index.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        api.collect_cell_evidence(expression(), **kwargs, resume=True)
    index.write_bytes(b"original")
    counter.write_text("#!/bin/sh\nexit 43\n")
    with pytest.raises(ValueError, match="changed"):
        api.collect_cell_evidence(expression(), **kwargs, resume=True)


@pytest.mark.skipif(
    not (shutil.which("samtools") and shutil.which("bcftools")),
    reason="BAM and BGZF fixture creation requires samtools and bcftools",
)
def test_native_counter_bam_to_evidence(tmp_path):
    import subprocess

    from barcodecnv.prep.allele_counting import resolve_counter

    try:
        resolve_counter({}, "hg38")
    except ValueError:
        pytest.skip("build bcnv-allele-counter to exercise live counting")

    bam = tmp_path / "input.bam"
    panel = tmp_path / "custom.vcf.gz"
    header = "@HD\tVN:1.6\tSO:coordinate\n@SQ\tSN:19\tLN:58617616\n"

    def read(umi, base, *, cell="c1", flag=0, mapq=30, cigar="20M", pos=100):
        return (
            f"r{umi}\t{flag}\t19\t{pos}\t{mapq}\t{cigar}\t*\t0\t0\t"
            f"{base * 20}\t{'I' * 20}\tXC:Z:{cell}\tXM:Z:{umi}\n"
        )

    sam = (
        header
        + read("A", "G", flag=1024)
        + read("A", "A")
        + read("A", "A", cell="c2")
        + read("C", "C")
        + read("D", "G", mapq=29)
        + read("E", "G", flag=1)
        + read("F", "G", cigar="19M1S")
        + read("G", "G", pos=200)
        + read("H", "A", pos=200)
    )
    subprocess.run(
        ["samtools", "view", "-bo", bam, "-"], input=sam, text=True, check=True
    )
    subprocess.run(["samtools", "index", bam], check=True)
    vcf = (
        "##fileformat=VCFv4.2\n##contig=<ID=chr19,length=58617616>\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr19\t110\t.\tA\tG\t.\t.\t.\nchr19\t210\t.\tA\tG\t.\t.\t.\n"
    )
    subprocess.run(
        ["bcftools", "view", "-Oz", "-o", panel, "-"], input=vcf, text=True, check=True
    )
    result = api.collect_cell_evidence(
        expression(),
        bam=bam,
        out=tmp_path / "work",
        resources=api.Resources.from_paths(snp_vcf=panel),
        options=api.CellEvidenceOptions(
            chromosomes="19",
            threads=2,
            cell_tag="XC",
            umi_tag="XM",
            min_mapq=30,
            min_read_length=20,
            min_site_umis=3,
        ),
    )
    measured = result.measured_alleles
    assert [r[1] for r in measured.records] == ["110"]
    np.testing.assert_array_equal(measured.alt.toarray(), [[1, 0]])
    np.testing.assert_array_equal(measured.ref.toarray(), [[0, 1]])
    np.testing.assert_array_equal(measured.other.toarray(), [[1, 0]])
    # The soft-clipped read has sufficient query length for physical evidence.
    assert [(r[1], r[2]) for r in measured.iter_read_patterns()] == [
        ("c1", "A"),
        ("c1", "F"),
        ("c2", "A"),
    ]
    assert not Path(str(panel) + ".tbi").exists()
    directory = tmp_path / "work/checkpoints/counting/counts"
    assert {f.name for f in directory.iterdir()} == {
        "sites.vcf.gz",
        "counts.bin.gz",
        "patterns.bin.gz",
    }
    reordered = MeasuredAlleles.from_native(directory, cell_ids=["c2", "c1"])
    np.testing.assert_array_equal(reordered.alt.toarray(), [[0, 1]])
    np.testing.assert_array_equal(reordered.ref.toarray(), [[1, 0]])
    expected = list(measured.iter_read_patterns())
    loaded = PreparedCellEvidence.load(tmp_path / "work").measured_alleles
    assert list(loaded.iter_read_patterns()) == expected
    assert list(reordered.iter_read_patterns()) == expected
    with pytest.raises(ValueError, match="selected cells"):
        MeasuredAlleles.from_native(directory, cell_ids=["c2", "unknown"])
    from barcodecnv.prep.measured_alleles import DerivedAlleles
    from barcodecnv.prep.molecule_counting import collapse_molecule_counts

    derived = DerivedAlleles([0], [True], [1.0], ("known",))
    for mask in (None, [False]):
        left = collapse_molecule_counts(measured, derived, keep_loci=mask)
        right = collapse_molecule_counts(loaded, derived, keep_loci=mask)
        assert (left[0] != right[0]).nnz == (left[1] != right[1]).nnz == 0
        assert left[2:] == right[2:]
        assert left[3]["totals"]["catalogue_entries"] == 3
    # A header-only stream is incomplete even if the gzip checksum is valid.
    import gzip

    with gzip.open(directory / "patterns.bin.gz") as stream:
        header = stream.readline()
    with pytest.raises(ValueError, match="missing native pattern blocks"):
        list(
            replace(measured, read_patterns=gzip.compress(header)).iter_read_patterns()
        )
