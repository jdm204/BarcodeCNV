import gzip
import json

import numpy as np
import pandas as pd
import pytest
from _helpers import prepared_args, write_vcf
from _helpers import preprocessing_fixtures as fixtures
from scipy.io import mmwrite
from scipy.sparse import coo_matrix, csc_matrix

import barcodecnv as bcnv
from barcodecnv import api
from barcodecnv.io.bundle import read_bundle
from barcodecnv.prep.preprocessing import main, resolve_resource
from barcodecnv.prep.preprocessing_io import export_alleles, pooled_vcf


def test_pooled_genotypes_preserve_julia_filters(tmp_path):
    source = tmp_path / "base.vcf.gz"
    destination = tmp_path / "pooled.vcf"
    cases = [
        (100, 1, 10, 0),
        (200, 9, 10, 0),
        (300, 10, 10, 0),
        (400, 9, 9, 0),
        (500, 1, 11, 0),
        (600, 5, 10, 1),
        (700, 0, 0, 0),
        (800, 0, 10, 0),
        (900, 0, 9, 0),
        (1000, 0, 10, 1),
    ]
    write_vcf(
        source,
        [f"1\t{p}\t.\tA\tG\t.\tPASS\tAD={a};DP={d};OTH={o}" for p, a, d, o in cases],
    )
    assert pooled_vcf(source, destination, {"chr1"}) == (["chr1"], 4)
    records = [
        line.split("\t")
        for line in destination.read_text().splitlines()
        if not line.startswith("#")
    ]
    assert [(int(r[1]), r[-1]) for r in records] == [
        (100, "0/1:9,1:10"),
        (200, "0/1:1,9:10"),
        (300, "1/1:0,10:10"),
        (800, "0/0:10,0:10"),
    ]


def test_pooled_genotypes_apply_relative_oth_fraction_boundary(tmp_path):
    source = tmp_path / "base.vcf.gz"
    destination = tmp_path / "pooled.vcf"
    cases = [
        (100, 100, 200, 1),  # 1/201 = 0.498% -> kept 0/1
        (200, 0, 198, 2),  # 2/200 = 1.000% -> kept 0/0
        (300, 0, 197, 2),  # 2/199 = 1.005% -> rejected
        (400, 100, 200, 3),  # 3/203 = 1.478% -> rejected
    ]
    write_vcf(
        source,
        [f"1\t{p}\t.\tA\tG\t.\tPASS\tAD={a};DP={d};OTH={o}" for p, a, d, o in cases],
    )
    assert pooled_vcf(source, destination, {"chr1"}) == (["chr1"], 2)
    records = [
        line.split("\t")
        for line in destination.read_text().splitlines()
        if not line.startswith("#")
    ]
    assert [(int(r[1]), r[-1]) for r in records] == [
        (100, "0/1:100,100:200"),
        (200, "0/0:198,0:198"),
    ]


def test_export_preserves_cells_and_haplotype_orientation(tmp_path):
    cs, phased = fixtures(tmp_path)
    out = tmp_path / "alleles.tsv.gz"
    audit = export_alleles(cs, phased, out, ["c1", "c2"], {"chr1"})
    assert audit["phased_count_loci"] == 2
    assert audit["nonzero_cell_locus_pairs"] == 4
    t = pd.read_csv(out, sep="\t").set_index(["position", "cell"])
    assert t.loc[(100, "c2"), ["h1", "h2"]].tolist() == [3, 1]
    assert t.loc[(100, "c1"), ["h1", "h2"]].tolist() == [3, 3]
    assert t.loc[(200, "c2"), ["h1", "h2"]].tolist() == [5, 2]
    assert t.loc[(200, "c1"), ["h1", "h2"]].tolist() == [2, 1]
    # GQ must not be mistaken for phase quality.
    assert "phase_prob" not in t.columns
    assert t.loc[(200, "c2"), "het"] == 0.8
    with pytest.raises(ValueError, match="sample IDs"):
        export_alleles(cs, phased, out, ["c1", "c3"], {"chr1"})
    mmwrite(cs / "cellSNP.tag.AD.mtx", coo_matrix([[5, 3], [5, 2], [2, 2]]))
    with pytest.raises(ValueError, match="AD exceeds DP"):
        export_alleles(cs, phased, out, ["c1", "c2"], {"chr1"})


def duplicate_fixtures(root, reverse=False):
    cs, phased = fixtures(root)
    records = [
        "1\t100\trs1\tA\tG\t.\tPASS\tAD=4;DP=10;OTH=0",
        "1\t200\trs2\tC\tT\t.\tPASS\tAD=7;DP=10;OTH=0",
        "1\t300\trs3\tG\tA\t.\tPASS\tAD=4;DP=10;OTH=0",
        # Non-adjacent duplicate, different rsID and chromosome spelling.
        "chr1\t100\trs4\tA\tG\t.\tPASS\tAD=4;DP=10;OTH=0",
        # A competing allele excludes position 200 even though this record
        # itself fails the pooled homozygote depth filter.
        "1\t200\trs5\tC\tA\t.\tPASS\tAD=2;DP=2;OTH=0",
        "1\t400\trs6\tT\tC\t.\tPASS\tAD=6;DP=10;OTH=0",
    ]
    ad = [[1, 3], [5, 2], [2, 2], [1, 3], [1, 1], [6, 0]]
    dp = [[4, 6], [7, 3], [4, 6], [4, 6], [1, 1], [8, 2]]
    if reverse:
        records.reverse()
        ad.reverse()
        dp.reverse()
    write_vcf(cs / "cellSNP.base.vcf.gz", records)
    mmwrite(cs / "cellSNP.tag.AD.mtx", coo_matrix(ad))
    mmwrite(cs / "cellSNP.tag.DP.mtx", coo_matrix(dp))
    write_vcf(
        phased,
        [
            "chr1\t100\t.\tA\tG\t.\tPASS\t.\tGT\t0|1",
            "chr1\t200\t.\tC\tT\t.\tPASS\t.\tGT\t1|0",
            "chr1\t400\t.\tT\tC\t.\tPASS\t.\tGT\t0|1",
        ],
        True,
    )
    return cs, phased, records, ad


@pytest.mark.parametrize("reverse", [False, True])
def test_duplicate_catalogue_preserves_original_count_rows(tmp_path, reverse, caplog):
    cs, phased, _, _ = duplicate_fixtures(tmp_path, reverse)
    pooled = tmp_path / "pooled.vcf"
    with caplog.at_level("INFO"):
        assert pooled_vcf(cs / "cellSNP.base.vcf.gz", pooled, {"chr1"}) == (["chr1"], 3)
    rows = [
        line.split("\t")
        for line in pooled.read_text().splitlines()
        if not line.startswith("#")
    ]
    assert [(int(row[1]), row[-1]) for row in rows] == [
        (100, "0/1:6,4:10"),
        (300, "0/1:6,4:10"),
        (400, "0/1:4,6:10"),
    ]
    out = tmp_path / "alleles.tsv.gz"
    audit = export_alleles(cs, phased, out, ["c1", "c2"], {"chr1"})
    assert audit["snp_selection"] == dict(
        retained_snp_rows=3,
        duplicate_rows_removed=1,
        ambiguous_positions_removed=1,
        ambiguous_rows_removed=2,
    )
    table = pd.read_csv(out, sep="\t").set_index(["position", "cell"])
    assert table[["h1", "h2"]].sort_index().values.tolist() == [
        [3, 3],
        [3, 1],
        [2, 0],
        [2, 6],
    ]
    assert table.index.tolist().count((100, "c1")) == 1
    assert "removed 1 duplicate records and 2 records at 1 positions" in caplog.text


def test_duplicate_variants_with_conflicting_counts_still_fail(tmp_path):
    cs, phased, records, ad = duplicate_fixtures(tmp_path)
    records[3] = records[3].replace("AD=4", "AD=5")
    write_vcf(cs / "cellSNP.base.vcf.gz", records)
    with pytest.raises(ValueError, match="conflicting pooled counts"):
        pooled_vcf(cs / "cellSNP.base.vcf.gz", tmp_path / "pooled.vcf", {"chr1"})
    # Equal pooled AD totals do not prove equal per-cell observations.
    records[3] = records[3].replace("AD=5", "AD=4")
    write_vcf(cs / "cellSNP.base.vcf.gz", records)
    ad[3] = [3, 1]
    mmwrite(cs / "cellSNP.tag.AD.mtx", coo_matrix(ad))
    with pytest.raises(ValueError, match="conflicting per-cell counts"):
        export_alleles(cs, phased, tmp_path / "alleles.tsv.gz", ["c1", "c2"], {"chr1"})


def test_resource_resolution_does_not_match_chr10_for_chr1(tmp_path):
    (tmp_path / "1kGP_HC_chr10.bref3").touch()
    with pytest.raises(FileNotFoundError):
        resolve_resource(tmp_path, "chr1", "panel")


@pytest.mark.parametrize("duplicate", [False, True])
def test_preprocessed_counts_to_production_bundle(tmp_path, duplicate):
    cs, phased = fixtures(tmp_path)
    if duplicate:
        base = cs / "cellSNP.base.vcf.gz"
        with gzip.open(base, "rt") as handle:
            records = [line.rstrip() for line in handle if not line.startswith("#")]
        write_vcf(base, records + [records[0]])
        mmwrite(cs / "cellSNP.tag.AD.mtx", coo_matrix([[1, 3], [5, 2], [2, 2], [1, 3]]))
        mmwrite(cs / "cellSNP.tag.DP.mtx", coo_matrix([[4, 6], [7, 3], [4, 6], [4, 6]]))
    args = prepared_args(tmp_path, cs, phased)
    assert main(args) == 0
    data = read_bundle(tmp_path / "output/prepared.h5")
    assert data.cell_ids == ("c1", "c2") and data.barcode_labels == ("001", "002")
    np.testing.assert_array_equal(data.h1.toarray(), [[3, 3], [2, 5]])
    np.testing.assert_array_equal(data.h2.toarray(), [[3, 1], [1, 2]])
    np.testing.assert_array_equal(data.libraries, [40, 60])
    np.testing.assert_allclose(data.loci.genetic_cm, [0.099, 0.199])
    manifest = tmp_path / "output/preprocessing.json"
    previous = manifest.read_bytes()
    assert json.loads(previous)["status"] == "complete"
    assert json.loads(previous)["snp_selection"]["duplicate_rows_removed"] == int(
        duplicate
    )
    assert main(args) == 1
    assert manifest.read_bytes() == previous


def test_failed_conversion_cannot_publish_complete_bundle(tmp_path):
    cs, phased = fixtures(tmp_path)
    args = prepared_args(tmp_path, cs, phased)
    mmwrite(cs / "cellSNP.tag.DP.mtx", coo_matrix([[0, 0], [0, 0], [0, 0]]))
    assert main(args) == 1
    assert (
        json.loads((tmp_path / "output/preprocessing.json").read_text())["status"]
        == "failed"
    )
    assert not (tmp_path / "output/prepared.h5").exists()


def test_cli_preprocess_config_discovery_and_precedence(tmp_path, monkeypatch):
    from barcodecnv.cli import main as cli_main
    from barcodecnv.prep.preprocessing import discover_config

    cs, phased = fixtures(tmp_path)
    args = prepared_args(tmp_path, cs, phased)
    resources = {}
    for option, key in [("--genes", "genes"), ("--genetic-map", "genetic_map")]:
        i = args.index(option)
        resources[key] = args[i + 1]
        del args[i : i + 2]
    local = tmp_path / ".preprocessing"
    local.mkdir()
    config = local / "config.json"
    config.write_text(json.dumps(dict(genome="hg38", resources=resources)))
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BARCODECNV_PREPROCESS_CONFIG", raising=False)
    assert discover_config() == config
    assert cli_main(["preprocess", "--evidence", "dual", *args]) == 0
    metadata = json.loads((tmp_path / "output/preprocessing.json").read_text())
    assert metadata["arguments"]["config"] == str(config)
    assert metadata["run_command"][1] == "infer"
    override = tmp_path / "override.json"
    monkeypatch.setenv("BARCODECNV_PREPROCESS_CONFIG", str(override))
    assert discover_config() == override
    assert discover_config(config) == config


@pytest.mark.parametrize("exit_status", [0, 7])
def test_native_commands_and_output_stay_in_logs(tmp_path, capfd, caplog, exit_status):
    import logging
    import shlex
    import sys

    from barcodecnv.prep.preprocessing import Commands

    run = Commands({"helper": sys.executable}, tmp_path)
    script = "import sys; print('native stdout'); print('native stderr', file=sys.stderr); sys.exit(int(sys.argv[1]))"
    with caplog.at_level(logging.INFO):
        if exit_status:
            with pytest.raises(
                RuntimeError, match="helper failed .*exit status 7.*see"
            ) as error:
                run("helper", "-c", script, exit_status)
            assert str(tmp_path / "00-helper.log") in str(error.value)
            assert "native stderr" not in str(error.value)
        else:
            run("helper", "-c", script, exit_status)
    console = capfd.readouterr()
    assert not console.out and not console.err
    assert script not in caplog.text
    log = (tmp_path / "00-helper.log").read_text()
    assert log.startswith("$ " + shlex.join(run.history[0]["argv"]) + "\n")
    assert "native stdout\n" in log and "native stderr\n" in log
    if exit_status:
        assert "Exit status: 7" in log
    # Even a mistakenly reused command runner cannot truncate an earlier log.
    with pytest.raises(FileExistsError):
        Commands({"helper": sys.executable}, tmp_path)("helper", "-c", script, 0)
    assert (tmp_path / "00-helper.log").read_text() == log


@pytest.mark.parametrize(
    "mode, windows",
    [
        ("success", [40]),
        ("empty", [40, 80]),
        ("always_empty", [40, 80, 500]),
        ("single_position", [40, 80]),
        ("single_position_80", [40, 80, 500]),
        ("always_single_position", [40, 80, 500]),
        ("other_error", [40]),
    ],
)
def test_phasing_retry_is_specific_bounded_and_preserves_inputs(
    tmp_path, mode, windows
):
    import sys

    from barcodecnv.prep.preprocessing import Commands, phase_chromosome

    script = """import sys
mode = sys.argv[1]
if mode == 'other_error':
    print('java.lang.OutOfMemoryError: Java heap space')
    sys.exit(1)
if mode == 'always_empty' or (mode == 'empty' and sys.argv[-1] == 'window=40'):
    print('The window ending at chr15:25890161 contains no reference markers')
    sys.exit(1)
if mode == 'always_single_position' or (mode == 'single_position' and sys.argv[-1] == 'window=40') or (mode == 'single_position_80' and sys.argv[-1] in ('window=40', 'window=80')):
    print('java.lang.IllegalArgumentException: Window has only one position: CHROM=chr15 POS=23597474')
    sys.exit(1)
"""
    run = Commands({"java": sys.executable}, tmp_path)
    arguments = ["-c", script, mode, "-Xmx12g", "gt=target.vcf.gz", "ref=panel.bref3"]
    if mode in ("always_empty", "always_single_position", "other_error"):
        with pytest.raises(RuntimeError, match="java failed"):
            phase_chromosome(run, arguments, "chr15")
    else:
        assert phase_chromosome(run, arguments, "chr15") == windows[-1]
    assert [entry["argv"][-1] for entry in run.history] == [
        f"window={w}" for w in windows
    ]
    for entry in run.history:
        assert entry["argv"][1:-1] == arguments


def test_phase_chromosome_concurrent_workers_inspect_own_command_log(tmp_path):
    """Concurrent Beagle workers sharing Commands must never read another worker's log."""
    import sys
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from barcodecnv.prep.preprocessing import Commands, phase_chromosome

    # Thread A (fatal OOM) fails first and waits briefly; Thread B (sparse window)
    # appends a sparse-window log to run.history[-1] before Thread A inspects its error.
    # Without per-call CommandError, Thread A would read Thread B's sparse log and wrongly retry!
    script = """import sys
mode = sys.argv[1]
win = sys.argv[-1]
if mode == 'fatal':
    print('java.lang.OutOfMemoryError: Java heap space')
    sys.exit(1)
if mode == 'sparse' and win == 'window=40':
    print('The window ending at chr15:25890161 contains no reference markers')
    sys.exit(1)
"""
    base_run = Commands({"java": sys.executable}, tmp_path)
    barrier = threading.Barrier(2, timeout=10.0)

    def synced_run(name, *args):
        try:
            return base_run(name, *args)
        except RuntimeError:
            if args[-1] == "window=40":
                barrier.wait()
            raise

    synced_run.history = base_run.history
    synced_run._lock = base_run._lock

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_fatal = pool.submit(
            phase_chromosome, synced_run, ["-c", script, "fatal"], "chr1"
        )
        fut_sparse = pool.submit(
            phase_chromosome, synced_run, ["-c", script, "sparse"], "chr2"
        )
        with pytest.raises(RuntimeError, match="java failed"):
            fut_fatal.result()
        assert fut_sparse.result() == 80

    fatal_calls = [e for e in base_run.history if "fatal" in e["argv"]]
    sparse_calls = [e for e in base_run.history if "sparse" in e["argv"]]
    assert [e["argv"][-1] for e in fatal_calls] == ["window=40"]
    assert [e["argv"][-1] for e in sparse_calls] == ["window=40", "window=80"]


def test_preprocess_partial_cm_fallback_and_clear_error(tmp_path):
    """Regression: partial/blank cM values fall back to resources.genetic_map or fail clearly."""
    from barcodecnv.io.loading import load_cells

    genes = pd.DataFrame(
        {"gene": ["G1"], "chromosome": ["chr12"], "start": [100_000], "end": [120_000]}
    )
    cells_df = pd.DataFrame({"cell": ["C1", "C2"], "barcode": ["B1", "B1"]})
    expr_in = api.ExpressionInput(
        csc_matrix(np.array([[10, 12]], dtype=np.int64)),
        ("G1",),
        ("C1", "C2"),
        np.array([10.0, 12.0], dtype=np.float64),
        barcode_labels=("B1", "B1"),
    )
    alleles_partial = pd.DataFrame(
        {
            "cell": ["C1", "C2"],
            "CHROM": ["chr12", "chr12"],
            "POS": [105_000, 133_204_265],
            "h1": [5, 4],
            "h2": [5, 6],
            "cM": [0.12, np.nan],
        }
    )
    genes_path = tmp_path / "genes.tsv"
    cells_path = tmp_path / "cells.tsv"
    alleles_path = tmp_path / "alleles.tsv"
    genes.to_csv(genes_path, sep="\t", index=False)
    cells_df.to_csv(cells_path, sep="\t", index=False)
    alleles_partial.to_csv(alleles_path, sep="\t", index=False)

    # Without genetic_map: clear ValueError mentioning missing/non-numeric and --genetic-map
    with pytest.raises(ValueError, match="missing/non-numeric.*--genetic-map"):
        load_cells(expr_in, cells_path, genes_path, alleles=alleles_path)

    ref_path = tmp_path / "ref.tsv"
    pd.DataFrame({"gene": ["G1"], "fraction": [1.0]}).to_csv(
        ref_path, sep="\t", index=False
    )
    with pytest.raises(ValueError, match="missing/non-numeric.*--genetic-map"):
        bcnv.preprocess(
            expr_in,
            alleles=alleles_path,
            genes=genes_path,
            reference=ref_path,
            resources=bcnv.Resources.from_paths(genes=genes_path),
        )

    # Via preprocess() with a Resources genetic_map: falls back cleanly instead of crashing
    gmap_dir = tmp_path / "maps"
    gmap_dir.mkdir()
    (gmap_dir / "plink.chr12.GRCh38.map").write_text(
        "12 p0 0.0 1\n12 p1 170.0 140000000\n"
    )
    res_set = bcnv.Resources.from_paths(genes=genes_path, genetic_map=gmap_dir)
    prep = bcnv.preprocess(
        expr_in,
        alleles=alleles_path,
        genes=genes_path,
        reference=ref_path,
        resources=res_set,
    )
    assert prep.kind == "dual"
    assert len(prep.bundle.loci) == 2
    assert np.isfinite(prep.bundle.loci.genetic_cm).all()


def test_preprocess_partial_cm_ignores_excluded_cells(tmp_path):
    """Astra finding: blank cM rows on excluded cells must not crash or override map."""
    genes = pd.DataFrame(
        {"gene": ["G1"], "chromosome": ["chr12"], "start": [100_000], "end": [120_000]}
    )
    expr_in = api.ExpressionInput(
        csc_matrix(np.array([[10, 12]], dtype=np.int64)),
        ("G1",),
        ("C1", "C2"),
        np.array([10.0, 12.0], dtype=np.float64),
        barcode_labels=("B1", "B1"),
    )
    # Participating cells C1, C2 have complete cM (0.12, 1.45); excluded C_OUT has blank cM
    alleles_df = pd.DataFrame(
        {
            "cell": ["C1", "C2", "C_OUT"],
            "CHROM": ["chr12", "chr12", "chr12"],
            "POS": [105_000, 115_000, 133_204_265],
            "h1": [5, 4, 3],
            "h2": [5, 6, 3],
            "cM": [0.12, 1.45, np.nan],
        }
    )
    genes_path = tmp_path / "genes.tsv"
    alleles_path = tmp_path / "alleles.tsv"
    ref_path = tmp_path / "ref.tsv"
    genes.to_csv(genes_path, sep="\t", index=False)
    alleles_df.to_csv(alleles_path, sep="\t", index=False)
    pd.DataFrame({"gene": ["G1"], "fraction": [1.0]}).to_csv(
        ref_path, sep="\t", index=False
    )

    # Without fallback map: succeeds using participating cells' cM values
    prep_no_map = bcnv.preprocess(
        expr_in,
        alleles=alleles_path,
        genes=genes_path,
        reference=ref_path,
        resources=bcnv.Resources.from_paths(genes=genes_path),
    )
    np.testing.assert_allclose(prep_no_map.bundle.loci.genetic_cm, [0.12, 1.45])

    # With a very different fallback map configured: participating cells' cM values are kept!
    gmap_dir = tmp_path / "maps"
    gmap_dir.mkdir()
    (gmap_dir / "plink.chr12.GRCh38.map").write_text(
        "12 p0 50.0 1\n12 p1 170.0 140000000\n"
    )
    prep_with_map = bcnv.preprocess(
        expr_in,
        alleles=alleles_path,
        genes=genes_path,
        reference=ref_path,
        resources=bcnv.Resources.from_paths(genes=genes_path, genetic_map=gmap_dir),
    )
    np.testing.assert_allclose(prep_with_map.bundle.loci.genetic_cm, [0.12, 1.45])


def test_checked_tools_rejects_old_versions_and_parses_java(tmp_path):
    """checked_tools rejects samtools < 1.12, java 8, etc. and accepts >= minimum versions."""
    from barcodecnv.prep import resources as r

    assert r._parse_tool_version("java", 'openjdk version "1.8.0_412"') == (8,)
    assert r._parse_tool_version("java", 'openjdk version "11.0.20" 2023-07-18') == (
        11,
        0,
    )
    assert r._parse_tool_version("java", 'openjdk version "17.0.14"') == (17, 0)
    assert r._parse_tool_version("samtools", "samtools 1.9\nUsing htslib 1.9") == (1, 9)
    assert r._parse_tool_version("samtools", "samtools 1.22.1") == (1, 22, 1)
    assert r._parse_tool_version("cellsnp-lite", "cellsnp-lite v1.2.3") == (1, 2, 3)

    def _make_bins(subdir, banners):
        d = tmp_path / subdir
        d.mkdir()
        out = {}
        for name, banner in banners.items():
            p = d / name
            p.write_text(f"#!/bin/sh\necho '{banner}'\n")
            p.chmod(0o755)
            out[name] = str(p)
        return out

    good = _make_bins(
        "good",
        {
            "cellsnp-lite": "cellsnp-lite 1.2.0",
            "bcftools": "bcftools 1.12",
            "samtools": "samtools 1.12",
            "java": 'openjdk version "11.0.20"',
        },
    )
    assert set(r.checked_tools(good)) == {
        "cellsnp-lite",
        "bcftools",
        "samtools",
        "java",
    }

    old_sam = _make_bins(
        "old_sam",
        {
            "cellsnp-lite": "cellsnp-lite 1.2.3",
            "bcftools": "bcftools 1.22",
            "samtools": "samtools 1.9",
            "java": 'openjdk version "17.0.1"',
        },
    )
    with pytest.raises(
        ValueError, match="samtools version 1.9 is below required >=1.12"
    ):
        r.checked_tools(old_sam)

    old_java = _make_bins(
        "old_java",
        {
            "cellsnp-lite": "cellsnp-lite 1.2.3",
            "bcftools": "bcftools 1.22",
            "samtools": "samtools 1.22",
            "java": 'java version "1.8.0_392"',
        },
    )
    with pytest.raises(ValueError, match="java version 8 is below required >=11"):
        r.checked_tools(old_java)


def test_bam_dual_preprocess_writes_reference_fit(tmp_path, monkeypatch):
    """BAM dual preprocess(..., reference_panel=..., out=...) always writes reference_fit/."""
    from pathlib import Path

    from scipy.sparse import csc_matrix

    from barcodecnv import api
    from barcodecnv.io.expression import ExpressionInput
    from barcodecnv.prep import pipeline as prep_mod
    from barcodecnv.prep.reference import ReferencePanel

    genes = ("G1", "G2", "G3")
    genes_df = pd.DataFrame(
        [
            ("G1", "chr1", 10_000, 15_000),
            ("G2", "chr1", 30_000, 35_000),
            ("G3", "chr2", 10_000, 15_000),
        ],
        columns=["gene", "chromosome", "start", "end"],
    )
    expr = ExpressionInput(
        csc_matrix(np.array([[20, 20], [30, 30], [50, 50]], dtype=np.int64)),
        genes,
        ("c1", "c2"),
        np.array([100.0, 100.0]),
        ("B1", "B2"),
    )
    panel = ReferencePanel(
        id="p-test",
        genome="hg38",
        annotation="test",
        genes=genes,
        profiles=("P0",),
        expression=np.array([[0.2], [0.3], [0.5]], dtype=float),
        metadata=pd.DataFrame(
            [
                dict(
                    id="P0",
                    study="s",
                    donor="d",
                    tissue="t",
                    cell_type="A",
                    cell_state="A",
                    capture="3p",
                    platform="10x",
                    processing="raw",
                    n_cells=50,
                )
            ]
        ),
        provenance={},
    )
    bam = tmp_path / "in.bam"
    bam.write_bytes(b"BAM")
    (tmp_path / "in.bam.bai").write_bytes(b"BAI")
    genes_tsv = tmp_path / "genes.tsv"
    genes_df.to_csv(genes_tsv, sep="\t", index=False)
    maps_dir = tmp_path / "maps"
    maps_dir.mkdir()
    out_dir = tmp_path / "prep_out"

    def fake_preprocess_bam(*args, out=None, prepared_counts=None, **kwargs):
        out_p = Path(out)
        out_p.mkdir(parents=True, exist_ok=True)
        return prep_mod.BamPreparation(
            bundle=prepared_counts.bundle,
            reference_fit=prepared_counts.reference_fit,
            provenance={"status": "native_complete"},
            output_directory=out_p,
            measured_alleles=None,
            allele_derivation=None,
        )

    monkeypatch.setattr(
        api.ResourceStore,
        "ensure",
        lambda *a, **k: pytest.fail("must not provision resources"),
    )
    monkeypatch.setattr(prep_mod, "preprocess_bam", fake_preprocess_bam)
    res = api.preprocess(
        api.DualEvidence(api.CountsEvidence(expr), api.BamSource(bam)),
        genes=genes_df,
        resources=api.Resources.from_paths(genes=genes_tsv, genetic_map=maps_dir),
        reference_panel=panel,
        out=out_dir,
        options=api.PreprocessingOptions(
            reference_method="global",
            reference_min_cpm=0.0,
            collapse_paralogs=False,
            mask_paralog_snps=False,
        ),
    )
    assert res.reference_fit is not None
    assert (out_dir / "reference_fit" / "reference.tsv").is_file()
    assert (out_dir / "reference_fit" / "weights.tsv").is_file()
    assert res.provenance.get("reference_fit") == str(out_dir / "reference_fit")


def test_standalone_preprocess_bam_reference_none_self_and_digest(
    tmp_path, monkeypatch
):
    """preprocess_bam handles reference=None, reference='self', and hashes file references."""
    from pathlib import Path

    from scipy.sparse import csc_matrix

    from barcodecnv.io.expression import ExpressionInput
    from barcodecnv.prep import bam_pipeline as prep_mod

    genes_df = pd.DataFrame(
        [("G1", "chr1", 10_000, 15_000), ("G2", "chr1", 30_000, 35_000)],
        columns=["gene", "chromosome", "start", "end"],
    )
    expr = ExpressionInput(
        csc_matrix(np.array([[20, 20], [30, 30]], dtype=np.int64)),
        ("G1", "G2"),
        ("c1", "c2"),
        np.array([50.0, 50.0]),
        ("B1", "B2"),
    )
    map_file = tmp_path / "chr1.map"
    map_file.write_text("1 . 0.0 1\n1 . 1.0 100000\n")
    vcf = tmp_path / "phased.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS\n"
        "chr1\t12000\t.\tA\tG\t.\tPASS\t.\tGT\t0|1\n"
    )
    cellsnp = tmp_path / "cellsnp"
    cellsnp.mkdir()
    (cellsnp / "cellSNP.samples.tsv").write_text("c1\nc2\n")
    bam = tmp_path / "in.bam"
    bam.write_bytes(b"BAM")

    captured_identities = []
    captured_manifests = []

    class _StopAfterBegin(RuntimeError):
        pass

    orig_begin = prep_mod.Checkpoints.begin

    def spy_begin(self, identity, **kwargs):
        captured_identities.append(identity)
        return orig_begin(self, identity, **kwargs)

    orig_write_json = prep_mod.write_json

    def spy_write_json(path, value):
        if Path(path).name == "preprocessing.json":
            captured_manifests.append(value)
            raise _StopAfterBegin("captured manifest")
        return orig_write_json(path, value)

    monkeypatch.setattr(prep_mod.Checkpoints, "begin", spy_begin)
    monkeypatch.setattr(prep_mod, "write_json", spy_write_json)

    for label, ref_arg in [
        ("none", None),
        ("self", "self"),
    ]:
        with pytest.raises(_StopAfterBegin):
            prep_mod.preprocess_bam(
                expr,
                bam=bam,
                out=tmp_path / f"out_{label}",
                genes=genes_df,
                reference=ref_arg,
                genetic_map=tmp_path,
                chromosomes=("chr1",),
                cellsnp_dir=cellsnp,
                phased_vcf=vcf,
            )

    ref_tsv = tmp_path / "ref.tsv"
    ref_tsv.write_text("gene\tfraction\nG1\t0.4\nG2\t0.6\n")
    with pytest.raises(_StopAfterBegin):
        prep_mod.preprocess_bam(
            expr,
            bam=bam,
            out=tmp_path / "out_file",
            genes=genes_df,
            reference=ref_tsv,
            genetic_map=tmp_path,
            chromosomes=("chr1",),
            cellsnp_dir=cellsnp,
            phased_vcf=vcf,
        )

    assert len(captured_identities) == 3
    assert captured_identities[0]["reference"] is None
    assert captured_identities[1]["reference"]["kind"] == "reference_profile"
    assert "sha256" in captured_identities[2]["reference"]
    assert "reference_panel" not in captured_manifests[0]["inputs"]
    assert captured_manifests[1]["inputs"]["reference"] == {"kind": "self_reference"}
    assert "sha256" in captured_manifests[2]["inputs"]["reference"]


def test_allele_observations_combine_sorts_gene_free_chrom_canonically():
    from barcodecnv.io.bundle import CellBundle
    from barcodecnv.io.data import Grid, Loci
    from barcodecnv.prep.evidence import AlleleObservations

    counts = CellBundle(
        grid=Grid(
            ("chr1", "chr4", "chr6"),
            np.array([10, 10, 10], dtype=np.int64),
            np.array([20, 20, 20], dtype=np.int64),
        ),
        loci=Loci([], [], []),
        gene_ids=("G1", "G4", "G6"),
        gene_markers=np.array([0, 1, 2], dtype=np.int64),
        reference_fractions=np.array([0.3, 0.3, 0.4], dtype=float),
        cell_ids=("c1", "c2"),
        barcode_labels=("B1", "B2"),
        libraries=np.array([100.0, 100.0]),
        expression=csc_matrix(np.ones((3, 2), dtype=np.int64)),
        h1=csc_matrix((0, 2), dtype=np.int64),
        h2=csc_matrix((0, 2), dtype=np.int64),
        het=np.array([], dtype=float),
    )
    alleles = AlleleObservations(
        cell_ids=("c1", "c2"),
        chromosomes=("chr1", "chr5"),
        positions=np.array([15, 50], dtype=np.int64),
        genetic_cm=np.array([0.1, 0.5], dtype=float),
        h1=csc_matrix(np.array([[1, 2], [3, 4]], dtype=np.int64)),
        h2=csc_matrix(np.array([[2, 1], [1, 2]], dtype=np.int64)),
        het=np.array([1.0, 1.0], dtype=float),
    )
    combined = alleles.combine(counts)
    assert combined.grid.chrom == ("chr1", "chr4", "chr5", "chr6")
    assert tuple(combined.grid.chrom[i] for i in combined.loci.marker) == (
        "chr1",
        "chr5",
    )

    noncanonical_counts = CellBundle(
        grid=Grid(
            ("chr2", "chr1"),
            np.array([10, 10], dtype=np.int64),
            np.array([20, 20], dtype=np.int64),
        ),
        loci=Loci([], [], []),
        gene_ids=("G2", "G1"),
        gene_markers=np.array([0, 1], dtype=np.int64),
        reference_fractions=np.array([0.5, 0.5], dtype=float),
        cell_ids=("c1", "c2"),
        barcode_labels=("B1", "B2"),
        libraries=np.array([100.0, 100.0]),
        expression=csc_matrix(np.ones((2, 2), dtype=np.int64)),
        h1=csc_matrix((0, 2), dtype=np.int64),
        h2=csc_matrix((0, 2), dtype=np.int64),
        het=np.array([], dtype=float),
    )
    noncanonical_alleles = AlleleObservations(
        cell_ids=("c1", "c2"),
        chromosomes=("chr2", "chr1"),
        positions=np.array([15, 15], dtype=np.int64),
        genetic_cm=np.array([0.2, 0.1], dtype=float),
        h1=csc_matrix(np.array([[1, 2], [3, 4]], dtype=np.int64)),
        h2=csc_matrix(np.array([[2, 1], [1, 2]], dtype=np.int64)),
        het=np.array([1.0, 1.0], dtype=float),
    )
    preserved = noncanonical_alleles.combine(noncanonical_counts)
    assert preserved.grid.chrom == ("chr2", "chr1")


def test_load_cells_vectorized_allele_metadata_errors(tmp_path):
    from barcodecnv.io.expression import ExpressionInput
    from barcodecnv.io.loading import load_cells

    genes_df = pd.DataFrame(
        [("G1", "chr1", 10, 20), ("G2", "chr2", 30, 40)],
        columns=["gene", "chromosome", "start", "end"],
    )
    labels = pd.DataFrame([("c1", "B1"), ("c2", "B2")], columns=["cell", "barcode"])
    expr = ExpressionInput(
        csc_matrix(np.array([[10, 12], [14, 16]], dtype=np.int64)),
        ("G1", "G2"),
        ("c1", "c2"),
        np.array([24.0, 28.0]),
        ("B1", "B2"),
    )
    bad_het = pd.DataFrame(
        [
            ("c1", "chr1", 15, 3, 1, 0.9, 0.1),
            ("c2", "chr1", 15, 2, 2, 0.8, 0.1),
        ],
        columns=["cell", "chromosome", "position", "h1", "h2", "het", "genetic_cm"],
    )
    with pytest.raises(ValueError, match="inconsistent SNP metadata"):
        load_cells(expr, labels, genes_df, alleles=bad_het)

    bad_cm_nan = pd.DataFrame(
        [
            ("c1", "chr1", 15, 3, 1, 0.9, 0.1),
            ("c2", "chr1", 15, 2, 2, 0.9, np.nan),
        ],
        columns=["cell", "chromosome", "position", "h1", "h2", "het", "genetic_cm"],
    )
    with pytest.raises(ValueError, match="missing/non-numeric genetic_cm"):
        load_cells(expr, labels, genes_df, alleles=bad_cm_nan)

    bad_cm_diff = pd.DataFrame(
        [
            ("c1", "chr1", 15, 3, 1, 0.9, 0.1),
            ("c2", "chr1", 15, 2, 2, 0.9, 0.2),
        ],
        columns=["cell", "chromosome", "position", "h1", "h2", "het", "genetic_cm"],
    )
    with pytest.raises(ValueError, match="consistent per-SNP genetic_cm"):
        load_cells(expr, labels, genes_df, alleles=bad_cm_diff)

    map_file = tmp_path / "chr1.map"
    map_file.write_text("1 . 0.0 1\n1 . 1.0 100\n")
    valid = pd.DataFrame(
        [
            ("c1", "chr1", 51, 3, 1, 0.95),
            ("c2", "chr1", 51, 2, 2, 0.95),
        ],
        columns=["cell", "chromosome", "position", "h1", "h2", "het"],
    )
    bundle = load_cells(expr, labels, genes_df, alleles=valid, genetic_map=tmp_path)
    np.testing.assert_allclose(bundle.het, [0.95])
    np.testing.assert_allclose(bundle.loci.genetic_cm, [50 / 99])
    np.testing.assert_array_equal(bundle.h1.toarray(), [[3, 2]])
    np.testing.assert_array_equal(bundle.h2.toarray(), [[1, 2]])


def test_preprocess_bam_skips_alleles_roundtrip_and_double_from_cellsnp(
    tmp_path, monkeypatch
):
    import shutil
    import sys
    from pathlib import Path

    from barcodecnv.io.expression import ExpressionInput
    from barcodecnv.prep import bam_pipeline as prep_mod
    from barcodecnv.prep import measured_alleles as ma_mod

    source, phase = fixtures(tmp_path)
    genes_df = pd.DataFrame(
        [("G1", "chr1", 50, 90)],
        columns=["gene", "chromosome", "start", "end"],
    )
    expr = ExpressionInput(
        csc_matrix(np.array([[20, 30]], dtype=np.int64)),
        ("G1",),
        ("c1", "c2"),
        np.array([20.0, 30.0]),
        ("B1", "B2"),
    )
    prepared_counts = api.preprocess(
        api.CountsEvidence(expr),
        genes=genes_df,
        reference={"G1": 1.0},
    )
    map_dir = tmp_path / "maps"
    map_dir.mkdir()
    (map_dir / "chr1.map").write_text("1 . 0.0 1\n1 . 1.0 1000\n")
    bam = tmp_path / "in.bam"
    bam.write_bytes(b"BAM")
    (tmp_path / "in.bam.bai").write_bytes(b"BAI")
    out_dir = tmp_path / "bam_out"

    from_cellsnp_calls = 0
    orig_from_cellsnp = ma_mod.MeasuredAlleles.from_cellsnp

    def spy_from_cellsnp(cls, directory, *, cell_ids=None):
        nonlocal from_cellsnp_calls
        from_cellsnp_calls += 1
        return orig_from_cellsnp(directory, cell_ids=cell_ids)

    load_cells_calls = 0
    orig_load_cells = prep_mod.load_cells

    def spy_load_cells(*args, **kwargs):
        nonlocal load_cells_calls
        load_cells_calls += 1
        return orig_load_cells(*args, **kwargs)

    monkeypatch.setattr(
        ma_mod.MeasuredAlleles, "from_cellsnp", classmethod(spy_from_cellsnp)
    )
    monkeypatch.setattr(prep_mod, "load_cells", spy_load_cells)

    phased_calls = 0
    orig_phased = prep_mod.phased_sites_with_source

    def spy_phased(path):
        nonlocal phased_calls
        phased_calls += 1
        return orig_phased(path)

    monkeypatch.setattr(prep_mod, "phased_sites_with_source", spy_phased)

    def fake_command(self, name, *arguments):
        args = list(map(str, arguments))
        if name == "cellsnp-lite":
            shutil.copytree(
                source, Path(args[args.index("-O") + 1]), dirs_exist_ok=True
            )
        elif name == "bcftools" and args[0] == "view":
            assert "--threads" in args
            dest = Path(args[args.index("-o") + 1])
            shutil.copyfile(source / "cellSNP.base.vcf.gz", dest)

    monkeypatch.setattr(prep_mod.Commands, "__call__", fake_command)
    monkeypatch.setattr(
        "barcodecnv.prep.allele_counting._prefilter_bam",
        lambda *a, **k: (None, None),
    )
    monkeypatch.setattr(
        "barcodecnv.prep.read_patterns.write_patterns", lambda *a, **k: None
    )
    resources = api.Resources.from_paths(
        genes=genes_df,
        genetic_map=map_dir,
        snp_vcf=source / "cellSNP.base.vcf.gz",
        tools={
            k: sys.executable for k in ["cellsnp-lite", "bcftools", "samtools", "java"]
        },
    )
    res = prep_mod.preprocess_bam(
        expr,
        bam=bam,
        out=out_dir,
        genes=genes_df,
        reference={"G1": 1.0},
        config=resources,
        chromosomes=("chr1",),
        prepared_counts=prepared_counts,
        phased_vcf=phase,
        threads=2,
    )
    assert from_cellsnp_calls == 1
    assert load_cells_calls == 0
    assert phased_calls == 1
    assert (out_dir / "alleles.tsv.gz").is_file()
    assert res.bundle.loci.position.tolist() == [100, 200]


def test_open_text_and_vcf_records_support_bgz_and_crlf(tmp_path):
    from barcodecnv.prep.preprocessing_io import open_text, phased_sites, vcf_records

    vcf_text = (
        "##fileformat=VCFv4.2\r\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSAMPLE\r\n"
        "chr1\t100\t.\tA\tG\t.\tPASS\t.\tGT:GP\t0|1:0.0,1.0,0.0\r\n"
        "chr1\t200\t.\tC\tT\t.\tPASS\t.\tGT\t1|0\r\n"
    )
    plain_vcf = tmp_path / "crlf.vcf"
    plain_vcf.write_bytes(vcf_text.encode("utf-8"))
    bgz_vcf = tmp_path / "phased.vcf.bgz"
    bgz_vcf.write_bytes(gzip.compress(vcf_text.encode("utf-8")))
    upper_bgz_vcf = tmp_path / "phased.VCF.BGZ"
    upper_bgz_vcf.write_bytes(gzip.compress(vcf_text.encode("utf-8")))

    for path in (plain_vcf, bgz_vcf, upper_bgz_vcf):
        with open_text(path) as handle:
            lines = handle.readlines()
        assert len(lines) == 4
        records = list(vcf_records(path))
        assert len(records) == 2
        assert records[0][-1] == "0|1:0.0,1.0,0.0"
        assert records[1][-1] == "1|0"
        sites = phased_sites(path)
        assert sites == {
            ("chr1", 100, "A", "G"): ("0|1", 1.0),
            ("chr1", 200, "C", "T"): ("1|0", 1.0),
        }
