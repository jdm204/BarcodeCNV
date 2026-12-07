import shutil
import subprocess
from pathlib import Path

import h5py
import pytest
from _helpers import prepared_args
from _helpers import preprocessing_fixtures as fixtures

from barcodecnv.prep.measured_alleles import MeasuredAlleles, read_layers, write_layers
from barcodecnv.prep.preprocessing_settings import AlleleCountingOptions
from barcodecnv.prep.read_patterns import collect_counted_patterns


@pytest.mark.skipif(shutil.which("samtools") is None, reason="requires samtools")
def test_physical_patterns_survive_import_reordering_and_roundtrip(tmp_path):
    counts, phase = fixtures(tmp_path)
    sam = tmp_path / "reads.sam"
    header = "@HD\tVN:1.6\tSO:coordinate\n@SQ\tSN:chr1\tLN:1000\n"

    def record(name, pos, cigar, seq, qual, gene="g", flag=0):
        return (
            "\t".join(
                map(
                    str,
                    [
                        name,
                        flag,
                        "chr1",
                        pos,
                        60,
                        cigar,
                        "*",
                        0,
                        0,
                        seq,
                        qual,
                        "XC:Z:c1",
                        "XM:Z:u",
                        "GX:Z:" + gene,
                    ],
                )
            )
            + "\n"
        )

    sam.write_text(
        header
        + record("p", 100, "1M99N1M", "AT", "II") * 2
        + record("q", 100, "1M", "G", "I")
        + record("low", 100, "1M", "G", "!")
        + record("secondary", 100, "1M", "A", "I", flag=256)
        + record("r", 300, "1M", "G", "I", gene="g2")
    )
    bam = tmp_path / "reads.bam"
    subprocess.run(["samtools", "view", "-b", "-o", str(bam), str(sam)], check=True)
    subprocess.run(["samtools", "index", str(bam)], check=True)
    opts = AlleleCountingOptions(cell_tag="XC", umi_tag="XM", cellsnp_min_length=1)
    collect_counted_patterns(
        counts, bam, counts / "cellSNP.samples.tsv", ["chr1"], opts, "samtools"
    )
    m = MeasuredAlleles.from_cellsnp(counts, cell_ids=["c1", "c2"])
    expected = [
        ["chr1", "c1", "u", "g", [[[0, 0], [1, 1]], [[0, 1]]]],
        ["chr1", "c1", "u", "g2", [[[2, 0]]]],
    ]
    assert list(m.iter_read_patterns()) == expected
    with h5py.File(tmp_path / "layers.h5", "w") as f:
        write_layers(f, m, None)
        restored, _ = read_layers(f)
    assert list(restored.iter_read_patterns()) == expected
    assert (
        list(
            MeasuredAlleles.from_cellsnp(
                restored.write_cellsnp(tmp_path / "export")
            ).iter_read_patterns()
        )
        == expected
    )

    from dataclasses import replace

    from barcodecnv.prep.preprocessing import main
    from barcodecnv.prep.read_patterns import FILENAME

    with pytest.raises(ValueError, match="cell set"):
        replace(m, cell_ids=("wrong", "cells"))
    # An old cellSNP directory can be backfilled using the original BAM.
    (counts / FILENAME).unlink()
    args = prepared_args(tmp_path, counts, phase)
    shutil.copyfile(bam, tmp_path / "outs/possorted_genome_bam.bam")
    shutil.copyfile(str(bam) + ".bai", tmp_path / "outs/possorted_genome_bam.bam.bai")
    assert (
        main(
            [*args, "--cell-tag", "XC", "--umi-tag", "XM", "--cellsnp-min-length", "1"]
        )
        == 0
    )
    with h5py.File(tmp_path / "output/prepared.h5") as handle:
        backfilled, _ = read_layers(handle)
    assert list(backfilled.iter_read_patterns()) == expected
    assert not (counts / FILENAME).exists()


@pytest.mark.skipif(shutil.which("samtools") is None, reason="requires samtools")
def test_parallel_read_patterns_and_prefilter_bam_are_bit_identical(tmp_path):
    from barcodecnv.prep.allele_counting import _prefilter_bam
    from barcodecnv.prep.read_patterns import FILENAME, write_patterns

    sam = tmp_path / "multi.sam"
    header = (
        "@HD\tVN:1.6\tSO:coordinate\n"
        "@SQ\tSN:chr1\tLN:1000\n"
        "@SQ\tSN:chr2\tLN:1000\n"
        "@SQ\tSN:chrM\tLN:1000\n"
    )

    def rec(name, chrom, pos, seq, cell, umi, gene="g", mapq=60, flag=0):
        return (
            "\t".join(
                map(
                    str,
                    [
                        name,
                        flag,
                        chrom,
                        pos,
                        mapq,
                        f"{len(seq)}M",
                        "*",
                        0,
                        0,
                        seq,
                        "I" * len(seq),
                        f"CB:Z:{cell}",
                        f"UB:Z:{umi}",
                        f"GX:Z:{gene}",
                    ],
                )
            )
            + "\n"
        )

    sam.write_text(
        header
        + rec("r1", "chr1", 100, "A", "c1", "u1")
        + rec("r1_unselected", "chr1", 100, "G", "other_cell", "u9")
        + rec("r1_lowq", "chr1", 100, "G", "c1", "u8", mapq=5)
        + rec("r2", "chr2", 200, "C", "c2", "u2")
        + rec("r2_unselected", "chr2", 200, "T", "other_cell", "u7")
        + rec("rm", "chrM", 50, "A", "c1", "u6")
    )
    bam = tmp_path / "multi.bam"
    subprocess.run(["samtools", "view", "-b", "-o", str(bam), str(sam)], check=True)
    subprocess.run(["samtools", "index", str(bam)], check=True)

    cell_file = tmp_path / "cells.txt"
    cell_file.write_text("c1\nc2\n")
    records = (
        ("chr1", "100", ".", "A", "G", ".", "PASS", "."),
        ("chr2", "200", ".", "C", "T", ".", "PASS", "."),
    )
    opts = AlleleCountingOptions(cell_tag="CB", umi_tag="UB", cellsnp_min_length=1)

    out_1t = tmp_path / "p1.jsonl.gz"
    out_4t = tmp_path / "p4.jsonl.gz"
    write_patterns(
        out_1t,
        bam,
        records,
        {"c1", "c2"},
        ["chr1", "chr2"],
        opts,
        "samtools",
        threads=1,
    )
    write_patterns(
        out_4t,
        bam,
        records,
        {"c1", "c2"},
        ["chr1", "chr2"],
        opts,
        "samtools",
        cell_file=cell_file,
        threads=4,
    )
    assert out_1t.read_bytes() == out_4t.read_bytes()

    # Test _prefilter_bam directly (min_bam_bytes=0) and verify bit-identical patterns
    class _Runner:
        tools = {"samtools": "samtools"}

        def __call__(self, *args):
            subprocess.run([str(a) for a in args], check=True)

    work = tmp_path / "work"
    work.mkdir()
    sub_bam, sub_bai = _prefilter_bam(
        _Runner(),
        work,
        bam=bam,
        cell_file=cell_file,
        chromosomes=("chr1", "chr2"),
        threads=2,
        options=opts,
        min_bam_bytes=0,
    )
    assert sub_bam is not None and sub_bam.is_file()
    assert sub_bai is not None and sub_bai.is_file()
    out_sub = tmp_path / "psub.jsonl.gz"
    write_patterns(
        out_sub,
        sub_bam,
        records,
        {"c1", "c2"},
        ["chr1", "chr2"],
        opts,
        "samtools",
        cell_file=cell_file,
        threads=2,
    )
    assert out_sub.read_bytes() == out_1t.read_bytes()
    # Non-selected cells and chrM were stripped from pre-filtered BAM
    retained = subprocess.check_output(["samtools", "view", str(sub_bam)], text=True)
    assert "other_cell" not in retained
    assert "chrM" not in retained
    assert FILENAME.endswith(".jsonl.gz")


@pytest.mark.skipif(shutil.which("samtools") is None, reason="requires samtools")
def test_count_alleles_cleans_up_prefiltered_bam_even_on_error(tmp_path, monkeypatch):
    from barcodecnv.prep import allele_counting

    monkeypatch.setattr(allele_counting, "PREFILTER_MIN_BAM_BYTES", 0)
    sam = tmp_path / "tiny.sam"
    sam.write_text(
        "@HD\tVN:1.6\tSO:coordinate\n"
        "@SQ\tSN:chr1\tLN:1000\n"
        "r1\t0\tchr1\t100\t60\t1M\t*\t0\t0\tA\tI\tCB:Z:c1\tUB:Z:u1\n"
    )
    bam = tmp_path / "tiny.bam"
    subprocess.run(["samtools", "view", "-b", "-o", str(bam), str(sam)], check=True)
    subprocess.run(["samtools", "index", str(bam)], check=True)
    cell_file = tmp_path / "cells.txt"
    cell_file.write_text("c1\n")

    class _FailingRunner:
        tools = {"samtools": "samtools"}

        def __call__(self, *args):
            if str(args[0]) == "bcftools":
                Path(args[args.index("-o") + 1]).write_bytes(b"")
            elif str(args[0]) == "samtools":
                subprocess.run([str(a) for a in args], check=True)
            elif str(args[0]) == "cellsnp-lite":
                # Confirm cellsnp-lite received the pre-filtered temp BAM
                assert Path(args[args.index("-s") + 1]).name == "_prefiltered.bam"
                raise RuntimeError("simulated cellsnp failure")

    work = tmp_path / "work"
    work.mkdir()
    with pytest.raises(RuntimeError, match="simulated cellsnp failure"):
        allele_counting.count_alleles(
            _FailingRunner(),
            work,
            bam=bam,
            cell_file=cell_file,
            snp_vcf=tmp_path / "dummy.vcf.gz",
            chromosomes=("chr1",),
            threads=2,
            options=AlleleCountingOptions(cell_tag="CB", umi_tag="UB"),
        )
    assert not (work / "_prefiltered.bam").exists()
    assert not (work / "_prefiltered.bam.bai").exists()
