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


def _build_multi_chrom_bam_and_vcf(tmp_path, *, cell_order=("c1", "c2")):
    """Create a multi-chromosome coordinate-sorted BAM and indexed SNP VCF."""
    sam = tmp_path / "multi.sam"
    header = (
        "@HD\tVN:1.6\tSO:coordinate\n"
        "@SQ\tSN:chr1\tLN:1000\n"
        "@SQ\tSN:chr2\tLN:1000\n"
        "@SQ\tSN:chr3\tLN:1000\n"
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

    # Multi-SNP spans on chr1 (pos 100 & 105) and chr3 (pos 300 & 305), plus
    # unselected cell and low-MAPQ reads; chr2 intentionally has no SNPs in VCF.
    sam_lines = [
        header,
        rec("a1", "chr1", 100, "AGGTTC", "c1", "u1", gene="G1"),
        rec("a2", "chr1", 100, "GGGTTC", "c1", "u2", gene="G1"),
        rec("a3", "chr1", 100, "AGGTTA", "c2", "u3", gene="G1"),
        rec("a_other", "chr1", 100, "GGGGGG", "other_cell", "u9", gene="G1"),
        rec("a_lowq", "chr1", 100, "GGGGGG", "c1", "u8", gene="G1", mapq=5),
        rec("b1", "chr2", 200, "AAAAAA", "c1", "u4", gene="G2"),
        rec("c1", "chr3", 300, "CTTTT", "c1", "u5", gene="G3"),
        rec("c2", "chr3", 300, "TTTTA", "c2", "u6", gene="G3"),
        rec("c3", "chr3", 300, "CTTTA", "c2", "u7", gene="G3"),
    ]
    sam.write_text("".join(sam_lines))
    bam = tmp_path / "multi.bam"
    subprocess.run(["samtools", "view", "-b", "-o", str(bam), str(sam)], check=True)
    subprocess.run(["samtools", "index", str(bam)], check=True)

    raw_vcf = tmp_path / "snps.vcf"
    raw_vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=chr1>\n"
        "##contig=<ID=chr2>\n"
        "##contig=<ID=chr3>\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr1\t100\t.\tA\tG\t.\tPASS\t.\n"
        "chr1\t105\t.\tC\tA\t.\tPASS\t.\n"
        "chr3\t300\t.\tC\tT\t.\tPASS\t.\n"
        "chr3\t304\t.\tT\tA\t.\tPASS\t.\n"
    )
    snp_vcf = tmp_path / "snps.vcf.gz"
    subprocess.run(
        ["bcftools", "view", "-Oz", "-o", str(snp_vcf), str(raw_vcf)], check=True
    )
    subprocess.run(["bcftools", "index", "-t", str(snp_vcf)], check=True)
    cell_file = tmp_path / "cells.txt"
    cell_file.write_text("\n".join(cell_order) + "\n")
    return bam, snp_vcf, cell_file


def _pileup_fake_cellsnp(args):
    """Deterministic BAM pileup stand-in for cellSNP-lite (per-SNP REF/ALT/OTH counts)."""
    import numpy as np
    from scipy.io import mmwrite
    from scipy.sparse import coo_matrix

    from barcodecnv.prep.preprocessing_io import vcf_records

    bam_path = Path(args[args.index("-s") + 1])
    cells = Path(args[args.index("-b") + 1]).read_text().splitlines()
    out_dir = Path(args[args.index("-O") + 1])
    sites_vcf = Path(args[args.index("-R") + 1])
    cell_tag = args[args.index("--cellTAG") + 1]
    min_mapq = int(args[args.index("--minMAPQ") + 1])
    min_len = int(args[args.index("--minLEN") + 1])
    excl_flag = int(args[args.index("--exclFLAG") + 1])
    sites = list(vcf_records(sites_vcf))
    sam_text = subprocess.check_output(
        ["samtools", "view", "-q", str(min_mapq), "-F", str(excl_flag), str(bam_path)],
        text=True,
    )
    cell_idx = {c: i for i, c in enumerate(cells)}
    ref_d = coo_counts = {}
    ad_counts = {}
    dp_counts = {}
    oth_counts = {}
    for row_i, site in enumerate(sites):
        chrom, pos_s, _, ref_b, alt_b = site[:5]
        pos = int(pos_s)
        for line in sam_text.splitlines():
            f = line.split("\t")
            if f[2] != chrom or len(f[9]) < min_len:
                continue
            start = int(f[3])
            if not (start <= pos < start + len(f[9])):
                continue
            cell = next(
                (
                    t.split(":Z:", 1)[1]
                    for t in f[11:]
                    if t.startswith(f"{cell_tag}:Z:")
                ),
                None,
            )
            if cell not in cell_idx:
                continue
            c_i = cell_idx[cell]
            base = f[9][pos - start].upper()
            if base == ref_b.upper():
                ref_d[(row_i, c_i)] = ref_d.get((row_i, c_i), 0) + 1
                dp_counts[(row_i, c_i)] = dp_counts.get((row_i, c_i), 0) + 1
            elif base == alt_b.upper():
                ad_counts[(row_i, c_i)] = ad_counts.get((row_i, c_i), 0) + 1
                dp_counts[(row_i, c_i)] = dp_counts.get((row_i, c_i), 0) + 1
            else:
                oth_counts[(row_i, c_i)] = oth_counts.get((row_i, c_i), 0) + 1
    del coo_counts

    (out_dir / "cellSNP.samples.tsv").write_text("\n".join(cells) + "\n")
    vcf_lines = [
        "##fileformat=VCFv4.2\n",
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n",
    ]
    for row_i, site in enumerate(sites):
        ad = sum(v for (r, _), v in ad_counts.items() if r == row_i)
        dp = sum(v for (r, _), v in dp_counts.items() if r == row_i)
        oth = sum(v for (r, _), v in oth_counts.items() if r == row_i)
        vcf_lines.append(
            f"{site[0]}\t{site[1]}\t.\t{site[3]}\t{site[4]}\t.\tPASS\tAD={ad};DP={dp};OTH={oth}\n"
        )
    import gzip

    with gzip.open(out_dir / "cellSNP.base.vcf.gz", "wt") as handle:
        handle.writelines(vcf_lines)
    shape = (len(sites), len(cells))
    for name, counts_map in (
        ("AD", ad_counts),
        ("DP", dp_counts),
        ("OTH", oth_counts),
    ):
        if counts_map:
            rows, cols = zip(*counts_map.keys())
            vals = list(counts_map.values())
            mat = coo_matrix((vals, (rows, cols)), shape=shape, dtype=np.int64)
        else:
            mat = coo_matrix(shape, dtype=np.int64)
        mtx_tmp = out_dir / f"cellSNP.tag.{name}.mtx"
        mmwrite(mtx_tmp, mat)
        with (
            mtx_tmp.open("rb") as src,
            gzip.open(out_dir / f"cellSNP.tag.{name}.mtx.gz", "wb") as dst,
        ):
            dst.write(src.read())
        mtx_tmp.unlink()


@pytest.mark.skipif(
    shutil.which("samtools") is None or shutil.which("bcftools") is None,
    reason="requires samtools and bcftools",
)
def test_pipelined_count_alleles_matches_single_bam_bit_for_bit(tmp_path, monkeypatch):
    import numpy as np

    from barcodecnv.prep import allele_counting
    from barcodecnv.prep.measured_alleles import MeasuredAlleles

    bam, snp_vcf, cell_file = _build_multi_chrom_bam_and_vcf(tmp_path)
    opts = AlleleCountingOptions(cell_tag="CB", umi_tag="UB", cellsnp_min_length=1)

    class _Runner:
        tools = {
            "samtools": shutil.which("samtools"),
            "bcftools": shutil.which("bcftools"),
            "cellsnp-lite": "fake-cellsnp",
        }

        def __call__(self, name, *args):
            if name == "cellsnp-lite":
                _pileup_fake_cellsnp(list(map(str, args)))
            else:
                subprocess.run([self.tools[name], *map(str, args)], check=True)

    # Single-BAM baseline (high threshold keeps single-BAM _prefilter_bam path)
    work_single = tmp_path / "single"
    work_single.mkdir()
    monkeypatch.setattr(allele_counting, "PREFILTER_MIN_BAM_BYTES", 10**12)
    allele_counting.count_alleles(
        _Runner(),
        work_single,
        bam=bam,
        cell_file=cell_file,
        snp_vcf=snp_vcf,
        chromosomes=("chr1", "chr2", "chr3"),
        threads=4,
        options=opts,
    )

    # Pipelined multi-chromosome execution (threshold = 0 triggers pipelined path)
    work_pipe = tmp_path / "pipelined"
    work_pipe.mkdir()
    monkeypatch.setattr(allele_counting, "PREFILTER_MIN_BAM_BYTES", 0)
    allele_counting.count_alleles(
        _Runner(),
        work_pipe,
        bam=bam,
        cell_file=cell_file,
        snp_vcf=snp_vcf,
        chromosomes=("chr1", "chr2", "chr3"),
        threads=8,
        options=opts,
    )

    single_m = MeasuredAlleles.from_cellsnp(work_single / "cellsnp")
    pipe_m = MeasuredAlleles.from_cellsnp(work_pipe / "cellsnp")
    assert pipe_m.records == single_m.records
    assert pipe_m.cell_ids == single_m.cell_ids
    np.testing.assert_array_equal(pipe_m.ref.toarray(), single_m.ref.toarray())
    np.testing.assert_array_equal(pipe_m.alt.toarray(), single_m.alt.toarray())
    assert pipe_m.other is not None and single_m.other is not None
    np.testing.assert_array_equal(pipe_m.other.toarray(), single_m.other.toarray())
    assert pipe_m.read_patterns == single_m.read_patterns
    assert not (work_pipe / "_chrom_counting").exists()
    subprocess.run(
        ["bcftools", "index", "-t", str(work_pipe / "cellsnp" / "cellSNP.base.vcf.gz")],
        check=True,
    )


@pytest.mark.skipif(
    shutil.which("samtools") is None or shutil.which("bcftools") is None,
    reason="requires samtools and bcftools",
)
def test_pipelined_count_alleles_handles_unsorted_snp_vcf(tmp_path, monkeypatch):
    import numpy as np

    from barcodecnv.prep import allele_counting
    from barcodecnv.prep.measured_alleles import MeasuredAlleles

    bam, sorted_vcf, cell_file = _build_multi_chrom_bam_and_vcf(tmp_path)
    opts = AlleleCountingOptions(cell_tag="CB", umi_tag="UB", cellsnp_min_length=1)

    class _Runner:
        tools = {
            "samtools": shutil.which("samtools"),
            "bcftools": shutil.which("bcftools"),
            "cellsnp-lite": "fake-cellsnp",
        }

        def __call__(self, name, *args):
            if name == "cellsnp-lite":
                _pileup_fake_cellsnp(list(map(str, args)))
            else:
                subprocess.run([self.tools[name], *map(str, args)], check=True)

    monkeypatch.setattr(allele_counting, "PREFILTER_MIN_BAM_BYTES", 0)
    work_sorted = tmp_path / "sorted_run"
    work_sorted.mkdir()
    allele_counting.count_alleles(
        _Runner(),
        work_sorted,
        bam=bam,
        cell_file=cell_file,
        snp_vcf=sorted_vcf,
        chromosomes=("chr1", "chr2", "chr3"),
        threads=4,
        options=opts,
    )
    baseline = MeasuredAlleles.from_cellsnp(work_sorted / "cellsnp")

    # 1. Unsorted VCF with ##contig headers (matching managed 1kGP hg38 VCF).
    unsorted_with_headers = tmp_path / "unsorted_headers.vcf.gz"
    raw_unsorted_headers = tmp_path / "unsorted_headers.vcf"
    raw_unsorted_headers.write_text(
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=chr1>\n"
        "##contig=<ID=chr2>\n"
        "##contig=<ID=chr3>\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr1\t105\t.\tC\tA\t.\tPASS\t.\n"
        "chr1\t100\t.\tA\tG\t.\tPASS\t.\n"
        "chr3\t304\t.\tT\tA\t.\tPASS\t.\n"
        "chr3\t300\t.\tC\tT\t.\tPASS\t.\n"
    )
    subprocess.run(
        [
            "bcftools",
            "view",
            "-Oz",
            "-o",
            str(unsorted_with_headers),
            str(raw_unsorted_headers),
        ],
        check=True,
    )

    # 2. Unsorted VCF without ##contig headers.
    unsorted_no_headers = tmp_path / "unsorted_no_headers.vcf.gz"
    raw_unsorted_no_headers = tmp_path / "unsorted_no_headers.vcf"
    raw_unsorted_no_headers.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr1\t105\t.\tC\tA\t.\tPASS\t.\n"
        "chr1\t100\t.\tA\tG\t.\tPASS\t.\n"
        "chr3\t304\t.\tT\tA\t.\tPASS\t.\n"
        "chr3\t300\t.\tC\tT\t.\tPASS\t.\n"
    )
    subprocess.run(
        [
            "bcftools",
            "view",
            "-Oz",
            "-o",
            str(unsorted_no_headers),
            str(raw_unsorted_no_headers),
        ],
        check=True,
    )

    for label, vcf_path in (
        ("with_headers", unsorted_with_headers),
        ("no_headers", unsorted_no_headers),
    ):
        work_uns = tmp_path / f"unsorted_{label}"
        work_uns.mkdir()
        allele_counting.count_alleles(
            _Runner(),
            work_uns,
            bam=bam,
            cell_file=cell_file,
            snp_vcf=vcf_path,
            chromosomes=("chr1", "chr2", "chr3"),
            threads=4,
            options=opts,
        )
        assert (work_uns / "sites.vcf.gz.tbi").is_file()
        assert not (work_uns / "_bcftools_sort").exists()
        assert not (work_uns / "_sites.sorted.vcf.gz").exists()
        assert not (work_uns / "_sites_reheaded.vcf.gz").exists()
        got = MeasuredAlleles.from_cellsnp(work_uns / "cellsnp")
        assert got.records == baseline.records
        assert got.cell_ids == baseline.cell_ids
        np.testing.assert_array_equal(got.ref.toarray(), baseline.ref.toarray())
        np.testing.assert_array_equal(got.alt.toarray(), baseline.alt.toarray())
        assert got.read_patterns == baseline.read_patterns
        subprocess.run(
            [
                "bcftools",
                "index",
                "-t",
                str(work_uns / "cellsnp" / "cellSNP.base.vcf.gz"),
            ],
            check=True,
        )


_REAL_CELLSNP = shutil.which("cellsnp-lite") or (
    "/home/jdm204/proj/barcodecnv-paper/.pixi/envs/barcodecnv/bin/cellsnp-lite"
    if Path(
        "/home/jdm204/proj/barcodecnv-paper/.pixi/envs/barcodecnv/bin/cellsnp-lite"
    ).is_file()
    else None
)


@pytest.mark.skipif(
    shutil.which("samtools") is None
    or shutil.which("bcftools") is None
    or _REAL_CELLSNP is None,
    reason="requires samtools, bcftools, and cellsnp-lite",
)
def test_pipelined_count_alleles_with_real_cellsnp_lite_bit_identical(
    tmp_path, monkeypatch
):
    import numpy as np

    from barcodecnv.prep import allele_counting
    from barcodecnv.prep.measured_alleles import MeasuredAlleles

    bam, snp_vcf, cell_file = _build_multi_chrom_bam_and_vcf(tmp_path)
    opts = AlleleCountingOptions(
        cell_tag="CB",
        umi_tag="UB",
        cellsnp_min_count=1,
        cellsnp_min_maf=0.0,
        cellsnp_min_length=1,
    )

    class _RealRunner:
        tools = {
            "samtools": shutil.which("samtools"),
            "bcftools": shutil.which("bcftools"),
            "cellsnp-lite": _REAL_CELLSNP,
        }

        def __call__(self, name, *args):
            subprocess.run([self.tools[name], *map(str, args)], check=True)

    work_single = tmp_path / "real_single"
    work_single.mkdir()
    monkeypatch.setattr(allele_counting, "PREFILTER_MIN_BAM_BYTES", 10**12)
    allele_counting.count_alleles(
        _RealRunner(),
        work_single,
        bam=bam,
        cell_file=cell_file,
        snp_vcf=snp_vcf,
        chromosomes=("chr1", "chr2", "chr3"),
        threads=4,
        options=opts,
    )

    work_pipe = tmp_path / "real_pipelined"
    work_pipe.mkdir()
    monkeypatch.setattr(allele_counting, "PREFILTER_MIN_BAM_BYTES", 0)
    allele_counting.count_alleles(
        _RealRunner(),
        work_pipe,
        bam=bam,
        cell_file=cell_file,
        snp_vcf=snp_vcf,
        chromosomes=("chr1", "chr2", "chr3"),
        threads=8,
        options=opts,
    )

    single_m = MeasuredAlleles.from_cellsnp(work_single / "cellsnp")
    pipe_m = MeasuredAlleles.from_cellsnp(work_pipe / "cellsnp")
    assert pipe_m.records == single_m.records
    assert pipe_m.cell_ids == single_m.cell_ids
    np.testing.assert_array_equal(pipe_m.ref.toarray(), single_m.ref.toarray())
    np.testing.assert_array_equal(pipe_m.alt.toarray(), single_m.alt.toarray())
    if single_m.other is not None or pipe_m.other is not None:
        np.testing.assert_array_equal(pipe_m.other.toarray(), single_m.other.toarray())
    assert pipe_m.read_patterns == single_m.read_patterns


@pytest.mark.skipif(
    shutil.which("samtools") is None or shutil.which("bcftools") is None,
    reason="requires samtools and bcftools",
)
def test_pipelined_count_alleles_cleans_up_temp_bams_on_worker_error(
    tmp_path, monkeypatch
):
    from barcodecnv.prep import allele_counting

    monkeypatch.setattr(allele_counting, "PREFILTER_MIN_BAM_BYTES", 0)
    bam, snp_vcf, cell_file = _build_multi_chrom_bam_and_vcf(tmp_path)

    class _FailingPipeRunner:
        tools = {
            "samtools": shutil.which("samtools"),
            "bcftools": shutil.which("bcftools"),
            "cellsnp-lite": "fake-cellsnp",
        }

        def __call__(self, name, *args):
            if name == "cellsnp-lite":
                raise RuntimeError("simulated worker cellsnp failure")
            subprocess.run([self.tools[name], *map(str, args)], check=True)

    work = tmp_path / "fail_pipe"
    work.mkdir()
    with pytest.raises(RuntimeError, match="simulated worker cellsnp failure"):
        allele_counting.count_alleles(
            _FailingPipeRunner(),
            work,
            bam=bam,
            cell_file=cell_file,
            snp_vcf=snp_vcf,
            chromosomes=("chr1", "chr2", "chr3"),
            threads=4,
            options=AlleleCountingOptions(cell_tag="CB", umi_tag="UB"),
        )
    assert not (work / "_chrom_counting").exists()
    assert not list(work.rglob("*.bam"))


@pytest.mark.skipif(
    shutil.which("samtools") is None
    or shutil.which("bcftools") is None
    or _REAL_CELLSNP is None,
    reason="requires samtools, bcftools, and cellsnp-lite",
)
def test_pipelined_count_alleles_with_real_cellsnp_lite_unsorted_barcodes(
    tmp_path, monkeypatch
):
    import numpy as np

    from barcodecnv.prep import allele_counting
    from barcodecnv.prep.measured_alleles import MeasuredAlleles

    bam, snp_vcf, cell_file = _build_multi_chrom_bam_and_vcf(
        tmp_path, cell_order=("c2", "c1")
    )
    opts = AlleleCountingOptions(
        cell_tag="CB",
        umi_tag="UB",
        cellsnp_min_count=1,
        cellsnp_min_maf=0.0,
        cellsnp_min_length=1,
    )

    class _RealRunner:
        tools = {
            "samtools": shutil.which("samtools"),
            "bcftools": shutil.which("bcftools"),
            "cellsnp-lite": _REAL_CELLSNP,
        }

        def __call__(self, name, *args):
            subprocess.run([self.tools[name], *map(str, args)], check=True)

    work_single = tmp_path / "real_single_unsorted"
    work_single.mkdir()
    monkeypatch.setattr(allele_counting, "PREFILTER_MIN_BAM_BYTES", 10**12)
    allele_counting.count_alleles(
        _RealRunner(),
        work_single,
        bam=bam,
        cell_file=cell_file,
        snp_vcf=snp_vcf,
        chromosomes=("chr1", "chr2", "chr3"),
        threads=4,
        options=opts,
    )

    for threads in (1, 8):
        work_pipe = tmp_path / f"real_pipe_unsorted_{threads}t"
        work_pipe.mkdir()
        monkeypatch.setattr(allele_counting, "PREFILTER_MIN_BAM_BYTES", 0)
        allele_counting.count_alleles(
            _RealRunner(),
            work_pipe,
            bam=bam,
            cell_file=cell_file,
            snp_vcf=snp_vcf,
            chromosomes=("chr1", "chr2", "chr3"),
            threads=threads,
            options=opts,
        )

        # Verify BGZF compatibility with bcftools index
        subprocess.run(
            [
                "bcftools",
                "index",
                "-t",
                str(work_pipe / "cellsnp" / "cellSNP.base.vcf.gz"),
            ],
            check=True,
        )
        idx_stats = subprocess.check_output(
            [
                "bcftools",
                "index",
                "-s",
                str(work_pipe / "cellsnp" / "cellSNP.base.vcf.gz"),
            ],
            text=True,
        )
        assert "chr1" in idx_stats and "chr3" in idx_stats

        for order in (("c1", "c2"), ("c2", "c1"), None):
            single_m = MeasuredAlleles.from_cellsnp(
                work_single / "cellsnp", cell_ids=order
            )
            pipe_m = MeasuredAlleles.from_cellsnp(work_pipe / "cellsnp", cell_ids=order)
            assert pipe_m.records == single_m.records
            assert pipe_m.cell_ids == single_m.cell_ids
            np.testing.assert_array_equal(pipe_m.ref.toarray(), single_m.ref.toarray())
            np.testing.assert_array_equal(pipe_m.alt.toarray(), single_m.alt.toarray())
            if single_m.other is not None or pipe_m.other is not None:
                np.testing.assert_array_equal(
                    pipe_m.other.toarray(), single_m.other.toarray()
                )
            assert pipe_m.read_patterns == single_m.read_patterns


def test_merge_cellsnp_outputs_reorders_mismatched_shard_columns_and_validates_samples(
    tmp_path,
):
    import gzip

    import numpy as np
    from scipy.io import mmwrite
    from scipy.sparse import coo_matrix

    from barcodecnv.prep.allele_counting import _merge_cellsnp_outputs
    from barcodecnv.prep.measured_alleles import MeasuredAlleles

    cell_file = tmp_path / "cells.txt"
    cell_file.write_text("c2\nc1\n")

    fallback_vcf = tmp_path / "sites.vcf.gz"
    with gzip.open(fallback_vcf, "wt") as handle:
        handle.write(
            "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        )

    def _write_shard(name, chrom, pos, samples, ad_row, dp_row, *, square=False):
        d = tmp_path / name
        d.mkdir()
        (d / "cellSNP.samples.tsv").write_text("\n".join(samples) + "\n")
        with gzip.open(d / "cellSNP.base.vcf.gz", "wt") as handle:
            handle.write(
                "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
            )
            if square:
                # 2x2 symmetric matrix case (diagonal off-zero)
                handle.write(f"{chrom}\t{pos}\t.\tA\tG\t.\tPASS\t.\n")
                handle.write(f"{chrom}\t{pos + 1}\t.\tC\tT\t.\tPASS\t.\n")
                ad_mat = coo_matrix(
                    ([ad_row[0], ad_row[1]], ([0, 1], [0, 1])),
                    shape=(2, 2),
                    dtype=np.int64,
                )
                dp_mat = coo_matrix(
                    ([dp_row[0], dp_row[1]], ([0, 1], [0, 1])),
                    shape=(2, 2),
                    dtype=np.int64,
                )
            else:
                handle.write(f"{chrom}\t{pos}\t.\tA\tG\t.\tPASS\t.\n")
                ad_mat = coo_matrix(
                    ([ad_row[0], ad_row[1]], ([0, 0], [0, 1])),
                    shape=(1, 2),
                    dtype=np.int64,
                )
                dp_mat = coo_matrix(
                    ([dp_row[0], dp_row[1]], ([0, 0], [0, 1])),
                    shape=(1, 2),
                    dtype=np.int64,
                )
            for tag, mat in (("AD", ad_mat), ("DP", dp_mat)):
                mtx_p = d / f"cellSNP.tag.{tag}.mtx"
                mmwrite(mtx_p, mat)
                with (
                    mtx_p.open("rb") as src,
                    gzip.open(d / f"cellSNP.tag.{tag}.mtx.gz", "wb") as dst,
                ):
                    dst.write(src.read())
                mtx_p.unlink()
        return d

    # Shard 0 emits (c1, c2); Shard 1 emits reversed order (c2, c1) with symmetric 2x2 matrices
    s0 = _write_shard("s0", "chr1", 100, ["c1", "c2"], ad_row=[3, 1], dp_row=[5, 2])
    s1 = _write_shard(
        "s1", "chr2", 200, ["c2", "c1"], ad_row=[7, 2], dp_row=[10, 4], square=True
    )
    opts = AlleleCountingOptions(cell_tag="CB", umi_tag="UB")

    target = tmp_path / "merged"
    target.mkdir()
    _merge_cellsnp_outputs(
        [("chr1", s0, None), ("chr2", s1, None)],
        target,
        cell_file,
        ("chr1", "chr2"),
        opts,
        fallback_vcf=fallback_vcf,
    )

    m = MeasuredAlleles.from_cellsnp(target, cell_ids=("c1", "c2"))
    # Expected in ("c1", "c2") order:
    # row 0 (chr1:100): c1 alt=3 ref=2; c2 alt=1 ref=1
    # row 1 (chr2:200): c1 alt=0 ref=0; c2 alt=7 ref=3
    # row 2 (chr2:201): c1 alt=2 ref=2; c2 alt=0 ref=0
    np.testing.assert_array_equal(m.alt.toarray(), [[3, 1], [0, 7], [2, 0]])
    np.testing.assert_array_equal(m.ref.toarray(), [[2, 1], [0, 3], [2, 0]])

    # Mismatched cell barcodes in a shard must fail fast
    bad_s = _write_shard(
        "bad", "chr3", 300, ["c1", "other"], ad_row=[1, 1], dp_row=[2, 2]
    )
    bad_target = tmp_path / "merged_bad"
    bad_target.mkdir()
    with pytest.raises(ValueError, match="do not match requested cell barcodes"):
        _merge_cellsnp_outputs(
            [("chr1", s0, None), ("chr3", bad_s, None)],
            bad_target,
            cell_file,
            ("chr1", "chr3"),
            opts,
            fallback_vcf=fallback_vcf,
        )

    from barcodecnv.prep.allele_counting import _merge_mtx_files

    with pytest.raises(ValueError, match="MatrixMarket row count mismatch"):
        _merge_mtx_files(
            [s0 / "cellSNP.tag.AD.mtx.gz"],
            [2],
            2,
            tmp_path / "bad_rows.mtx.gz",
        )


@pytest.mark.skipif(
    shutil.which("samtools") is None or shutil.which("bcftools") is None,
    reason="requires samtools and bcftools",
)
def test_pipelined_and_write_patterns_work_from_python_stdin(tmp_path):
    import sys

    bam, snp_vcf, cell_file = _build_multi_chrom_bam_and_vcf(
        tmp_path, cell_order=("c2", "c1")
    )
    script = f"""
import gzip, shutil, subprocess
from pathlib import Path
from scipy.io import mmwrite
from scipy.sparse import coo_matrix
import numpy as np
from barcodecnv.prep import allele_counting
from barcodecnv.prep.measured_alleles import MeasuredAlleles
from barcodecnv.prep.preprocessing_io import vcf_records
from barcodecnv.prep.preprocessing_settings import AlleleCountingOptions
from barcodecnv.prep.read_patterns import write_patterns

allele_counting.PREFILTER_MIN_BAM_BYTES = 0
opts = AlleleCountingOptions(cell_tag="CB", umi_tag="UB", cellsnp_min_length=1)

class _Runner:
    tools = {{"samtools": {shutil.which("samtools")!r}, "bcftools": {shutil.which("bcftools")!r}, "cellsnp-lite": "fake"}}
    def __call__(self, name, *args):
        a = list(map(str, args))
        if name != "cellsnp-lite":
            subprocess.run([self.tools[name], *a], check=True)
            return
        bam_p = a[a.index("-s") + 1]
        cells = sorted(Path(a[a.index("-b") + 1]).read_text().splitlines())
        out_dir = Path(a[a.index("-O") + 1])
        sites = list(vcf_records(a[a.index("-R") + 1]))
        (out_dir / "cellSNP.samples.tsv").write_text("\\n".join(cells) + "\\n")
        with gzip.open(out_dir / "cellSNP.base.vcf.gz", "wt") as h:
            h.write("##fileformat=VCFv4.2\\n#CHROM\\tPOS\\tID\\tREF\\tALT\\tQUAL\\tFILTER\\tINFO\\n")
            for s in sites:
                h.write(f"{{s[0]}}\\t{{s[1]}}\\t.\\t{{s[3]}}\\t{{s[4]}}\\t.\\tPASS\\tAD=0;DP=0;OTH=0\\n")
        for tag in ("AD", "DP", "OTH"):
            mat = coo_matrix((len(sites), len(cells)), dtype=np.int64)
            tmp = out_dir / f"cellSNP.tag.{{tag}}.mtx"
            mmwrite(tmp, mat)
            with tmp.open("rb") as src, gzip.open(out_dir / f"cellSNP.tag.{{tag}}.mtx.gz", "wb") as dst:
                dst.write(src.read())
            tmp.unlink()

for t in (1, 8):
    w = Path({str(tmp_path)!r}) / f"stdin_{{t}}t"
    w.mkdir()
    allele_counting.count_alleles(
        _Runner(),
        w,
        bam={str(bam)!r},
        cell_file={str(cell_file)!r},
        snp_vcf={str(snp_vcf)!r},
        chromosomes=("chr1", "chr2", "chr3"),
        threads=t,
        options=opts,
    )
    m = MeasuredAlleles.from_cellsnp(w / "cellsnp")
    assert len(m.records) == 4
    assert m.read_patterns is not None

p_out = Path({str(tmp_path)!r}) / "stdin_wp.jsonl.gz"
write_patterns(
    p_out,
    {str(bam)!r},
    MeasuredAlleles.from_cellsnp(Path({str(tmp_path)!r}) / "stdin_1t/cellsnp").records,
    {{"c1", "c2"}},
    ("chr1", "chr2", "chr3"),
    opts,
    {shutil.which("samtools")!r},
    threads=2,
)
assert p_out.read_bytes() == MeasuredAlleles.from_cellsnp(Path({str(tmp_path)!r}) / "stdin_1t/cellsnp").read_patterns
"""
    subprocess.run([sys.executable, "-"], input=script, text=True, check=True)
