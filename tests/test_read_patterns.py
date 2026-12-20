import shutil
import subprocess

import h5py
import pytest
from _helpers import count_fixture, make_panel
from _helpers import preprocessing_fixtures as fixtures

from barcodecnv.prep.measured_alleles import MeasuredAlleles, read_layers, write_layers


@pytest.mark.skipif(shutil.which("samtools") is None, reason="requires samtools")
def test_physical_patterns_survive_native_count_and_roundtrip(tmp_path):
    counts, phase = fixtures(tmp_path)
    sam = tmp_path / "reads.sam"
    header = "@HD\tVN:1.6\tSO:coordinate\n@SQ\tSN:chr1\tLN:248956422\n"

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
    output = count_fixture(
        tmp_path,
        ["c2", "c1"],
        "chr1",
        bam=bam,
        target="patterns",
        tags=("XC", "XM"),
        length=1,
        min_count=1,
    )
    m = MeasuredAlleles.from_native(output, cell_ids=["c1", "c2"])
    expected = [
        ["chr1", "c1", "u", "g", [[[0, 0], [1, 1]], [[0, 1]]]],
        ["chr1", "c1", "u", "g2", [[[2, 0]]]],
    ]
    assert list(m.iter_read_patterns()) == expected
    with h5py.File(tmp_path / "layers.h5", "w") as f:
        write_layers(f, m, None)
        restored, _ = read_layers(f)
    assert list(restored.iter_read_patterns()) == expected
    import gzip
    import io
    import json
    from dataclasses import replace

    with gzip.open(io.BytesIO(m.read_patterns)) as stream:
        header = json.loads(stream.readline())
    header["schema"] = "same-alignment-v1"
    with pytest.raises(ValueError, match="schema"):
        replace(m, read_patterns=gzip.compress((json.dumps(header) + "\n").encode()))
    with pytest.raises(ValueError, match="cell set"):
        replace(m, cell_ids=("wrong", "cells"))


@pytest.mark.skipif(shutil.which("samtools") is None, reason="requires samtools")
def test_parallel_native_patterns_preserve_order_and_filters(tmp_path):

    sam = tmp_path / "multi.sam"
    header = (
        "@HD\tVN:1.6\tSO:coordinate\n"
        "@SQ\tSN:chr1\tLN:248956422\n"
        "@SQ\tSN:chr2\tLN:242193529\n"
        "@SQ\tSN:chrM\tLN:16569\n"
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
        + rec("supplementary", "chr1", 100, "G", "c1", "u5", flag=2048)
        + rec("improper_pair", "chr1", 100, "G", "c1", "u6", flag=1)
        + rec("r2", "chr2", 200, "C", "c2", "u2")
        + rec("r2_unselected", "chr2", 200, "T", "other_cell", "u7")
        + rec("rm", "chrM", 50, "A", "c1", "u6")
    )
    bam = tmp_path / "multi.bam"
    subprocess.run(["samtools", "view", "-b", "-o", str(bam), str(sam)], check=True)
    subprocess.run(["samtools", "index", str(bam)], check=True)

    make_panel(tmp_path, [("chr1", 100, "A", "G"), ("chr2", 200, "C", "T")])

    def count(jobs):
        return MeasuredAlleles.from_native(
            count_fixture(
                tmp_path,
                ["c1", "c2"],
                "chr1,chr2",
                bam=bam,
                target=f"p{jobs}",
                jobs=jobs,
                length=1,
                min_count=1,
            )
        )

    serial = count(1)
    assert serial.read_patterns == count(4).read_patterns
    assert list(serial.iter_read_patterns()) == [
        ["chr1", "c1", "u1", "g", [[[0, 0]]]],
        ["chr2", "c2", "u2", "g", [[[1, 0]]]],
    ]
