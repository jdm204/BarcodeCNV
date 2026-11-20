import shutil
import subprocess

import h5py
import pytest
from test_preprocessing import fixtures, prepared_args

from barcodecnv.measured_alleles import MeasuredAlleles, read_layers, write_layers
from barcodecnv.preprocessing_settings import AlleleCountingOptions
from barcodecnv.read_patterns import collect_counted_patterns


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
    opts = AlleleCountingOptions(cell_tag="XC", umi_tag="XM", physical_phasing=True)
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

    from barcodecnv.preprocessing import main
    from barcodecnv.read_patterns import FILENAME

    with pytest.raises(ValueError, match="cell set"):
        replace(m, cell_ids=("wrong", "cells"))
    # An old cellSNP directory can be backfilled using the original BAM.
    (counts / FILENAME).unlink()
    args = prepared_args(tmp_path, counts, phase)
    shutil.copyfile(bam, tmp_path / "outs/possorted_genome_bam.bam")
    shutil.copyfile(str(bam) + ".bai", tmp_path / "outs/possorted_genome_bam.bam.bai")
    assert (
        main([*args, "--physical-phasing", "--cell-tag", "XC", "--umi-tag", "XM"]) == 0
    )
    with h5py.File(tmp_path / "output/prepared.h5") as handle:
        backfilled, _ = read_layers(handle)
    assert list(backfilled.iter_read_patterns()) == expected
    assert not (counts / FILENAME).exists()
