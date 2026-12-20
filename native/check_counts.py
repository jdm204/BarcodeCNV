"""Differential checks against the pinned cellSNP-lite and BarcodeCNV defaults."""

import argparse
import gzip
import io
import json
import re
import subprocess
import tempfile
from itertools import zip_longest
from pathlib import Path
from random import Random

from scipy.io import mmread

from barcodecnv.core.genome import HG38_SPEC
from barcodecnv.prep.allele_counting import (
    ALLELE_COUNTER,
    count_alleles,
    resolve_counter,
)
from barcodecnv.prep.measured_alleles import MeasuredAlleles
from barcodecnv.prep.preprocessing_io import vcf_records
from barcodecnv.prep.preprocessing_settings import AlleleCountingOptions
from barcodecnv.prep.tools import Commands

OPTIONS = AlleleCountingOptions()


def fixture(root, options=OPTIONS):
    """Use isolated edge cases followed by dense, overlapping alignments."""
    bam = root / "input.bam"
    panel = root / "panel.vcf.gz"
    cells = root / "cells"
    cells.write_text("TTTT\nAAAA\nGGGG\n")
    length = HG38_SPEC.chrom_lengths["chr1"]
    sam = ["@HD\tVN:1.6\tSO:coordinate", f"@SQ\tSN:chr1\tLN:{length}"]
    vcf = [
        "##fileformat=VCFv4.2",
        f"##contig=<ID=chr1,length={length}>",
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
    ]
    labels = {}

    def case(label, *reads, anchor=True, extra=False):
        start = 100 * (len(labels) + 1)
        pos = start + 10
        labels[pos] = label
        for site in [pos, pos + 2] if extra else [pos]:
            vcf.append(f"chr1\t{site}\trs{site}\tA\tG\t.\t.\t.")
        if anchor:
            reads = (*reads, dict(base="A", umi="GGGG"))
        for r in reads:
            cigar = r.get("cigar", "40M")
            length = sum(int(n) for n in re.findall(r"(\d+)[MIS=X]", cigar))
            sequence = r.get("base", "G") * length
            qual = r.get("qual", "I") * length if r.get("qual") != "*" else "*"
            tags = "".join(
                f"\t{k}:Z:{v}"
                for k, v in [
                    ("CB", r.get("cell", "AAAA")),
                    ("UB", r.get("umi", "ACGT")),
                    ("GX", r.get("gene", "G1")),
                ]
                if v is not None
            )
            sam.append(
                f"r{len(sam)}\t{r.get('flag', 0)}\tchr1\t{start}\t{r.get('mapq', 60)}\t{cigar}\t*\t0\t0\t{sequence}\t{qual}{tags}"
            )

    cigars = [
        "29M",
        "30M",
        "20M20S",
        "10S30M",
        "10M1D29M",
        "10M1N29M",
        "5M1D24M",
        "5M30N25M",
        "5M1I24M",
        "30=",
        "30X",
        "10M10=10X",
        "10M30N19M",
        "10M30N20M",
        "10M1I20M",
    ]
    for cigar in cigars:
        case(cigar, dict(cigar=cigar))
    for flag in (1, 3, 256, 512, 1024, 2048):
        case(f"flag {flag}", dict(flag=flag))
    for key, values in dict(
        qual=["!", "*", "4", "5"],
        base=["N", "T", "C"],
        mapq=[19, 20],
        cell=[None, "CCCC", "TTTT"],
        umi=[None, "", "NNNN"],
    ).items():
        for value in values:
            case(f"{key} {value}", {key: value})
    case("first REF", dict(base="A", qual="!"), {}, {}, extra=True)
    case("first ALT", {}, dict(base="A"), dict(base="A"), extra=True)
    case("first OTH", dict(base="T"), {}, {})
    case("first N", dict(base="N"), {})
    case("first deleted", dict(cigar="10M1D30M"), {})
    case("first skipped", dict(cigar="10M1N30M"), {})
    case("first short", dict(cigar="15M"), {})
    case("two OTH", dict(base="C"), dict(base="T", umi="CCCC"), anchor=False)
    case("same UMI across cells", {}, dict(cell="TTTT"), anchor=False)
    case("same UMI across genes", {}, dict(gene="G2"), anchor=False)
    case(
        "several sites",
        dict(cigar="10M1I30M"),
        dict(cigar="10M2D30M", umi="CCTT"),
        dict(cell="TTTT", gene=None),
        extra=True,
    )
    case("other cell", dict(cell="TTTT", base="T"))
    case("distant splice", dict(cigar="6M6N26M"), extra=True)
    case("printed tags", dict(gene='a"b\\c'), extra=True)
    case(
        "short counted only in patterns",
        dict(cigar="20M20S", umi="CACA"),
        {},
        extra=True,
    )
    case("single", {}, anchor=False)
    case("none", anchor=False)
    # Non-constant bases and qualities expose query-offset mistakes. Reusing a
    # small UMI pool also exercises first-observation ties and distant splices.
    rng = Random(20261220)
    cigars.extend(["15M200N15M", "1H15M2I1M5D10M5=1X2S1H", "4S30M5S"])
    # Put the dense reads across the production split. No test-only cuts.
    cut = sum(HG38_SPEC.centromere_map["chr1"]) // 2
    for start in range(cut - 500, cut + 500):
        if start % 2 == 0:
            vcf.append(f"chr1\t{start}\t.\tA\tG\t.\t.\t.")
        for _ in range(4):
            cigar = rng.choice(cigars)
            length = sum(int(n) for n in re.findall(r"(\d+)[MIS=X]", cigar))
            seq = "".join(rng.choices("ACGTN", k=length))
            qual = "".join(rng.choices("!45I", k=length))
            flag = rng.choice([0, 0, 0, 0, 16, 1024, 2048, 3, 1, 256, 512])
            cb = rng.choice(["AAAA", "TTTT", "GGGG", "CCCC"])
            umi = rng.choice(["CCTT", "CTTC", "TCCT", "AGTT", "CCAA", "TGCA", "AATT"])
            gx = rng.choice(["G1", "G2"])
            sam.append(
                f"r{len(sam)}\t{flag}\tchr1\t{start}\t20\t{cigar}\t*\t0\t0\t{seq}\t{qual}\tCB:Z:{cb}\tUB:Z:{umi}\tGX:Z:{gx}"
            )

    sam = [
        line.replace("CB:Z:", options.cell_tag + ":Z:").replace(
            "UB:Z:", options.umi_tag + ":Z:"
        )
        for line in sam
    ]
    subprocess.run(
        ["samtools", "view", "-bo", bam, "-"],
        input="\n".join(sam) + "\n",
        text=True,
        check=True,
    )
    subprocess.run(["samtools", "index", bam], check=True)
    with panel.open("wb") as out:
        subprocess.run(
            ["bgzip", "-c"],
            input="\n".join(vcf) + "\n",
            text=True,
            stdout=out,
            check=True,
        )
    subprocess.run(["tabix", "-p", "vcf", panel], check=True)


def cellsnp(bam, cells, panel, out, options):
    command = [
        "cellsnp-lite",
        "-s",
        bam,
        "-b",
        cells,
        "-O",
        out,
        "-R",
        panel,
        "-p",
        "1",
        "--minMAF",
        "0",
        "--minCOUNT",
        options.min_site_umis,
        "--minMAPQ",
        options.min_mapq,
        "--minLEN",
        options.min_read_length,
        "--inclFLAG",
        "0",
        "--exclFLAG",
        "772",
        "--maxDEPTH",
        "0",
        "--gzip",
        "--cellTAG",
        options.cell_tag,
        "--UMItag",
        options.umi_tag,
    ]
    result = subprocess.run(list(map(str, command)), capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr)


FINAL = ("sites.vcf.gz", "counts.bin.gz", "patterns.bin.gz")


def check_outputs(out, reference, *, check_patterns=True):
    if {path.name for path in out.iterdir()} != set(FINAL):
        raise ValueError(f"unexpected files in {out}")
    actual = MeasuredAlleles.from_native(out)
    # An independent comparison to cellSNP-lite stays in this developer check.
    # These reference files are never inputs to the BarcodeCNV pipeline.
    samples = (reference / "cellSNP.samples.tsv").read_text().splitlines()
    sites = vcf_records(reference / "cellSNP.base.vcf.gz")
    if tuple(samples) != actual.cell_ids or any(
        tuple(a) != tuple(b)
        for a, b in zip_longest(sites, actual.records, fillvalue=())
    ):
        raise ValueError("sample names or variant records differ")
    for name, counts in (
        ("AD", actual.alt),
        ("DP", actual.ref + actual.alt),
        ("OTH", actual.other),
    ):
        path = reference / f"cellSNP.tag.{name}.mtx"
        expected = mmread(path if path.exists() else str(path) + ".gz", spmatrix=False)
        if expected.shape != counts.shape or (counts != expected).nnz:
            raise ValueError(f"{name} counts differ")
    if check_patterns:
        with gzip.open(reference / "barcodecnv.read-patterns.jsonl.gz") as archive:
            with gzip.open(io.BytesIO(actual.read_patterns)) as file:
                meta = json.loads(file.readline())
            saved = json.loads(archive.readline())
            del saved["schema"], meta["schema"]
            if meta != saved:
                raise ValueError("pattern metadata differ")
            for i, (record, line) in enumerate(
                zip_longest(actual.iter_read_patterns(), archive)
            ):
                if (
                    record is None
                    or json.dumps(record, separators=(",", ":")).encode() + b"\n"
                    != line
                ):
                    raise ValueError(f"pattern record {i} differs")
    return actual


BINARY = Path(__file__).parent / "target/release" / ALLELE_COUNTER


def run_native(bam, cells, panel, out, jobs, *, chromosomes=None, time_file=None):
    command = [
        BINARY,
        bam,
        cells,
        panel,
        out,
        str(jobs),
        ",".join(chromosomes or HG38_SPEC.dual_chromosomes),
        "CB",
        "UB",
        "20",
        "30",
        "2",
    ]
    if time_file is not None:
        command = ["/usr/bin/time", "-o", time_file, "-f", "%M %U %S", *command]
    subprocess.run(command, check=True)


def count_from_python(root, bam, cells, panel, jobs, chromosomes, options=OPTIONS):
    work = root / "native"
    work.mkdir()
    tools = {ALLELE_COUNTER: resolve_counter({ALLELE_COUNTER: BINARY}, "hg38")}
    run = Commands(tools, work)
    count_alleles(
        run,
        work,
        bam=bam,
        cell_file=cells,
        snp_vcf=panel,
        chromosomes=chromosomes,
        threads=jobs,
        options=options,
    )
    if len(run.history) != 1 or run.history[0]["argv"][0] != str(BINARY.absolute()):
        raise ValueError("expected one native counting invocation")
    return work / "counts"


def synthetic(root, options):
    fixture(root, options)
    bam, panel = root / "input.bam", root / "panel.vcf.gz"
    cells = root / "cells"
    chroms = ["chr1"]
    ref = root / "cellsnp"
    cellsnp(bam, cells, panel, ref, options)
    out = count_from_python(root, bam, cells, panel, 2, chroms, options)
    data = check_outputs(out, ref, check_patterns=False)
    if {row[0] for row in data.iter_read_patterns()} != set(chroms):
        raise ValueError("incomplete physical patterns")
    print(
        "Matched cellSNP-lite counts and verified native pattern decoding", flush=True
    )


def inputs(day):
    prep = Path("scratch/germline_snp_check/runs/release01") / ("wm_" + day) / "prep"
    bam = (
        Path("../barcodecnv-paper/data/watermelon_pc9")
        / day
        / "outs/possorted_genome_bam.bam"
    )
    cells = prep / "cell_barcodes.txt"
    (panel,) = Path("scratch/germline_snp_check/release").glob("*.vcf.gz")
    return bam, cells, panel, prep / "checkpoints/counting/cellsnp"


def watermelon(root, day, jobs):
    bam, cells, panel, ref = inputs(day)
    out = count_from_python(root, bam, cells, panel, jobs, HG38_SPEC.dual_chromosomes)
    check_outputs(out, ref)
    print(f"{day} matched every sample, site, count and read pattern", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watermelon", nargs="+", choices=["day0", "day3"])
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.watermelon:
        for sample in args.watermelon:
            with tempfile.TemporaryDirectory() as tmp:
                watermelon(Path(tmp), sample, args.jobs)
    else:
        for options in (
            OPTIONS,
            AlleleCountingOptions(
                cell_tag="XC",
                umi_tag="XM",
                min_mapq=25,
                min_read_length=31,
                min_site_umis=1,
            ),
            AlleleCountingOptions(min_mapq=10, min_read_length=15, min_site_umis=3),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                synthetic(Path(tmp), options)
