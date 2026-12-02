"""Shared cellSNP invocation for labelled and unlabelled cell evidence."""

import subprocess
from pathlib import Path

from ..io.loading import chromosome

# Pre-filter BAMs >= 100 MB to selected cell barcodes & target chromosomes before
# cellSNP and read-pattern scanning; skips overhead on tiny synthetic/test BAMs.
PREFILTER_MIN_BAM_BYTES = 100_000_000


def _prefilter_bam(
    run,
    work,
    *,
    bam,
    cell_file,
    chromosomes,
    threads,
    options,
    min_bam_bytes=None,
):
    """Stream selected cells and chromosomes into a fast-BGZF indexed temp BAM.

    Returns ``(subset_bam, subset_bai)`` or ``(None, None)`` when pre-filtering
    is skipped (tiny BAM, missing cell tag, or unresolved contigs).
    """
    threshold = PREFILTER_MIN_BAM_BYTES if min_bam_bytes is None else min_bam_bytes
    bam_path = Path(bam)
    if (
        not bam_path.is_file()
        or bam_path.stat().st_size < threshold
        or not options.cell_tag
        or options.cell_tag == "None"
    ):
        return None, None
    samtools = getattr(run, "tools", {}).get("samtools")
    if not samtools:
        return None, None
    try:
        header = subprocess.check_output(
            [samtools, "view", "-H", str(bam_path)], text=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None, None
    wanted = {chromosome(c) for c in chromosomes}
    contigs = {}
    for line in header.splitlines():
        if line.startswith("@SQ\t"):
            name = next(
                (tag[3:] for tag in line.split("\t") if tag.startswith("SN:")), None
            )
            if name is None:
                continue
            key = chromosome(name)
            if key in wanted:
                if key in contigs:
                    return None, None
                contigs[key] = name
    ordered = [contigs[chromosome(c)] for c in chromosomes if chromosome(c) in contigs]
    if not ordered:
        return None, None

    sub_bam = Path(work) / "_prefiltered.bam"
    sub_bai = Path(work) / "_prefiltered.bam.bai"
    args = [
        "samtools",
        "view",
        "-@",
        max(1, int(threads)),
        "-b",
        "--output-fmt-option",
        "level=1",
        "-D",
        f"{options.cell_tag}:{cell_file}",
        "-q",
        options.cellsnp_min_mapq,
        "-F",
        options.cellsnp_exclude_flags,
        "--write-index",
        "-o",
        f"{sub_bam}##idx##{sub_bai}",
    ]
    if options.cellsnp_include_flags:
        args.extend(["--rf", options.cellsnp_include_flags])
    args.extend([bam_path, *ordered])
    run(*args)
    return sub_bam, sub_bai


def count_alleles(run, work, *, bam, cell_file, snp_vcf, chromosomes, threads, options):
    sites = work / "sites.vcf.gz"
    targets = ",".join([*chromosomes, *(c.removeprefix("chr") for c in chromosomes)])
    run(
        "bcftools",
        "view",
        "-t",
        targets,
        "-m2",
        "-M2",
        "-v",
        "snps",
        "-Oz",
        "-o",
        sites,
        snp_vcf,
    )
    target = work / "cellsnp"
    target.mkdir()
    sub_bam, sub_bai = _prefilter_bam(
        run,
        work,
        bam=bam,
        cell_file=cell_file,
        chromosomes=chromosomes,
        threads=threads,
        options=options,
    )
    counting_bam = sub_bam if sub_bam is not None else bam
    try:
        run(
            "cellsnp-lite",
            "-s",
            counting_bam,
            "-b",
            cell_file,
            "-O",
            target,
            "-R",
            sites,
            "-p",
            threads,
            "--minMAF",
            options.cellsnp_min_maf,
            "--minCOUNT",
            options.cellsnp_min_count,
            "--minMAPQ",
            options.cellsnp_min_mapq,
            "--minLEN",
            options.cellsnp_min_length,
            "--inclFLAG",
            options.cellsnp_include_flags,
            "--exclFLAG",
            options.cellsnp_exclude_flags,
            "--maxPILEUP",
            options.cellsnp_max_pileup,
            "--maxDEPTH",
            options.cellsnp_max_depth,
            *(["--countORPHAN"] if options.cellsnp_count_orphan else []),
            "--gzip",
            "--cellTAG",
            options.cell_tag,
            "--UMItag",
            options.umi_tag,
        )
        from .read_patterns import collect_counted_patterns

        collect_counted_patterns(
            target,
            counting_bam,
            cell_file,
            chromosomes,
            options,
            run.tools["samtools"],
            threads=threads,
        )
    finally:
        if sub_bam is not None:
            sub_bam.unlink(missing_ok=True)
        if sub_bai is not None:
            sub_bai.unlink(missing_ok=True)
