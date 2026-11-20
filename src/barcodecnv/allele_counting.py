"""Shared cellSNP invocation for labelled and unlabelled cell evidence."""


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
    run(
        "cellsnp-lite",
        "-s",
        bam,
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
    if options.physical_phasing:
        from .read_patterns import collect_counted_patterns

        collect_counted_patterns(
            target, bam, cell_file, chromosomes, options, run.tools["samtools"]
        )
