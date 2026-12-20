"""Shared BAM counting for labelled and unlabelled evidence."""

import os
import shutil
import sys
from pathlib import Path

from ..core.genome import NATIVE_COUNTER_GENOME, canonical_genome_build

ALLELE_COUNTER = "bcnv-allele-counter"


def resolve_counter(configured, genome):
    if canonical_genome_build(genome) != NATIVE_COUNTER_GENOME:
        raise ValueError(f"native counting requires {NATIVE_COUNTER_GENOME}")
    if ALLELE_COUNTER in configured:
        binary = Path(configured[ALLELE_COUNTER]).expanduser().absolute()
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise ValueError(
                f"configured {ALLELE_COUNTER} is not an executable file: {binary}"
            )
        return str(binary)
    # Prefer this checkout or the active Python prefix over another installation.
    checkout = Path(__file__).resolve().parents[3] / "native"
    if (checkout / "Cargo.toml").is_file():
        if binary := shutil.which(
            str(checkout / "target" / "release" / ALLELE_COUNTER)
        ):
            return binary
    if binary := shutil.which(
        str(Path(sys.prefix) / "bin" / ALLELE_COUNTER)
    ) or shutil.which(ALLELE_COUNTER):
        return str(Path(binary).absolute())
    raise ValueError(
        f"BAM counting requires {ALLELE_COUNTER}. Install BarcodeCNV via Conda "
        "or build it with cargo build --manifest-path native/Cargo.toml --locked --release"
    )


def panel_identity(checkpoints, snp_vcf):
    identity = {"sites": checkpoints.identity(snp_vcf)}
    for suffix in (".csi", ".tbi"):
        index = Path(str(snp_vcf) + suffix)
        if index.is_file():
            identity["sites" + suffix] = checkpoints.identity(index)
    return identity


def count_alleles(run, work, *, bam, cell_file, snp_vcf, chromosomes, threads, options):
    run(
        ALLELE_COUNTER,
        bam,
        cell_file,
        snp_vcf,
        work / "counts",
        max(1, int(threads)),
        ",".join(chromosomes),
        options.cell_tag,
        options.umi_tag,
        options.min_mapq,
        options.min_read_length,
        options.min_site_umis,
    )


def checkpointed_counts(run, checkpoints, *, cell_ids, **inputs):
    """Validate the new count files before publication, or load a resumed stage."""
    from .measured_alleles import MeasuredAlleles
    from .preprocessing_checkpoints import stage_key

    measured = None

    def count(work):
        nonlocal measured
        count_alleles(run, work, **inputs)
        measured = MeasuredAlleles.from_native(work / "counts", cell_ids=cell_ids)

    stage, _ = checkpoints.run("counting", stage_key("counting"), count)
    if measured is None:
        measured = MeasuredAlleles.from_native(stage / "counts", cell_ids=cell_ids)
    return measured
