"""Germline pooling, per-chromosome Beagle phasing, and phasing combination."""

import logging
import shlex
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..io.loading import chromosome
from .preprocessing_checkpoints import Checkpoints, stage_key
from .preprocessing_io import phased_sites_with_source, pooled_vcf, vcf_records
from .preprocessing_settings import ALLELE_DEFAULTS, AllelePreparationOptions
from .tools import CommandError, Commands

LOG = logging.getLogger(__name__)


def phase_chromosome(
    run,
    arguments,
    chrom,
    *,
    window_cm=ALLELE_DEFAULTS.beagle_window_cm,
    retry_window_cm=ALLELE_DEFAULTS.beagle_retry_window_cm,
):
    """Retry sparse/single-position phasing windows up to whole-chromosome span."""
    candidates = [window_cm]
    if retry_window_cm is not None:
        if isinstance(retry_window_cm, (tuple, list)):
            candidates.extend(w for w in retry_window_cm if w > window_cm)
        else:
            candidates.append(retry_window_cm)
            if float(retry_window_cm) < 500.0:
                candidates.append(500.0)

    sparse_messages = (
        "contains no reference markers",
        "java.lang.IllegalArgumentException: Window has only one position:",
    )
    for idx, current_window in enumerate(candidates):
        try:
            run("java", *arguments, f"window={current_window:g}")
            return current_window
        except RuntimeError as exc:
            if idx + 1 >= len(candidates):
                raise
            if isinstance(exc, CommandError):
                argv = exc.argv
                log_path = exc.log
            else:
                lock = getattr(run, "_lock", None)
                if lock is not None:
                    with lock:
                        command = run.history[-1]
                else:
                    command = run.history[-1]
                argv = command["argv"]
                log_path = Path(command["log"])
            header = "$ " + shlex.join(argv) + "\n\n"
            log = log_path.read_text().removeprefix(header)
            if not any(message in log for message in sparse_messages):
                raise
            next_window = candidates[idx + 1]
            LOG.info(
                "Phasing %s: a %g cM window has insufficient markers; retrying at %g cM",
                chrom,
                current_window,
                next_window,
            )
    raise AssertionError("unreachable")


def run_phasing_stage(
    *,
    run: Commands,
    checkpoints: Checkpoints,
    cellsnp: Path,
    chroms: list[str],
    maps: dict[str, Path],
    panels: dict[str, Path],
    beagle_jar: Path,
    allele_settings: AllelePreparationOptions,
    threads: int,
    memory_gb: int,
    seed: int,
    status: dict,
) -> tuple[Path, dict | None]:
    def pool(work):
        present, n = pooled_vcf(
            cellsnp / "cellSNP.base.vcf.gz",
            work / "pooled.vcf",
            set(chroms),
            min_het_af=allele_settings.pooled_min_het_af,
            homo_alt_min_depth=allele_settings.pooled_homo_alt_min_depth,
            max_other=allele_settings.pooled_max_other,
            max_other_fraction=allele_settings.pooled_max_other_fraction,
        )
        run(
            "bcftools",
            "view",
            "-Oz",
            "-o",
            work / "pooled.vcf.gz",
            work / "pooled.vcf",
        )
        run("bcftools", "index", "-t", work / "pooled.vcf.gz")
        return dict(present=present, genotypes=n)

    pooled, summary = checkpoints.run(
        "pooled-genotypes", stage_key("pooled-genotypes"), pool
    )
    present = summary["present"]
    status.update(
        pooled_genotypes=summary["genotypes"],
        skipped_empty_chromosomes=[c for c in chroms if c not in present],
    )
    # Beagle 5.5 phasing depends on its internal nthreads even at fixed
    # seed, so pin each Beagle JVM to nthreads=1 for thread-invariant
    # output and parallelise across chromosomes within memory_gb instead.
    phase_workers = max(1, min(threads, len(present), max(1, memory_gb // 4)))
    worker_memory_gb = max(1, memory_gb // phase_workers)

    def _phase_one(chrom):
        def phase(work, chrom=chrom):
            arguments = [
                f"-Xmx{worker_memory_gb}g",
                "-jar",
                beagle_jar,
                f"gt={pooled / 'pooled.vcf.gz'}",
                f"map={maps[chrom]}",
                f"ref={panels[chrom]}",
                f"out={work / 'phased'}",
                *allele_settings.beagle_arguments(),
                f"chrom={chrom}",
                "nthreads=1",
                f"seed={seed}",
            ]
            window = phase_chromosome(
                run,
                arguments,
                chrom,
                window_cm=allele_settings.beagle_window_cm,
                retry_window_cm=allele_settings.beagle_retry_window_cm,
            )
            product = work / "phased.vcf.gz"
            seen = {chromosome(row[0]) for row in vcf_records(product)}
            if seen != {chrom}:
                raise ValueError(
                    f"Beagle output for {chrom} is empty or contains another chromosome"
                )
            run("bcftools", "index", "-t", product)
            return dict(window_cm=window, memory_gb=worker_memory_gb)

        stage, summary = checkpoints.run(
            f"phase-{chrom}", stage_key("phasing", chromosome=chrom), phase
        )
        return chrom, stage / "phased.vcf.gz", summary["window_cm"]

    if phase_workers > 1:
        with ThreadPoolExecutor(max_workers=phase_workers) as pool_exec:
            phased_results = list(pool_exec.map(_phase_one, present))
    else:
        phased_results = [_phase_one(chrom) for chrom in present]

    products = []
    for chrom, product, window_cm in phased_results:
        status.setdefault("phasing_window_cm", {})[chrom] = window_cm
        products.append(product)

    phased_cache = None

    def combine(work):
        nonlocal phased_cache
        run("bcftools", "concat", "-Oz", "-o", work / "phased.vcf.gz", *products)
        run("bcftools", "index", "-t", work / "phased.vcf.gz")
        phased_cache = phased_sites_with_source(work / "phased.vcf.gz")

    stage, _ = checkpoints.run(
        "combined-phasing", stage_key("combined-phasing"), combine
    )
    return stage / "phased.vcf.gz", phased_cache
