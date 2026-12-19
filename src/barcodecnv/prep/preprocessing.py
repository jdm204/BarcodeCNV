"""CLI parser/entry point and backwards-compatible facade for preprocessing modules."""

import argparse
import logging
import shutil
import sys
from dataclasses import fields
from pathlib import Path

from ..core.genome import DEFAULT_GENOME, supported_genomes
from ..io.software_identity import software_identity
from .bam_pipeline import BamPreparation, preprocess_bam
from .phasing import phase_chromosome
from .preprocessing_checkpoints import Checkpoints
from .preprocessing_settings import ALLELE_DEFAULTS, AllelePreparationOptions
from .reference import add_reference_arguments
from .tools import (
    CommandError,
    Commands,
    discover_config,
    provenance,
    resolve_outs_paths,
    resolve_resource,
    resolve_tools,
    write_json,
)

__all__ = [
    "BamPreparation",
    "Checkpoints",
    "CommandError",
    "Commands",
    "add_arguments",
    "discover_config",
    "main",
    "parser",
    "phase_chromosome",
    "positive",
    "preprocess_bam",
    "provenance",
    "resolve_outs_paths",
    "resolve_resource",
    "resolve_tools",
    "shutil",
    "software_identity",
    "write_json",
]

LOG = logging.getLogger(__name__)


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def add_arguments(root, *, expression_inputs=True):
    """Shared options for preprocess, end-to-end run and the legacy entry point."""
    if expression_inputs:
        root.add_argument(
            "--outs",
            type=Path,
            help="Cell Ranger outs directory (one donor)",
        )
        root.add_argument(
            "--lineage-barcodes",
            type=Path,
            required=True,
            help="cell/barcode CSV or TSV; aliases cell_barcode/lineage_barcode",
        )
    add_reference_arguments(root, required=False, genome=False)
    root.add_argument(
        "--out",
        type=Path,
        required=True,
        help="output directory; use --resume for a validated existing workspace",
    )
    root.add_argument(
        "--config",
        type=Path,
        help="tools/resources JSON; default discovered from barcodecnv setup",
    )
    root.add_argument(
        "--genes", type=Path, help="GTF or gene coordinates; overrides config"
    )
    root.add_argument("--snp-vcf", type=Path, help="common SNP sites; overrides config")
    root.add_argument(
        "--genetic-map",
        type=Path,
        help="directory of chromosome PLINK maps; overrides config",
    )
    root.add_argument(
        "--phasing-panel",
        type=Path,
        help="directory of chromosome bref3 files; overrides config",
    )
    root.add_argument("--beagle-jar", type=Path, help="Beagle jar; overrides config")
    root.add_argument(
        "--genome",
        choices=list(supported_genomes()),
        default=DEFAULT_GENOME,
        help="provisioned genome build (must match inputs and resources)",
    )
    root.add_argument(
        "--chromosomes",
        default=None,
        help="comma-separated chromosomes; default configured set or 1..22,X",
    )
    root.add_argument(
        "--resume",
        action="store_true",
        help="resume a validated preprocessing workspace",
    )
    root.add_argument("--threads", type=positive, default=8)
    root.add_argument(
        "--memory-gb",
        type=positive,
        default=12,
        help="Beagle Java heap; chromosomes run sequentially",
    )
    root.add_argument("--seed", type=int, default=42)

    def optional_float(value):
        return None if value.lower() in ("none", "auto") else float(value)

    def optional_int(value):
        return None if value.lower() in ("none", "auto") else int(value)

    for field in fields(AllelePreparationOptions):
        default = getattr(ALLELE_DEFAULTS, field.name)
        flag = "--" + field.name.replace("_", "-")
        if isinstance(default, bool):
            root.add_argument(
                flag, action=argparse.BooleanOptionalAction, default=default
            )
        else:
            parser_type = (
                optional_float
                if field.name
                in (
                    "beagle_error",
                    "beagle_retry_window_cm",
                    "pooled_max_other_fraction",
                )
                else optional_int
                if field.name == "pooled_max_other"
                else type(default)
            )
            root.add_argument(flag, type=parser_type, default=default)
    root.add_argument(
        "--cellsnp-dir",
        type=Path,
        help="reuse existing cellSNP counts for EXACTLY these cells and BAM; caller asserts provenance",
    )
    root.add_argument(
        "--phased-vcf",
        type=Path,
        help="reuse a single-donor phased VCF for this donor/build",
    )
    return root


def parser():
    return add_arguments(argparse.ArgumentParser(description=__doc__))


def main(argv=None):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parser().parse_args(argv)
    try:
        preprocess_bam(**vars(args))
    except (ValueError, OSError, RuntimeError) as exc:
        LOG.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
