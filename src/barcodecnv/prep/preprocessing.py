"""Preprocessing arguments shared by the public run and preprocess commands."""

import argparse
from dataclasses import fields
from pathlib import Path

from ..core.genome import DEFAULT_GENOME, supported_genomes
from .preprocessing_settings import ALLELE_DEFAULTS, AllelePreparationOptions
from .reference import add_reference_arguments


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def add_arguments(root):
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
        help="total Beagle heap budget shared across chromosome workers",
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
            root.add_argument(
                flag, type=parser_type, default=default, help=field.metadata.get("help")
            )
    root.add_argument(
        "--phased-vcf",
        type=Path,
        help="reuse a single-donor phased VCF for this donor/build",
    )
    return root
