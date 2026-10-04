"""CLI argument parsing and exit codes; orchestration lives in barcodecnv.api."""

import argparse
import logging
import subprocess
from dataclasses import fields, replace
from importlib.metadata import version
from pathlib import Path

import numpy as np

from . import api
from .clone_calling import CLONE_METHODS
from .depth_controls import DepthOptions
from .preprocessing import add_arguments as add_preprocessing_arguments
from .reference import add_reference_arguments


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def outlier_probability(value):
    number = float(value)
    if not np.isfinite(number) or not 0 <= number < 1:
        raise argparse.ArgumentTypeError("must be finite and in [0, 1)")
    return number


EXPRESSION_KEYS = (
    "matrix",
    "anndata",
    "lineage_barcodes",
    "layer",
    "use_raw",
    "gene_id_key",
    "library_size_key",
)


def add_expression_inputs(command, *, required=False, outs=False):
    source = command.add_mutually_exclusive_group(required=required)
    source.add_argument("--matrix", type=Path, help="10x matrix directory or HDF5 file")
    source.add_argument(
        "--anndata", type=Path, help="AnnData .h5ad file (loaded into memory)"
    )
    if outs:
        source.add_argument("--outs", type=Path, help="Cell Ranger outs directory")
    command.add_argument(
        "--lineage-barcodes",
        required=required,
        help="cell/barcode CSV or TSV; with --anndata, an obs column name or existing table path (column takes precedence)",
    )
    counts = command.add_mutually_exclusive_group()
    counts.add_argument(
        "--layer", help="AnnData layer containing raw counts; default X"
    )
    counts.add_argument(
        "--use-raw", action="store_true", help="use AnnData raw.X and raw.var"
    )
    command.add_argument(
        "--gene-id-key", help="AnnData var column of gene IDs; default var_names"
    )
    command.add_argument(
        "--library-size-key",
        help="AnnData obs column of whole-assay totals before gene filtering",
    )


def add_count_inputs(command, *, required=False):
    """Expression inputs and existing annotation/allele tables."""
    add_expression_inputs(command, required=required)
    command.add_argument(
        "--genes",
        required=required,
        type=Path,
        help="gene coordinates CSV/TSV or GTF[.gz]",
    )
    add_reference_arguments(command)
    command.add_argument(
        "--alleles",
        type=Path,
        help="phased per-cell h1/h2 table or Numbat count TSV[.gz]",
    )
    command.add_argument(
        "--genetic-map",
        type=Path,
        help="PLINK map file/directory; otherwise use per-SNP genetic_cm/cM",
    )


def validate_source(args, command_parser):
    """Reject ambiguous/incomplete input modes before reading or writing files."""
    if args.command == "setup":
        return
    source_options = any(getattr(args, key, None) for key in EXPRESSION_KEYS)
    if getattr(args, "input", None) is not None:
        raw = source_options or any(
            getattr(args, key, None) is not None
            for key in (
                "genes",
                "reference",
                "reference_panel",
                "alleles",
                "genetic_map",
            )
        )
        if raw:
            command_parser.error(
                "use either a prepared bundle or count-input options, not both"
            )
        return
    if args.anndata is None and (
        args.layer is not None
        or args.use_raw
        or args.gene_id_key is not None
        or args.library_size_key is not None
    ):
        command_parser.error(
            "--layer, --use-raw, --gene-id-key and --library-size-key require --anndata"
        )
    if args.command in ("run", "preprocess", "fit-reference", "prepare"):
        return
    if args.matrix is None and args.anndata is None:
        command_parser.error(
            "provide a prepared bundle or --matrix/--anndata with --lineage-barcodes and --genes"
        )
    needed = ["lineage_barcodes", "genes"] + (
        ["reference"]
        if args.command == "infer" and args.reference_panel is None
        else []
    )
    missing = [
        "--" + key.replace("_", "-") for key in needed if getattr(args, key) is None
    ]
    if missing:
        command_parser.error("count-input mode requires " + ", ".join(missing))


def add_analysis_options(command, *, inference, seed=True):
    if seed:
        command.add_argument("--seed", type=int, default=42)
    command.add_argument("--permutations", type=positive, default=199)
    command.add_argument("--bin-width", type=positive, default=10_000_000, metavar="BP")
    if not inference:
        return
    command.add_argument(
        "--bootstraps",
        type=positive,
        default=64,
        help="whole-cell grouping replicates (at least 20)",
    )
    command.add_argument(
        "--draws",
        type=positive,
        default=256,
        help="independent CN paths for refinement (unused by depth_spectral and self_expression methods)",
    )
    command.add_argument(
        "--clone-method",
        choices=CLONE_METHODS,
        default=None,
        help="clone calling rule (default: self_expression for counts, mean_profile for dual); depth_spectral uses an experimental Gaussian stopping rule; expression retains the original expression-first method",
    )
    command.add_argument(
        "--model",
        choices=("total-cn-3", "total-cn-6", "haplotype-1", "haplotype-large"),
    )
    command.add_argument(
        "--grouping-bootstraps",
        type=int,
        help="full expression regroupings (default: 64 for expression-only grouping without HF refinement, 0 otherwise); 0 disables, otherwise at least 20",
    )
    command.add_argument(
        "--min-membership-stability",
        type=float,
        default=0.9,
        help="minimum fraction of regroupings returning to the original group (default: 0.9); 0 reports stability without rejecting memberships",
    )
    command.add_argument(
        "--grouping-workers",
        type=positive,
        default=1,
        help="parallel expression regroupings (default: 1; each uses additional memory)",
    )
    command.add_argument("--phase-iterations", type=positive, default=60)
    command.add_argument(
        "--baseline-ploidy",
        type=int,
        choices=(2, 3),
        default=2,
        help="Known expression baseline ploidy (default: 2); gain/loss calls are relative to it.",
    )
    command.add_argument(
        "--depth-family",
        choices=["nb", "pln"],
        default="pln",
        help="NB reference mean or Poisson–lognormal latent reference median (default: pln)",
    )
    command.add_argument(
        "--depth-outlier-probability",
        type=outlier_probability,
        default=DepthOptions().outlier_probability,
        metavar="P",
        help="CN-independent depth outlier probability (default: 0.05); lower for a well-matched reference; 0 disables",
    )
    command.add_argument(
        "--joint-depth-calibration",
        choices=["offset_and_noise", "noise_only"],
        default="offset_and_noise",
        help="calibration for dual joint CN/phase fits (default: offset_and_noise); counts-only remains noise-only",
    )
    command.add_argument(
        "--barcode-phase",
        choices=["conditional", "joint"],
        default="joint",
        help="shared fitted phase approximation or exact per-barcode CN/phase HMM (default: joint)",
    )
    command.add_argument(
        "--skip-signal",
        action="store_true",
        help="omit the separate barcode association diagnostic",
    )
    command.add_argument(
        "--no-cn-refinement", action="store_true", help="omit CN-path group refinement"
    )
    command.add_argument(
        "--no-hf-refinement",
        action="store_true",
        default=None,
        help="omit rolling haplotype-fraction group refinement",
    )


def parser():
    root = argparse.ArgumentParser(
        prog="barcodecnv",
        description="Barcode expression grouping and count-based CN inference.",
    )
    root.add_argument("--version", action="version", version=version("barcodecnv"))
    commands = root.add_subparsers(dest="command", required=True)
    from .resources import add_arguments as add_setup_arguments

    setup_parser = commands.add_parser(
        "setup",
        help="Provision resources required by counts or dual evidence",
    )
    add_setup_arguments(setup_parser)
    setup_parser.add_argument(
        "--evidence", choices=("counts", "dual"), default="counts"
    )
    for name, description in (
        ("run", "End-to-end: counts or BAM+counts to CN inference, tables and plots"),
        ("preprocess", "Prepare counts or dual evidence for later inference"),
    ):
        command = commands.add_parser(name, help=description, description=description)
        add_preprocessing_arguments(command, expression_inputs=False)
        add_expression_inputs(command, required=True, outs=True)
        command.add_argument("--evidence", choices=("counts", "dual"), default="counts")
        command.add_argument("--bam", type=Path)
        command.add_argument(
            "--reuse", type=Path, help="prepared counts to reuse when adding a BAM"
        )
        if name == "run":
            add_analysis_options(command, inference=True, seed=False)
    reference = commands.add_parser(
        "fit-reference",
        help="Fit a normal expression panel and save a reusable profile",
    )
    add_expression_inputs(reference, required=True)
    for option in ("genes", "out"):
        reference.add_argument(
            "--" + option.replace("_", "-"), type=Path, required=True
        )
    add_reference_arguments(reference, required=True, panel_only=True)
    prepare = commands.add_parser(
        "prepare",
        help="Load existing count and annotation tables into a cell-count bundle (no BAM processing)",
    )
    add_count_inputs(prepare, required=True)
    prepare.add_argument(
        "--out",
        required=True,
        type=Path,
        help="new directory for prepared counts, reference fit and provenance",
    )
    for name, description in (
        ("signal", "Test barcode-associated regional signal; no CN inference"),
        (
            "infer",
            "Infer CN and groups from a prepared bundle or existing count tables",
        ),
    ):
        command = commands.add_parser(name, help=description, description=description)
        command.add_argument(
            "input",
            nargs="?",
            type=Path,
            help="prepared cell-counts HDF5 bundle; omit when using --matrix or --anndata",
        )
        add_count_inputs(command)
        command.add_argument(
            "--out",
            required=True,
            type=Path,
            help="new output directory (existing directories are not overwritten)",
        )
        add_analysis_options(command, inference=name == "infer")
    return root


def _options(values, cls):
    return cls(**{f.name: values.pop(f.name) for f in fields(cls) if f.name in values})


def _model(values, kind):
    name = values.pop("model", None) or (
        "total-cn-6" if kind == "counts" else "haplotype-1"
    )
    cls = {
        "total-cn-3": api.TotalCNModel3States,
        "total-cn-6": api.TotalCNModel6States,
        "haplotype-1": api.HaplotypeCNModel1,
        "haplotype-large": api.HaplotypeCNModelLarge,
    }[name]
    return cls(
        baseline_ploidy=values.pop("baseline_ploidy", 2),
        depth_family=values.pop("depth_family", "pln"),
    )


def _expression(values):
    """Read a CLI source once, then use the shared Python expression adapters."""
    source = {key: values.pop(key) for key in EXPRESSION_KEYS}
    path = source.pop("anndata")
    matrix = source.pop("matrix")
    labels = source.pop("lineage_barcodes")
    if path is None:
        return api.from_10x(
            matrix, lineage_barcodes=Path(labels) if labels is not None else None
        )
    import anndata

    adata = anndata.read_h5ad(path)
    if labels is not None and labels not in adata.obs:
        if not Path(labels).is_file():
            raise ValueError(
                f"--lineage-barcodes {labels!r} is neither an AnnData obs column nor an existing table file"
            )
        labels = Path(labels)
    expression = api.from_anndata(adata, lineage_barcodes=labels, **source)
    expression.metadata["path"] = str(path.resolve())
    return expression


def dispatch(command, values):
    """Convert CLI paths/options to the same typed inputs used in notebooks."""
    if command == "setup":
        from .resources import setup

        kind = values.pop("evidence")
        requirements = (
            api.CountsEvidence if kind == "counts" else api.DualEvidence
        ).requirements()
        return setup(**values, requirements=requirements)
    if command in ("fit-reference", "prepare"):
        expression = _expression(values)
        return getattr(api, command.replace("-", "_"))(expression, **values)
    if command in ("infer", "signal"):
        source = values.pop("input")
        out = values.pop("out")
        count_keys = (
            *EXPRESSION_KEYS,
            "genes",
            "reference",
            "reference_panel",
            "alleles",
            "genetic_map",
            "genome",
            "config",
            "reference_method",
            "reference_min_cpm",
            "reference_iterations",
            "reference_bin_genes",
        )
        inputs = {k: values.pop(k) for k in count_keys if k in values}
        if source is not None:
            prepared = api.load_prepared(source)
        else:
            expression = _expression(inputs)
            prepared = api.prepare(expression, **inputs)
        if command == "signal":
            return api.signal(prepared, out=out, **values)
        model = _model(values, prepared.kind)
        return api.infer(
            prepared,
            out=out,
            model=model,
            options=_options(values, api.InferenceOptions),
        )
    kind = values.pop("evidence")
    outs, bam = values.pop("outs"), values.pop("bam")
    if outs is not None:
        if bam is not None:
            raise ValueError("use --outs or --matrix/--anndata with --bam, not both")
        matrix = outs / "filtered_feature_bc_matrix.h5"
        if not matrix.exists():
            matrix = outs / "filtered_feature_bc_matrix"
        values["matrix"] = matrix
        if kind == "dual":
            bam = outs / "possorted_genome_bam.bam"
    if kind == "counts" and bam is not None:
        raise ValueError("--bam requires --evidence dual")
    if kind == "dual" and bam is None:
        raise ValueError("--evidence dual requires --bam or --outs")
    counts = api.CountsEvidence(_expression(values), genome=values.pop("genome"))
    evidence = (
        counts if kind == "counts" else api.DualEvidence(counts, api.BamSource(bam))
    )
    model = _model(values, kind) if command == "run" else None
    chromosomes = values.pop("chromosomes")
    if chromosomes is not None:
        values["chromosomes"] = tuple(chromosomes.split(","))
    seed = values.get("seed", 42)
    preprocess_options = _options(values, api.PreprocessingOptions)
    if command == "run":
        values["seed"] = seed
        inference = _options(values, api.InferenceOptions)
        api._model_for(evidence, model, inference)
    from .preprocessing import discover_config

    config = discover_config(values.pop("config"))
    resources = api.load_resources(config) if config else None
    overrides = {
        k: values.pop(k)
        for k in ("genes", "snp_vcf", "genetic_map", "phasing_panel", "beagle_jar")
    }
    overrides = {k: v for k, v in overrides.items() if v is not None}
    if resources is not None:
        resources = replace(resources, **overrides)
    elif "genes" in overrides:
        resources = api.Resources.from_paths(**overrides)
    reuse = values.pop("reuse")
    reuse = api.load_prepared(reuse) if reuse is not None else None
    if command == "preprocess":
        return api.preprocess(
            evidence,
            resources=resources,
            reuse=reuse,
            options=preprocess_options,
            **values,
        )
    return api.run_pipeline(
        evidence,
        model=model,
        resources=resources,
        reuse=reuse,
        preprocessing=preprocess_options,
        inference=inference,
        **values,
    )


def main(argv=None):
    command_parser = parser()
    args = command_parser.parse_args(argv)
    validate_source(args, command_parser)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    values = vars(args).copy()
    command = values.pop("command")
    for flag in ("cn_refinement", "hf_refinement"):
        if "no_" + flag in values:
            value = values.pop("no_" + flag)
            values[flag] = None if value is None else not value
    try:
        dispatch(command, values)
    except (
        ValueError,
        OSError,
        RuntimeError,
        KeyError,
        ArithmeticError,
        subprocess.SubprocessError,
    ) as error:
        logging.getLogger("barcodecnv").error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
