"""CLI argument parsing and exit codes; orchestration lives in barcodecnv.api."""

import argparse
import logging
import os
import subprocess
import sys
from dataclasses import fields, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import api
from .core.genome import DEFAULT_GENOME, supported_genomes
from .io.fs import package_version, publish_staged_file
from .prep.preprocessing import add_arguments as add_preprocessing_arguments
from .prep.reference import add_reference_arguments
from .prep.tools import discover_config, resolve_outs_paths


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


def greater_than_one(value):
    number = float(value)
    if not np.isfinite(number) or number <= 1:
        raise argparse.ArgumentTypeError("must be finite and greater than 1")
    return number


EXPRESSION_KEYS = (
    "matrix",
    "anndata",
    "lineage_barcodes",
    "layer",
    "use_raw",
    "gene_id_key",
    "library_size_key",
    "filters",
    "gene_prefix",
    "na_barcodes",
    "min_barcode_cells",
)


def _parse_obs_filters(
    filters: list[str] | None,
) -> dict[str, str | list[str]] | None:
    if not filters:
        return None
    filter_obs: dict[str, str | list[str]] = {}
    for spec in filters:
        if "=" not in spec:
            raise ValueError(f"invalid --filter {spec!r}; expected col=val1,val2")
        col, raw_vals = spec.split("=", 1)
        col = col.strip()
        vals = [v.strip() for v in raw_vals.split(",") if v.strip()]
        if not col or not vals:
            raise ValueError(f"invalid --filter {spec!r}; expected col=val1,val2")
        existing = filter_obs.get(col)
        if existing is None:
            combined = list(dict.fromkeys(vals))
        else:
            prev = [existing] if isinstance(existing, str) else list(existing)
            combined = list(dict.fromkeys([*prev, *vals]))
        filter_obs[col] = combined[0] if len(combined) == 1 else combined
    return filter_obs


def _parse_na_barcodes(specs: list[str] | None) -> tuple[str, ...] | None:
    if not specs:
        return None
    tokens: list[str] = []
    for spec in specs:
        parts = [v.strip() for v in spec.split(",") if v.strip()]
        if not parts:
            raise ValueError(
                f"invalid --na-barcodes {spec!r}; expected nonempty comma-separated barcode labels"
            )
        tokens.extend(parts)
    return tuple(dict.fromkeys(tokens))


def add_expression_inputs(
    command, *, required=False, require_barcodes=None, outs=False
):
    if require_barcodes is None:
        require_barcodes = required
    source = command.add_mutually_exclusive_group(required=required)
    source.add_argument("--matrix", type=Path, help="10x matrix directory or HDF5 file")
    source.add_argument(
        "--anndata", type=Path, help="AnnData .h5ad file (loaded into memory)"
    )
    if outs:
        source.add_argument("--outs", type=Path, help="Cell Ranger outs directory")
    command.add_argument(
        "--lineage-barcodes",
        required=require_barcodes,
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
    command.add_argument(
        "--filter",
        dest="filters",
        action="append",
        help="repeatable AnnData obs filter formatted as col=val1,val2",
    )
    command.add_argument(
        "--gene-prefix",
        help="retain AnnData genes starting with this prefix and strip it (e.g. GRCh38-)",
    )
    command.add_argument(
        "--na-barcodes",
        action="append",
        help="comma-separated or repeatable barcode sentinel labels to skip as unbarcoded (e.g. NA,unassigned)",
    )
    command.add_argument(
        "--min-barcode-cells",
        type=positive,
        default=None,
        help="minimum retained cells per lineage barcode (default: 1, no filtering)",
    )


def add_count_inputs(
    command, *, required=False, include_reference=True, include_alleles=True
):
    """Expression inputs and existing annotation/allele tables."""
    add_expression_inputs(command, required=required)
    command.add_argument(
        "--genes",
        required=required,
        type=Path,
        help="gene coordinates CSV/TSV or GTF[.gz]",
    )
    command.add_argument(
        "--config",
        type=Path,
        help="resources config.json (supplies gene annotation and installed panels)",
    )
    if include_reference:
        add_reference_arguments(command)
    if include_alleles:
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
    if args.command in ("setup", "build-panel", "assign-cells"):
        return
    source_options = any(getattr(args, key, None) for key in EXPRESSION_KEYS)
    if getattr(args, "input", None) is not None:
        disallowed = (
            ("alleles", "genetic_map")
            if args.command == "infer"
            else (
                "genes",
                "config",
                "alleles",
                "genetic_map",
                "reference",
                "reference_panel",
            )
        )
        raw = source_options or any(
            getattr(args, key, None) is not None for key in disallowed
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
        or getattr(args, "filters", None) is not None
        or getattr(args, "gene_prefix", None) is not None
    ):
        command_parser.error(
            "--layer, --use-raw, --gene-id-key, --library-size-key, --filter and --gene-prefix require --anndata"
        )
    if args.command == "fit-reference":
        if args.genes is None and args.config is None:
            command_parser.error("fit-reference requires --genes or --config")
        return
    if args.command in (
        "run",
        "preprocess",
        "collect-cells",
    ):
        return
    if args.matrix is None and args.anndata is None:
        command_parser.error(
            "provide a prepared bundle or --matrix/--anndata with --lineage-barcodes and --genes"
        )
    missing = []
    if args.lineage_barcodes is None:
        missing.append("--lineage-barcodes")
    if args.genes is None and getattr(args, "config", None) is None:
        missing.append("--genes")
    if missing:
        command_parser.error("count-input mode requires " + ", ".join(missing))


def add_analysis_options(command, *, inference, seed=True):
    if not inference:
        if seed:
            command.add_argument("--seed", type=int, default=42)
        command.add_argument("--permutations", type=positive, default=199)
        command.add_argument(
            "--bin-width", type=positive, default=10_000_000, metavar="BP"
        )
        return
    # Preserve explicit flags so conflicting choices cannot be silently discarded.
    command = command.add_argument_group(
        "inference options", argument_default=argparse.SUPPRESS
    )
    if seed:
        command.add_argument("--seed", type=int)
    command.add_argument(
        "--likelihood-threads",
        type=positive,
        help="PLN integration workers (default: 8; capped by NUMBA_NUM_THREADS)",
    )
    command.add_argument(
        "--focal-candidates",
        type=int,
        help="rank this many observed gaps per segment for extra focal boundary proposals (default 32 for allele-only discovery, 0 otherwise)",
    )
    command.add_argument(
        "--search-threads",
        type=positive,
        help="parallel workers for shared-boundary search (default: 8)",
    )
    command.add_argument(
        "--calibration-checkpoint",
        help="restartable counts or dual offset/noise objective cache; with --out a sidecar is saved automatically",
    )
    command.add_argument(
        "--boundary-penalty",
        type=float,
        help="cohort complexity penalty per shared genomic cut (default: 5.0)",
    )
    command.add_argument(
        "--learn-reset-probabilities",
        action=argparse.BooleanOptionalAction,
        help="profile per-cut CN redraw strengths (default: enabled)",
    )
    command.add_argument(
        "--centromere-policy",
        choices=("include", "mask", "split"),
        help="centromere handling for shared boundaries (default: include)",
    )
    command.add_argument(
        "--model",
        choices=("total-cn-3", "total-cn-6", "haplotype-1", "haplotype-large"),
    )
    command.add_argument(
        "--calibration-iterations",
        type=positive,
        help="maximum Stage 1 calibration EM iterations (default: 60)",
    )
    command.add_argument(
        "--shared-phase",
        action=argparse.BooleanOptionalAction,
        help="integrate shared phase for fixed-tree reporting and placement (default: enabled)",
    )
    command.add_argument("--baseline-ploidy", type=int, choices=(2, 3, 4))
    command.add_argument("--depth-family", choices=("nb", "pln"))
    command.add_argument(
        "--depth-outlier-probability",
        type=outlier_probability,
        help="CN-independent gene outlier probability (default: 0.30 in Stage-1 boundary search, 0.05 in Layer-1 segment evidence)",
    )
    command.add_argument(
        "--joint-depth-calibration",
        choices=("auto", "offset_and_noise", "noise_only"),
        help="counts and dual depth calibration: auto uses noise_only for self-reference and offset_and_noise for external reference (default: auto)",
    )
    command.add_argument(
        "--reference-mode",
        choices=("auto", "external", "self"),
        help="expression reference policy: auto falls back to cohort self-reference on severe mismatch (default: auto)",
    )
    command.add_argument(
        "--placement-odds",
        type=greater_than_one,
        help="minimum leave-one-out Bayes factor for single-clone assignment vs clade/abstention (default: 10.0)",
    )
    command.add_argument(
        "--grouping-structure",
        choices=("tree", "flat"),
        help="clone grouping structure: unrooted F81 clone tree or flat mixture (default: tree)",
    )
    command.add_argument(
        "--sex",
        choices=("auto", "male", "female"),
        help="donor sex policy for chrX PAR/XCI and chrY handling (default: auto)",
    )
    command.add_argument(
        "--save-segmentation",
        action=argparse.BooleanOptionalAction,
        help="also export Stage-1 shared-boundary tables under segmentation/ (default: disabled)",
    )
    command.add_argument(
        "--snapshot",
        dest="save_snapshot",
        action=argparse.BooleanOptionalAction,
        help="save reloadable Python snapshot under snapshot/ (default: enabled)",
    )


def parser():
    root = argparse.ArgumentParser(
        prog="barcodecnv",
        description="Barcode expression grouping and count-based CN inference.",
    )
    root.add_argument("--version", action="version", version=package_version())
    commands = root.add_subparsers(dest="command", required=True)
    from .prep.resources import add_arguments as add_setup_arguments

    setup_parser = commands.add_parser(
        "setup",
        help="Provision resources required by counts or dual evidence",
    )
    add_setup_arguments(setup_parser)
    setup_parser.add_argument(
        "--evidence", choices=("counts", "dual"), default="counts"
    )
    collection = commands.add_parser(
        "collect-cells",
        help="Collect per-cell evidence without requiring lineage labels",
    )
    add_expression_inputs(collection, outs=True)
    collection.add_argument("--evidence", choices=("counts", "dual"), default="counts")
    collection.add_argument("--bam", type=Path)
    collection.add_argument(
        "--cells",
        type=Path,
        help="Optional exact cell IDs, one per line without a header",
    )
    collection.add_argument(
        "--cellsnp-dir",
        type=Path,
        help="Existing counts for exactly the selected cells",
    )
    collection.add_argument(
        "--phased-vcf",
        type=Path,
        help="Optional existing same-donor phase; never refitted",
    )
    collection.add_argument("--config", type=Path)
    collection.add_argument("--out", type=Path, required=True)
    collection.add_argument("--resume", action="store_true")
    collection.add_argument(
        "--genome", choices=supported_genomes(), default=DEFAULT_GENOME
    )
    collection.add_argument(
        "--chromosomes",
        default=None,
        help="comma-separated chromosomes for dual counting (default: genome default)",
    )
    collection.add_argument("--threads", type=positive, default=8)
    from .prep.preprocessing_settings import AlleleCountingOptions

    defaults = AlleleCountingOptions()
    for item in fields(AlleleCountingOptions):
        default = getattr(defaults, item.name)
        kwargs = {"default": default}
        if isinstance(default, bool):
            kwargs["action"] = argparse.BooleanOptionalAction
        else:
            kwargs["type"] = type(default)
        collection.add_argument("--" + item.name.replace("_", "-"), **kwargs)
    assign = commands.add_parser(
        "assign-cells",
        help="Assign unbarcoded cells to clones from an established grouping",
    )
    assign.add_argument(
        "--results",
        type=Path,
        required=True,
        help="inference results directory (barcodecnv run or infer output)",
    )
    assign.add_argument(
        "--prepared",
        type=Path,
        default=None,
        help="prepared.h5 bundle (auto-discovered from <results>/preprocessing/prepared.h5 for run outputs)",
    )
    assign.add_argument(
        "--cell-evidence",
        type=Path,
        required=True,
        help="target PreparedCellEvidence directory or cell_evidence.h5 from collect-cells",
    )
    assign.add_argument(
        "--out",
        type=Path,
        required=True,
        help="new output directory for assignment.h5 and assignments.tsv",
    )
    assign.add_argument(
        "--cells",
        type=Path,
        default=None,
        help="optional exact target cell IDs file, one per line without a header; defaults to all non-training cells in --cell-evidence",
    )
    assign.add_argument(
        "--decision",
        choices=("selective", "maximum_score"),
        default="selective",
        help="selective runs barcode-held-out calibration; maximum_score assigns every target cell",
    )
    assign.add_argument(
        "--channel",
        choices=("auto", "expression", "allele", "joint"),
        default="auto",
    )
    assign.add_argument(
        "--pooling",
        choices=("barcode", "cell"),
        default="barcode",
    )
    assign.add_argument(
        "--prior",
        choices=("uniform", "cell_frequency"),
        default="uniform",
    )
    assign.add_argument("--discriminant-l2", type=float, default=0.01)
    assign.add_argument(
        "--max-error",
        type=float,
        default=0.05,
        help="maximum empirical held-out error rate for selective calibration",
    )
    assign.add_argument(
        "--min-cells",
        type=positive,
        default=20,
        help="minimum accepted held-out cells per clone for selective calibration",
    )
    assign.add_argument(
        "--min-barcodes",
        type=positive,
        default=2,
        help="minimum correctly represented held-out barcodes per clone",
    )
    assign.add_argument(
        "--ood-mode",
        choices=("auto", "expression_fit", "chrom_fit", "allele_fit", "none"),
        default="auto",
    )
    assign.add_argument("--ood-quantile", type=float, default=0.95)
    assign.add_argument(
        "--n-folds",
        type=int,
        default=10,
        help="barcode CV folds for selective calibration (0 for exact leave-one-barcode-out)",
    )
    assign.add_argument("--seed", type=int, default=0)
    assign.add_argument(
        "--anndata-in",
        type=Path,
        default=None,
        help="optional input .h5ad to annotate with clone assignments",
    )
    assign.add_argument(
        "--anndata-out",
        type=Path,
        default=None,
        help="output path for annotated .h5ad (required with --anndata-in)",
    )
    assign.add_argument(
        "--anndata-key",
        default="barcodecnv",
        help="prefix key for AnnData obs/obsm/uns annotation",
    )
    for name, description in (
        ("run", "End-to-end: counts or BAM+counts to CN inference, tables and plots"),
        ("preprocess", "Prepare counts or dual evidence for later inference"),
    ):
        command = commands.add_parser(name, help=description, description=description)
        add_preprocessing_arguments(command, expression_inputs=False)
        command.add_argument(
            "--ploidy-bin-width",
            type=positive,
            default=100_000_000,
            help="HF ploidy voting bin width in bp (dual preprocessing only)",
        )
        paralog_defaults = api.ParalogOptions()
        command.add_argument(
            "--collapse-paralogs",
            action=argparse.BooleanOptionalAction,
            default=paralog_defaults.collapse_tandem,
            help="collapse local tandem paralog gene clusters into a single locus (default: enabled)",
        )
        command.add_argument(
            "--collapse-coregulated",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="collapse curated co-regulated multi-gene clusters such as HIST/HLA/IG/TCR (default: follows --collapse-paralogs)",
        )
        command.add_argument(
            "--paralog-max-gap-bp",
            type=int,
            default=paralog_defaults.tandem_max_gap_bp,
            metavar="BP",
            help=f"maximum pairwise intergenic gap for tandem paralog collapsing (default: {paralog_defaults.tandem_max_gap_bp})",
        )
        command.add_argument(
            "--paralog-min-perc-id",
            type=float,
            default=paralog_defaults.tandem_min_perc_id,
            help=f"minimum sequence identity (%%) for tandem paralog collapsing (default: {paralog_defaults.tandem_min_perc_id})",
        )
        command.add_argument(
            "--mask-paralog-snps",
            action=argparse.BooleanOptionalAction,
            default=paralog_defaults.mask_paralog_snps,
            help="mask allele counts overlapping high-identity paralogs (default: enabled)",
        )
        command.add_argument(
            "--paralog-snp-min-perc-id",
            type=float,
            default=paralog_defaults.snp_min_perc_id,
            help=f"minimum sequence identity (%%) for paralog SNP masking (default: {paralog_defaults.snp_min_perc_id})",
        )
        command.add_argument(
            "--paralog-snp-pad-bp",
            type=int,
            default=paralog_defaults.snp_pad_bp,
            metavar="BP",
            help=f"flanking padding (bp) around high-identity paralogs for SNP masking (default: {paralog_defaults.snp_pad_bp})",
        )
        add_expression_inputs(command, required=True, outs=True)
        command.add_argument("--evidence", choices=("counts", "dual"), default="counts")
        command.add_argument("--bam", type=Path)
        command.add_argument(
            "--alleles",
            type=Path,
            help="pre-counted phased per-cell h1/h2 table or Numbat count TSV[.gz] (no BAM processing)",
        )
        command.add_argument(
            "--reuse", type=Path, help="prepared counts to reuse when adding a BAM"
        )
        if name == "run":
            add_analysis_options(command, inference=True, seed=False)
            command.set_defaults(seed=None)
    reference = commands.add_parser(
        "fit-reference",
        help="Fit a normal expression panel and save a reusable profile",
    )
    add_expression_inputs(reference, required=True, require_barcodes=False)
    reference.add_argument(
        "--genes",
        type=Path,
        help="gene coordinates CSV/TSV or GTF[.gz]; defaults to --config genes",
    )
    reference.add_argument(
        "--config",
        type=Path,
        help="resources config.json (supplies gene annotation and installed panels)",
    )
    reference.add_argument("--out", type=Path, required=True)
    add_reference_arguments(reference, required=True, panel_only=True)
    build_panel = commands.add_parser(
        "build-panel",
        help="Build and save a schema-1 ReferencePanel from AnnData or a table",
    )
    bp_source = build_panel.add_mutually_exclusive_group(required=True)
    bp_source.add_argument(
        "--anndata", type=Path, help="AnnData .h5ad file containing raw integer counts"
    )
    bp_source.add_argument(
        "--table", type=Path, help="gene x profile raw-count or fraction TSV/CSV table"
    )
    build_panel.add_argument(
        "--groupby",
        help="comma-separated obs column(s) for AnnData aggregation (e.g. donor_id,cell_type)",
    )
    build_panel.add_argument(
        "--min-cells",
        type=positive,
        default=30,
        help="minimum cells per aggregated group (default: 30)",
    )
    build_panel.add_argument(
        "--include-pooled",
        action="store_true",
        help="also emit pooled profiles across the finest groupby column",
    )
    bp_counts = build_panel.add_mutually_exclusive_group()
    bp_counts.add_argument(
        "--layer", help="AnnData layer containing raw counts; default X"
    )
    bp_counts.add_argument(
        "--use-raw", action="store_true", help="use AnnData raw.X and raw.var"
    )
    build_panel.add_argument(
        "--gene-id-key", help="AnnData var column of gene IDs; default var_names"
    )
    build_panel.add_argument(
        "--filter",
        dest="filters",
        action="append",
        help="repeatable obs filter formatted as col=val1,val2",
    )
    build_panel.add_argument(
        "--gene-column", help="table column containing gene IDs (default: auto-detect)"
    )
    build_panel.add_argument(
        "--genes",
        type=Path,
        help="optional GENCODE GTF/gene table for symbol mapping and gene filtering",
    )
    build_panel.add_argument(
        "--id", default="custom", help="panel ID (default: custom)"
    )
    build_panel.add_argument(
        "--genome",
        default=DEFAULT_GENOME,
        help=f"genome build (default: {DEFAULT_GENOME})",
    )
    build_panel.add_argument(
        "--annotation",
        default=None,
        help="gene annotation label (default: genome default)",
    )
    build_panel.add_argument(
        "--chunk-size",
        type=positive,
        default=20_000,
        help="backed .h5ad row chunk size (default: 20000)",
    )
    build_panel.add_argument(
        "--out",
        type=Path,
        required=True,
        help="new output directory for the schema-1 ReferencePanel",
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
        add_count_inputs(
            command,
            include_reference=(name == "infer"),
            include_alleles=(name == "infer"),
        )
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
        "total-cn-3" if kind == "counts" else "haplotype-1"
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
    filters = source.pop("filters")
    gene_prefix = source.pop("gene_prefix")
    na_barcodes = _parse_na_barcodes(source.pop("na_barcodes"))
    min_barcode_cells = source.pop("min_barcode_cells") or 1
    if path is None:
        return api.from_10x(
            matrix,
            lineage_barcodes=Path(labels) if labels is not None else None,
            na_barcodes=na_barcodes,
            min_barcode_cells=min_barcode_cells,
        )
    import anndata

    adata = anndata.read_h5ad(path)
    if labels is not None and labels not in adata.obs:
        if not Path(labels).is_file():
            raise ValueError(
                f"--lineage-barcodes {labels!r} is neither an AnnData obs column nor an existing table file"
            )
        labels = Path(labels)
    expression = api.from_anndata(
        adata,
        lineage_barcodes=labels,
        filter_obs=_parse_obs_filters(filters),
        gene_prefix=gene_prefix,
        na_barcodes=na_barcodes,
        min_barcode_cells=min_barcode_cells,
        **source,
    )
    return replace(
        expression, metadata={**expression.metadata, "path": str(path.resolve())}
    )


def _inference_settings(values, kind):
    return _model(values, kind), _options(values, api.InferenceOptions)


def dispatch(command, values):
    """Convert CLI paths/options to the same typed inputs used in notebooks."""
    if command == "collect-cells":
        kind = values.pop("evidence")
        outs = values.pop("outs")
        bam = values.pop("bam")
        if outs is not None:
            if bam is not None:
                raise ValueError(
                    "use --outs or --matrix/--anndata with --bam, not both"
                )
            values["matrix"], outs_bam = resolve_outs_paths(outs)
            if kind == "dual" and values["cellsnp_dir"] is None:
                bam = outs_bam
        if values["matrix"] is None and values["anndata"] is None:
            raise ValueError("provide --outs, --matrix or --anndata")
        if kind == "counts" and any(
            x is not None for x in (bam, values["cellsnp_dir"], values["phased_vcf"])
        ):
            raise ValueError("allele input options require --evidence dual")
        if kind == "dual" and bam is None and values["cellsnp_dir"] is None:
            raise ValueError("dual collection requires --bam, --outs or --cellsnp-dir")
        expression = _expression(values)
        options = _options(values, api.CellEvidenceOptions)
        resources = values.pop("config")
        return api.collect_cell_evidence(
            expression, bam=bam, resources=resources, options=options, **values
        )
    if command == "assign-cells":
        from .cells.cell_evidence import PreparedCellEvidence
        from .grouping.grouping_result import CloneGroupingResult

        results_path = values.pop("results")
        prepared_path = values.pop("prepared")
        cell_evidence_path = values.pop("cell_evidence")
        out = values.pop("out")
        cells_path = values.pop("cells")
        decision = values.pop("decision")
        channel = values.pop("channel")
        pooling = values.pop("pooling")
        prior = values.pop("prior")
        discriminant_l2 = values.pop("discriminant_l2")
        max_error = values.pop("max_error")
        min_cells = values.pop("min_cells")
        min_barcodes = values.pop("min_barcodes")
        ood_mode = values.pop("ood_mode")
        ood_quantile = values.pop("ood_quantile")
        n_folds = values.pop("n_folds")
        seed = values.pop("seed")
        anndata_in = values.pop("anndata_in")
        anndata_out = values.pop("anndata_out")
        anndata_key = values.pop("anndata_key")

        if (anndata_in is None) != (anndata_out is None):
            raise ValueError("pass both --anndata-in and --anndata-out together")
        if (out.exists() or out.is_symlink()) and not out.is_dir():
            raise FileExistsError(f"output path exists and is not a directory: {out}")
        if out.is_dir() and any(out.iterdir()):
            raise FileExistsError(
                f"output directory already exists and is not empty: {out}"
            )
        for ancestor in out.parents:
            if ancestor.exists():
                if not ancestor.is_dir():
                    raise NotADirectoryError(
                        f"output parent is not a directory: {ancestor}"
                    )
                break
        adata = None
        if anndata_in is not None:
            if anndata_out.exists() or anndata_out.is_symlink():
                raise FileExistsError(f"output AnnData already exists: {anndata_out}")
            for ancestor in anndata_out.parents:
                if ancestor.exists():
                    if not ancestor.is_dir():
                        raise NotADirectoryError(
                            f"output AnnData parent is not a directory: {ancestor}"
                        )
                    break
            out_resolved = out.resolve()
            if anndata_out.resolve() in (
                out_resolved,
                (out / "assignment.h5").resolve(),
                (out / "assignments.tsv").resolve(),
            ):
                raise ValueError(
                    "--anndata-out must not overlap --out, assignment.h5, or assignments.tsv"
                )
            import anndata

            adata = anndata.read_h5ad(anndata_in)
        if n_folds < 0 or n_folds == 1:
            raise ValueError(
                "--n-folds must be 0 (exact leave-one-barcode-out) or an integer >= 2"
            )
        n_folds_opt = None if n_folds == 0 else n_folds

        if (
            (results_path / "inference").is_dir()
            and not (results_path / "stage.json").is_file()
            and not (results_path / "snapshot" / "stage.json").is_file()
        ):
            if (
                prepared_path is None
                and (results_path / "preprocessing" / "prepared.h5").is_file()
            ):
                prepared_path = results_path / "preprocessing" / "prepared.h5"
            results_path = results_path / "inference"
        if prepared_path is None:
            raise ValueError(
                "assign-cells requires --prepared PATH (or a barcodecnv run directory containing preprocessing/prepared.h5)"
            )

        prepared = api.load_prepared(prepared_path)
        loaded = api.load_result(results_path, prepared=prepared)
        if hasattr(loaded, "clone_states") and hasattr(loaded.clone_states, "original"):
            grouping = loaded.clone_states.original
        elif hasattr(loaded, "original"):
            grouping = loaded.original
        else:
            grouping = loaded
        if not isinstance(grouping, CloneGroupingResult):
            raise ValueError(
                f"results at {results_path} must be a clone grouping, clone states, or composed result"
            )

        cell_evidence = PreparedCellEvidence.load(cell_evidence_path)
        if cells_path is not None:
            target_cells = [
                ln.strip()
                for ln in cells_path.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            if not target_cells:
                raise ValueError(f"cell ID list is empty: {cells_path}")
        else:
            cell_groups = np.asarray(
                grouping.groups[prepared.bundle.membership], dtype=int
            )
            training_set = {
                cid
                for cid, grp in zip(prepared.bundle.cell_ids, cell_groups)
                if grp > 0
            }
            target_cells = [c for c in cell_evidence.cell_ids if c not in training_set]
            if not target_cells:
                raise ValueError(
                    "no out-of-sample target cells found in --cell-evidence "
                    "(all cells overlap source training cells); pass --cells if assigning a subset"
                )

        options = api.CellAssignmentOptions(
            channel=channel,
            pooling=pooling,
            prior=prior,
            discriminant_l2=discriminant_l2,
        )
        result = api.assign_cells(
            grouping,
            cell_evidence,
            options=options,
            calibrate=(decision == "selective"),
            cells=target_cells,
            decision=decision,
            out=None,
            max_error=max_error,
            min_cells=min_cells,
            min_barcodes=min_barcodes,
            ood_mode=ood_mode,
            ood_quantile=ood_quantile,
            n_folds=n_folds_opt,
            seed=seed,
        )
        annotated = (
            result.to_anndata(adata, key=anndata_key) if adata is not None else None
        )
        if annotated is None:
            result.save(out)
        else:
            created_dirs = sorted(
                {
                    p
                    for p in (
                        out,
                        *out.parents,
                        anndata_out.parent,
                        *anndata_out.parent.parents,
                    )
                    if not p.exists()
                },
                key=lambda p: len(p.parts),
                reverse=True,
            )
            anndata_out.parent.mkdir(parents=True, exist_ok=True)
            saved_assignment = False
            try:
                with TemporaryDirectory(
                    prefix=f".{anndata_out.name}-", dir=anndata_out.parent
                ) as stage_dir:
                    staged_h5ad = Path(stage_dir) / anndata_out.name
                    annotated.write_h5ad(staged_h5ad)
                    result.save(out)
                    saved_assignment = True
                    publish_staged_file(
                        staged_h5ad, anndata_out, label="output AnnData"
                    )
            except BaseException:
                if saved_assignment:
                    (out / "assignment.h5").unlink(missing_ok=True)
                    (out / "assignments.tsv").unlink(missing_ok=True)
                for parent in created_dirs:
                    try:
                        parent.rmdir()
                    except OSError:
                        pass
                raise
        tbl = result.table()
        logging.getLogger("barcodecnv").info(
            "Assigned %d/%d target cells (channel=%s, decision=%s) -> %s",
            int((tbl["group"] > 0).sum()),
            len(tbl),
            result.model.options.channel,
            decision,
            out,
        )
        return result
    if command == "setup":
        from .prep.resources import setup

        kind = values.pop("evidence")
        requirements = (
            api.CountsEvidence if kind == "counts" else api.DualEvidence
        ).requirements()
        return setup(**values, requirements=requirements)
    if command == "build-panel":
        ad_path = values.pop("anndata")
        tbl_path = values.pop("table")
        groupby = values.pop("groupby")
        filters = values.pop("filters")
        min_cells = values.pop("min_cells")
        include_pooled = values.pop("include_pooled")
        layer = values.pop("layer")
        use_raw = values.pop("use_raw")
        gene_id_key = values.pop("gene_id_key")
        gene_column = values.pop("gene_column")
        chunk_size = values.pop("chunk_size")
        genes_path = values.pop("genes")
        out = values.pop("out")
        panel_id = values.pop("id")
        genome = values.pop("genome")
        annotation = values.pop("annotation")

        if tbl_path is not None:
            if (
                any(x is not None for x in (groupby, layer, gene_id_key, filters))
                or use_raw
                or include_pooled
            ):
                raise ValueError(
                    "--groupby, --layer, --use-raw, --gene-id-key, --filter, and --include-pooled require --anndata"
                )
            return api.panel_from_table(
                tbl_path,
                id=panel_id,
                genome=genome,
                annotation=annotation,
                gene_column=gene_column,
                genes=genes_path,
                out=out,
            )

        if not groupby:
            raise ValueError("--groupby is required with --anndata")
        if gene_column is not None:
            raise ValueError("--gene-column is only valid with --table")
        groupby_cols = tuple(c.strip() for c in groupby.split(",") if c.strip())
        filter_obs = _parse_obs_filters(filters)
        return api.panel_from_anndata(
            ad_path,
            groupby=groupby_cols,
            min_cells=min_cells,
            layer=layer,
            use_raw=use_raw,
            gene_id_key=gene_id_key,
            genes=genes_path,
            filter_obs=filter_obs,
            include_pooled=include_pooled,
            id=panel_id,
            genome=genome,
            annotation=annotation,
            chunk_size=chunk_size,
            out=out,
        )
    if command == "fit-reference":
        expression = _expression(values)
        return api.fit_reference(expression, **values)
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
            config = inputs.get("config")
            resources = api.load_resources(config) if config is not None else None
            infer_genes = (
                inputs.get("genes") if inputs.get("genes") is not None else resources
            )
            if inputs.get("reference_panel") is not None:
                fit = api.fit_reference(
                    prepared,
                    config=config,
                    **{
                        k: v
                        for k, v in inputs.items()
                        if k == "reference_panel" or k.startswith("reference_")
                    },
                )
                prepared = api.with_reference(prepared, fit)
            elif inputs.get("reference") is not None:
                prepared = api.with_reference(prepared, inputs["reference"])
        else:
            expression = _expression(inputs)
            genome = inputs.pop("genome", DEFAULT_GENOME)
            config = inputs.pop("config", None)
            ref_opts = {
                k: inputs.pop(k)
                for k in (
                    "reference_method",
                    "reference_min_cpm",
                    "reference_iterations",
                    "reference_bin_genes",
                )
                if k in inputs
            }
            resources = api.load_resources(config) if config else None
            infer_genes = (
                inputs.get("genes") if inputs.get("genes") is not None else resources
            )
            prepared = api.preprocess(
                api.CountsEvidence(expression, genome=genome),
                resources=resources,
                options=api.PreprocessingOptions(**ref_opts),
                **inputs,
            )
        if command == "signal":
            return api.signal(prepared, out=out, **values)
        model, inference = _inference_settings(values, prepared.kind)
        return api.infer(
            prepared,
            out=out,
            model=model,
            genes=infer_genes,
            options=inference,
        )
    kind = values.pop("evidence")
    outs, bam, alleles = values.pop("outs"), values.pop("bam"), values.pop("alleles")
    if outs is not None:
        if bam is not None:
            raise ValueError("use --outs or --matrix/--anndata with --bam, not both")
        values["matrix"], outs_bam = resolve_outs_paths(outs)
        if kind == "dual" and alleles is None:
            bam = outs_bam
    if alleles is not None and bam is not None:
        raise ValueError("use either --bam or --alleles, not both")
    if kind == "counts" and bam is not None:
        raise ValueError("--bam requires --evidence dual")
    if kind == "dual" and bam is None and alleles is None:
        raise ValueError("--evidence dual requires --bam, --alleles, or --outs")
    effective_kind = "dual" if (alleles is not None or kind == "dual") else "counts"
    counts = api.CountsEvidence(_expression(values), genome=values.pop("genome"))
    evidence = (
        api.DualEvidence(counts, api.BamSource(bam)) if bam is not None else counts
    )
    chromosomes = values.pop("chromosomes")
    if chromosomes is not None:
        values["chromosomes"] = tuple(chromosomes.split(","))
    seed = values.get("seed")
    if seed is None:
        values["seed"] = api.PreprocessingOptions().seed
    preprocess_options = _options(values, api.PreprocessingOptions)
    if command == "run":
        if seed is not None:
            values["seed"] = seed
        model, inference = _inference_settings(values, effective_kind)
        if model.evidence_kind != effective_kind:
            raise ValueError(
                f"{type(model).__name__} requires {model.evidence_kind} evidence, received {effective_kind}"
            )
    config = discover_config(values.pop("config"), genome=counts.genome)
    resources = api.load_resources(config) if config else None
    genetic_map = values.pop("genetic_map")
    genes_override = values.pop("genes")
    overrides = {k: values.pop(k) for k in ("snp_vcf", "phasing_panel", "beagle_jar")}
    if genetic_map is not None and alleles is None and effective_kind == "dual":
        overrides["genetic_map"] = genetic_map
    overrides = {k: v for k, v in overrides.items() if v is not None}
    if resources is not None:
        if genes_override is not None:
            overrides["genes"] = genes_override
        if overrides:
            resources = replace(resources, **overrides)
        genes_arg = None
    elif overrides:
        if genes_override is not None:
            overrides["genes"] = genes_override
        resources = api.Resources.from_paths(genome=counts.genome, **overrides)
        genes_arg = None
    else:
        # Pass --genes directly so dual BAM runs without config.json can still
        # auto-provision missing dual assets while honouring the custom GTF/table.
        genes_arg = genes_override
    reuse = values.pop("reuse")
    reuse = api.load_prepared(reuse) if reuse is not None else None
    allele_kwargs = (
        {"alleles": alleles, "genetic_map": genetic_map}
        if alleles is not None
        else (
            {"genetic_map": genetic_map}
            if genetic_map is not None and effective_kind == "counts"
            else {}
        )
    )
    if command == "preprocess":
        return api.preprocess(
            evidence,
            resources=resources,
            genes=genes_arg,
            reuse=reuse,
            options=preprocess_options,
            **allele_kwargs,
            **values,
        )
    return api.run_pipeline(
        evidence,
        model=model,
        resources=resources,
        genes=genes_arg,
        reuse=reuse,
        preprocessing=preprocess_options,
        inference=inference,
        **allele_kwargs,
        **values,
    )


def _ensure_headless_matplotlib() -> None:
    """Default CLI runs to headless Agg to avoid GUI backend leaks (e.g. qtagg)."""
    if os.environ.get("MPLBACKEND"):
        return
    os.environ["MPLBACKEND"] = "Agg"
    if "matplotlib" in sys.modules and "matplotlib.pyplot" not in sys.modules:
        sys.modules["matplotlib"].use("Agg")


def main(argv=None):
    _ensure_headless_matplotlib()
    command_parser = parser()
    args = command_parser.parse_args(argv)
    validate_source(args, command_parser)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S"
    )
    values = vars(args).copy()
    command = values.pop("command")
    try:
        dispatch(command, values)
    except (
        ValueError,
        TypeError,
        OSError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as error:
        logging.getLogger("barcodecnv").error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
