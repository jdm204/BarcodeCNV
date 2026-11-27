<img src="docs/assets/logo.png" alt="Two lineage barcodes beside copy-number heatmap blocks" width="420">

BarcodeCNV is a CNV-calling tool designed for static-barcode lineage tracing single cell RNA sequencing.
Here, static-barcode lineage tracing means transducing cells with inherited, expressed static nucleotide sequence barcodes (systems such as LARRY, CellTag, WILDseq, SPLINTR).

BarcodeCNV uses static lineage barcodes to pool sparse single-cell RNA counts, identify supported groups of genetically similar barcodes, and estimate their copy-number alterations.
The aim is to support genotype-phenotype analysis while leaving weakly supported memberships unresolved.
There are two evidence modes, **expression** and **dual**; expression uses gene counts only and can thus proceed from a suitable matrix or `scanpy` object, dual additionally uses haplotype frequency (HF) data and requires a BAM and a population haplotype reference (provided for hg38).

BarcodeCNV fits cohort-shared copy-number boundaries jointly across lineage barcodes from expression counts (and molecule-aware, physically phased haplotype frequencies in dual mode), then infers an unrooted **Felsenstein-1981 variational-Bayes clone tree** (`subclonal_mixture`) across all nuclear segments with bounded nuisance marginalization (gene-level ASE outliers, heavy-tailed Student-$t$ regional RNA drift, and cohort-shared segment reference offsets) and prior-free leave-one-out **leaf/clade placement**.
If an external expression reference severely mismatches the assay, clone grouping automatically falls back to a barcode-balanced **cohort self-reference** (or you can run reference-free directly with `--reference self`).
Both subclonal and clonal copy-number alterations are inferred on the shared partition.

# Quick Start

Choose one installation route below; no manual repository clone is needed.
These instructions support **Linux x86_64** and start from **hg38 Cell Ranger
outputs**. When no external normal reference is supplied, BarcodeCNV uses a
barcode-balanced **cohort self-reference** by default (and logs that it is doing
so); supply `--reference-panel b-cells-v1` (or your own panel/profile) when you
have a matched normal reference to call clonal events as well. Supply a
`cells.tsv` file with `cell` and `barcode` columns mapping cell IDs to lineage
barcodes. Each run treats the selected cells as one cohort from one donor.

## Conda / Mamba

```sh
conda create -n barcodecnv --override-channels --strict-channel-priority \
  -c https://jdm204.github.io/BarcodeCNV/channel \
  -c conda-forge -c bioconda barcodecnv
conda activate barcodecnv
barcodecnv setup --evidence dual --genome hg38
barcodecnv run --evidence dual --outs /path/to/cellranger/outs \
  --lineage-barcodes cells.tsv --out results
```

For Mamba, replace `conda` with `mamba` in the create and activate commands.
This installs the Python package, cellSNP-lite, bcftools, samtools and Java
together; `setup` defaults to `--tools auto`, automatically using those tools on
`PATH` and downloading Beagle and the hg38 reference data.

## Pixi

```sh
pixi global install \
  -c https://jdm204.github.io/BarcodeCNV/channel \
  -c conda-forge -c bioconda barcodecnv
barcodecnv setup --evidence dual --genome hg38
barcodecnv run --evidence dual --outs /path/to/cellranger/outs \
  --lineage-barcodes cells.tsv --out results
```

Pixi installs the same conda package and exposes `barcodecnv` without requiring
environment activation. See [CONDA.md](docs/CONDA.md) for version pinning and
channel details.

## uv

With uv and Git installed, install the current Python source directly from GitHub:

```sh
uv tool install --python 3.13 \
  "git+https://github.com/jdm204/BarcodeCNV.git"
barcodecnv setup --evidence dual --genome hg38
barcodecnv run --evidence dual --outs /path/to/cellranger/outs \
  --lineage-barcodes cells.tsv --out results
```

uv manages an isolated Python environment. Here, `setup` also installs
cellSNP-lite, bcftools and Java in a private environment. If uv reports that its
executable directory is missing from `PATH`, run `uv tool update-shell` and open
a new shell before running `barcodecnv`.

For all three routes, setup is a one-time shared download: allow approximately
32.4 GB of transfers plus tools and smaller resources, and 15–20 GB free disk
space. See [RESOURCES.md](docs/RESOURCES.md) for cache locations and retries, and
[PREPROCESSING.md](docs/PREPROCESSING.md) for input requirements and reference
overrides. Final tables and plots are written to `results/inference/`.

For counts-only analysis, no BAM or native tools are required:

```sh
barcodecnv run --evidence counts --matrix filtered_feature_bc_matrix/ \
  --lineage-barcodes cells.tsv --out counts_results
# Later, provision the additional allele resources and reuse the counts fit:
barcodecnv run --evidence dual --matrix filtered_feature_bc_matrix/ \
  --lineage-barcodes cells.tsv --bam sample.bam \
  --reuse counts_results/preprocessing --out dual_results
```

Counts-only `setup` (the default) downloads gene annotations and the expression
panel. The large download estimates above apply to `--evidence dual`.
`--model total-cn-3`, `total-cn-6`, `haplotype-1`, or `haplotype-large` chooses the state catalogue;
omitting it selects the default compatible with the prepared evidence.

To use a filtered Scanpy/AnnData dataset saved as `.h5ad`:

```sh
barcodecnv run --evidence counts --anndata sample.h5ad \
  --lineage-barcodes LB --layer counts --gene-id-key gene_ids \
  --library-size-key total_counts --out counts_results
# Add allele evidence using the same selected cells:
barcodecnv run --evidence dual --anndata sample.h5ad \
  --lineage-barcodes LB --layer counts --gene-id-key gene_ids \
  --library-size-key total_counts --bam sample.bam --out dual_results
```

Here `LB` is an `obs` column and `counts` is a layer of unnormalized UMI counts.
`--lineage-barcodes` can also name an existing CSV/TSV table; an `obs` column takes
precedence if both exist. Omit `--layer` to use `X`, or use `--use-raw` for
`raw.X` and its gene axis. Gene IDs default to `var_names`; `--gene-id-key`
selects a `var` column instead. After gene filtering, provide whole-assay totals
via `--library-size-key`; otherwise totals are summed over the chosen count source.
Normalized values are unsuitable even when stored in `raw`.

These AnnData options also work with `preprocess`, `fit-reference`,
`infer` and `signal`. The file is loaded into memory and is not modified.
AnnData is included in the installation; Scanpy is not required.

# Usage

Cell Ranger preprocessing uses cellSNP-lite and Beagle; normal expression reference fitting is included in Python.

The methods document [pbpc.typ](docs/pbpc.typ) describes the current algorithm and
uncertainty summaries. From this directory, build it with
`typst compile docs/pbpc.typ docs/pbpc.pdf`; its figures are bundled in `docs/figures/`.

## Command line

From a checkout, use `uv sync --locked` and prefix commands with `uv run`.
Installed packages expose `barcodecnv` directly.

Start with counts; this provisions expression resources only:

```sh
barcodecnv run --evidence counts --matrix filtered_feature_bc_matrix/ \
  --lineage-barcodes cells.tsv --out counts-results
```

Add BAM evidence to detect allele-supported differences and call haplotype states:

```sh
barcodecnv run --evidence dual --outs /path/to/cellranger/outs \
  --lineage-barcodes cells.tsv --out dual-results
```

For Scanpy inputs, use `--anndata sample.h5ad --layer counts
--lineage-barcodes lineage_barcode`. The barcode argument can name an `obs`
column or an external cell/barcode table. AnnData-specific flags require
`--anndata`. Counts must be unnormalized nonnegative integers.

When no expression reference is given, `run` and `infer` use a barcode-balanced
cohort self-reference by default and log a message stating so. To call clonal
events against a matched normal reference, supply `--reference-panel b-cells-v1`
(or another panel path) or `--reference reference.tsv` for a pre-fitted profile.
See [reference fitting](docs/REFERENCE_FITTING.md),
[resources](docs/RESOURCES.md) and [preprocessing](docs/PREPROCESSING.md).
Reference fitting prints the error and provisional mismatch category; these
thresholds are working diagnostics, not validated accuracy guarantees.

Preprocessing and inference can also run separately:

```sh
barcodecnv preprocess --evidence dual --outs /path/to/cellranger/outs \
  --lineage-barcodes cells.tsv --out prepared_sample
barcodecnv infer prepared_sample/prepared.h5 --out results \
  --boundary-penalty 5.0 --depth-outlier-probability 0.05
```

`infer` and `run` both execute cohort-shared boundary inference (`fit_shared_boundaries`) followed by `subclonal_mixture` clone-tree grouping (`group_clones`). Both subclonal and clonal events are called on the shared segment partition. Uncovered spans are **unassessed**, never implicitly diploid.

Counts defaults to `--model total-cn-3`; dual defaults to `--model haplotype-1`.
Other catalogues are `total-cn-6` and `haplotype-large`. Use
`--baseline-ploidy 3` or `--baseline-ploidy 4` for an independently supported
near-triploid or whole-genome-doubled baseline.
Ploidy is supplied, not estimated. Evidence/model incompatibilities are rejected
before resource provisioning.

Shared boundary search controls are exposed via `--boundary-penalty`,
`--no-learn-reset-probabilities`, `--centromere-policy` (`include`, `mask`, or `split`),
and `--search-threads`. Grouping controls are exposed via `--reference-mode`
(`auto`, `external`, or `self`; default `auto` falls back to cohort self-reference
on severe external mismatch), `--placement-odds` (default `10.0`, i.e., `2.30 nats`
leave-one-out Bayes factor), and `--grouping-structure` (`tree` or `flat`; default
`tree`). Grouping uses an unrooted Felsenstein-1981 variational-Bayes clone tree
across all nuclear segments, marginalizing gene-level ASE outliers (dual mode),
heavy-tailed Student-$t$ regional RNA drift, and bounded cohort-shared segment
reference offsets, while placing weakly supported barcodes onto their tightest
supported tree clade (or abstaining as group `0`).

Depth calling defaults to PLN depth emissions and a 5% CN-independent
outlier mixture. `--depth-outlier-probability P` adjusts it (`0 <= P < 1`).
PLN inlier rates are log-scale centred. Counts-only and dual fitting both
estimate a baseline offset and noise by default.
Calibration uses the whole sample and is explicitly recorded as such.

`signal` remains an independent barcode-association diagnostic, not a stage of
`infer`. It accepts a prepared bundle or raw counts and needs no reference:

```sh
barcodecnv signal prepared_sample/prepared.h5 --out signal --permutations 199
```

### Outputs

`run` creates `preprocessing/`, `inference/` and a `pipeline.json` status record.
`infer` writes directly to its requested output directory. Existing directories
are rejected. A failed inference retains `prepared.h5` and `run.json` for diagnosis.
Successful inference produces:

* `groups.tsv`, `grouping.json` and `stage.json`: enriched clone membership and
  placement table (`barcode`, `group`, `cells`, `fit_group`, `status`, `clade`,
  `log_margin`, `clade_log_margin`), F81 clone-tree edges and diagnostics in
  `grouping.json`, and versioned stage snapshot.
* `calls.png/pdf` and `signals.png/pdf`: calls, self-centred and reference-relative
  expression, plus observed phase-oriented HF for dual evidence. All panels share
  row order and group boundaries; x is genomic distance. Grey denotes unassessed
  calls or unavailable observations.
* `calls/posterior.npz`: barcode × marker × model-state marginals, assessed mask
  and barcode labels.
* `calls/boundaries.tsv`, `calls/segments.tsv`, `calls/events.tsv`,
  `calls/assignments.tsv`, `calls/profiles.tsv`, `calls/search.tsv`: inferred
  cohort partition, boundary relocation profiles, shared/private CN events and
  per-barcode event assignments.
* `calls/barcode_cn.tsv` and `calls/informativeness.tsv`: gene-level expected
  total copy number and per-segment state informativeness.
* `calls/region_evidence/`: segment state log-likelihoods and classification (`regions.tsv`).
* `calls/prepared.h5`: self-contained prepared evidence, including
  reference fitting and preprocessing provenance, reusable with `infer`.

Saved stages (`calls/`, grouping directories, and `clone_states` directories) are
checksum-verified snapshots loadable with `api.load_result` without rerunning analysis.

## Python workflows

Each stage returns a typed counts or dual object. Methods support notebook tab
completion; `run_pipeline` composes preprocessing and inference, while `infer`
starts from prepared evidence. All `out` arguments are optional. Explicit saves
write snapshots without rerunning analysis. Resource caches persist, and native
BAM processing uses temporary files when no output directory is requested.

```python
from barcodecnv import api

expression = api.from_anndata(
    adata,
    lineage_barcodes="lineage_barcode",  # adata.obs column, or a cell/barcode table.
    layer="counts",  # Unnormalized UMI counts.
    gene_id_key="gene_ids",  # Omit if var_names already contain gene IDs.
    library_size_key="total_counts",  # Whole-assay totals before gene filtering.
)
counts = api.CountsEvidence(expression)
resources = api.setup(counts)
prepared = api.preprocess(counts, resources=resources)
result = api.infer(prepared)
result.groups_table()
result.plot_signals()  # Open Matplotlib Figure.

# Upgrade using the same expression and fitted reference.
dual = api.DualEvidence(counts, api.BamSource("/path/to/sample.bam"))
prepared_dual = api.preprocess(dual, reuse=prepared)
allelic_result = api.infer(prepared_dual, model=api.HaplotypeCNModelLarge())
allelic_result.plot_signals()
```

Alternatively, `api.run_pipeline(counts, resources=resources)` performs the first
workflow in one call. Pass `preprocessing=api.PreprocessingOptions(...)` and
`inference=api.InferenceOptions(...)` there; `infer` takes `options`.

For explicit stage control:

```python
calls = api.fit_shared_boundaries(
    prepared_dual,
    model=api.HaplotypeCNModelLarge(),
    options=api.SharedBoundaryOptions(),
)
# Group across all nuclear segments using subclonal_mixture (group 0 = abstained).
result = api.group_clones(calls)
# Or inspect per-segment subclonal posteriors and barcode margins directly:
# details = api.group_subclonal_mixture(calls)
calls.region_status_table()  # Includes supported differences, shared states and unresolved segments.
calls.assess_regions().plot_scores()

calls.boundaries_table()
calls.events_table()
calls.assignments_table()
probabilities = calls.probabilities  # barcode × marker × model state.
assessed = calls.assessed  # Unassessed entries in probabilities are NaN.
classes = calls.classes  # Baseline-relative CN classes.
total_cn = calls.copy_number_probabilities
barcode_calls = calls.barcode_cn_table()
membership = result.groups_table()
clone_states = result.call_clone_states()
result.save("results")
```

The ownership chain is `result.calls.prepared`; each object retains
its inputs and diagnostics. `calls.model` supplies state labels and baseline
ploidy. `calls.parameters` supplies fitted likelihood parameters. Dual models
add haplotype copy-state labels, while phase can switch within segments.
Counts objects have no allele-only fields.

`HaplotypeCNModel1(baseline_ploidy=3)` and
`HaplotypeCNModelLarge(baseline_ploidy=3)` select distinct haplotype catalogues.
`TotalCNModel3States` and `TotalCNModel6States` select total-CN catalogues.
At baseline 3N, CN2 is a loss from baseline; dosage scales as CN/baseline ploidy.
All four catalogues also accept `baseline_ploidy=4`. The small haplotype
catalogue then includes `2+2` baseline, `2+1` and `1+1` losses, `4+0` CN-LOH,
`3+1` copy-neutral imbalance, `3+2` and `5+1` gains, and `0+0` deletion.
The large catalogue retains all absolute CN0–6 configurations. At 4N,
`3+1` is reported as a distinct event/class, with its own legend entry;
`2+1` has dosage 0.75 and remains a loss despite its 2:1 allelic ratio.
Supplying 4N does not establish whole-genome doubling from normalized RNA
counts. Class axes follow `model.class_names`, including the fifth
`cnimbalance` class in 4N haplotype models.

Dual boundaries can use count evidence, allele evidence, or both, including
copy-neutral LOH. CN is fixed within each segment while phase can switch inside
it. `SharedBoundaryOptions` learns per-cut reset probabilities by default. See
[boundary design](docs/BOUNDARIES.org).

`SharedBoundaryOptions(centromere_policy="include")` uses eligible centromeric
genes and SNPs by default. Choose `"mask"` to exclude those observations while
allowing an event to span the gap, or `"split"` to reproduce independent arm
fits.

## Statistical scope and implementation

Production clone grouping (`subclonal_mixture`) evaluates all nuclear segments
directly via a clonal-vs-subclonal state-sharing switch rather than pre-filtering
segments. Region filters (`region_filter="supported"`, `"nonclonal"`, or `"all"`)
remain available for reporting and plotting, e.g. `calls.region_status_table()`,
`calls.plot_summary(region_filter="all")`, and `calls.region_genes_table()`.

Classification compares one shared state with a two-state mixture using segment
log-likelihoods, integrating uncertainty. Dual evidence preserves allele-specific
contrasts such as 2+0 versus 1+1. Shared-state classification requires informative
agreement and no strong dissent; uninformative barcodes do not manufacture differences.
These are provisional model-evidence categories, not calibrated genetic truth probabilities.
Saved calls include `region_evidence/regions.tsv` and the underlying segment likelihoods;
the gene-level call table also includes `region_status`.

The package is organized into six internal subpackages under `src/barcodecnv/`:
`io/` (data structures, cell bundles, expression adapters, stage serialization),
`prep/` (resource provisioning, reference fitting, BAM/molecule counting, HF
ploidy voting), `calling/` (HMM models, depth calibration, shared-boundary
discovery, signal tests), `grouping/` (Layer-1 nuisance-marginalized segment
evidence, F81 clone tree, subclonal mixture, clone-state calling, gene
annotation), `cells/` (unbarcoded cell evidence and assignment), and `plotting/`
(genomic call, signal, informativeness, and clone-state figures). `api.py`
(re-exported at top-level `import barcodecnv`) composes these stages; `cli.py`
delegates to it.

### Input tables

CSV, TSV and gzip-compressed tables are accepted. IDs are strings, including
numeric-looking barcodes. Physical coordinates are one-based.

* **Expression:** 10x Matrix Market directory (`matrix.mtx`, `features.tsv`,
  `barcodes.tsv`, optionally gzipped), or a 10x HDF5 matrix. Only Gene Expression
  features enter RNA library totals. Whole-assay library sizes are computed
  before selecting annotated/reference-matched genes.
* **Cells:** `cell`, `barcode`. The existing `cell_barcode` and
  `lineage_barcode` aliases are accepted. All selected cells form one cohort.
* **Genes:** GTF/GTF.gz, or `gene`, `chromosome`, `position` (alternatively
  `start`, `end`; their integer midpoint is used). Version suffixes are removed
  from gene IDs; ambiguous duplicates are rejected. Genes are sorted genomically.
* **Reference:** `gene`, `fraction`, for fractions relative to the whole assay;
  alternatively `gene`, `expression`, normalized over the entire supplied
  reference profile before gene selection. This must be a diploid reference
  suitable for the assay. It is not inferred from the cohort-median plotting
  reference. Omit it when preparing input solely for `signal`.
* **Alleles:** `cell`, `chromosome`, `position`, `h1`, `h2`, optionally `het`
  (default 1) and `phase_prob` (default 0.99, an explicit convention rather than
  a measured phase quality). Numbat `cell/CHROM/POS/AD/DP/GT/cM` is also accepted;
  `GT` must be phased `0|1` or `1|0`. Omit allele counts for expression-only data.
* **Genetic positions:** a PLINK four-column `.map` file or directory of maps.
  Without a map, allele tables must contain consistent per-locus `genetic_cm` (or `cM`) values.

Only annotated cells are retained. Reference-supported annotated genes present
in the assay are used; the loader performs no CN-based gene selection. The
barcode/SNP count records are retained independently of gene count records.
The prepared `barcodecnv-bundle-v1` bundle stores gzip-compressed sparse CSC
matrices (feature × cell), gene start/end spans, explicit cell/gene/SNP labels,
original library sizes and zero-based grid indices. `CellBundle`, `read_bundle`
and `write_bundle` in `barcodecnv.io.bundle` provide the same boundary for
programmatic loading.

### AnnData count and selection contract

AnnData adapters select the intersection of `obs_names` and the cell table, in
AnnData order. Removed cells stay excluded even if they remain in the table;
unmapped observations are excluded too. 10x adapters instead require every
requested cell to be present, preserving CLI input validation. Either adapter
can omit the table for reference fitting alone; lineage labels are required for
preparation and inference. Selection information is retained in the input's
metadata and in preprocessing records.

Cell IDs must match BAM `CB` tags exactly, including suffixes. The workflow
remains single-donor. Input arrays and labels are copied, and the expression
object's count/library arrays are read-only. The original AnnData and tables
are not modified.

By default, counts come from `.X`. Select `layer="counts"` or `use_raw=True`
for `.raw.X` and its own gene axis. `.raw` must have been saved before
normalization to be suitable. Dense NumPy and SciPy sparse counts are supported.
Nonfinite, negative and fractional values are rejected; integer-valued data
alone cannot establish that these are original UMI counts.

If the chosen source contains all assayed genes, library sizes are calculated
from it. **After gene filtering, supply `library_size_key` naming an `.obs`
column of original whole-assay UMI totals**, or select a full-gene raw-count
source in `.raw`. Missing genes cannot be detected automatically. Summing only
retained genes changes the reference exposure and biases CN inference. Selecting
highly variable genes alone also removes useful genomic coverage. Gene IDs must
match the annotation and reference panel; duplicate IDs are rejected.

## Development

```sh
cd barcodecnv
uv sync --locked
uv run pre-commit install
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

Python 3.13 is selected by `.python-version`; `uv.lock` pins the development
environment. Runtime dependencies are NumPy, SciPy, Numba, pandas, h5py and
Matplotlib; development adds pytest, Ruff and pre-commit.

Install the Git hooks once per checkout with `uv run pre-commit install`.
Before each commit, they apply safe Ruff lint fixes and formatting to staged
files, including Python code blocks in Markdown. If files change, review and
stage the fixes, then commit again. The hooks use the Ruff version in `uv.lock`,
matching CI. To check all tracked files, run `uv run pre-commit run --all-files`.

Ruff owns formatting, import sorting and linting for the package, tests and bundled
figure scripts. Configuration lives in `pyproject.toml`, targeting
Python 3.13 with Ruff's default formatting style. To apply safe lint fixes and format:

```sh
uv run ruff check --fix .
uv run ruff format .
```

The rules cover basic correctness (`E4`, `E7`, `E9`, `F`), import ordering (`I`),
modern Python syntax (`UP`) and Bugbear (`B`). The immutable configuration
classes are allowed as defaults. `B905` is disabled because Numba's compiled
`zip` lacks `strict=` support; the lint cleanup preserves existing iteration
semantics. Unsafe automatic fixes are not enabled.

`.github/workflows/ci.yml` runs on pushes and pull requests, using the same
lint/format checks and pytest against the locked
Python 3.13 environment. It does not download preprocessing resources or run
external-data benchmarks.

### LLM Use

The design of the tool is by me and Chris Steel.
The intial Python implementation was ported by `codex:gpt6-astra` from earlier prototype Julia code written by me and `codex-gpt6-astra`.
