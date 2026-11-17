<img src="docs/assets/logo.png" alt="Two lineage barcodes beside copy-number heatmap blocks" width="420">

BarcodeCNV is a CNV-calling tool designed for static-barcode lineage tracing single cell RNA sequencing.
Here, static-barcode lineage tracing means transducing cells with inherited, expressed static nucleotide sequence barcodes (systems such as LARRY, CellTag, WILDseq, SPLINTR).

BarcodeCNV uses static lineage barcodes to pool sparse single-cell RNA counts, identify supported groups of genetically similar barcodes, and estimate their copy-number alterations.
The aim is to support genotype-phenotype analysis while leaving weakly supported memberships unresolved.
There are two evidence modes, **expression** and **dual**; expression uses gene counts only and can thus proceed from a suitable matrix or `scanpy` object, dual additionally uses haplotype frequency (HF) data and requires a BAM and a population haplotype reference (provided for hg38).

BarcodeCNV uses self-centered relative gene expression to identify subclonal CNAs (with or without HF), followed by external-reference backed absolute calls.
Optionally, clonal CNAs can be called reference-backed, with the caveat that reference mismatch is hard to distinguish from clonal CNAs, unless there is strong HF support.

# Quick Start

Choose one installation route below; no manual repository clone is needed.
These instructions support **Linux x86_64** and start from **hg38 Cell Ranger
outputs**, using the B-cell normal expression panel by default. Supply a
`cells.tsv` file with `cell` and `barcode` columns mapping cell IDs to lineage
barcodes. Each run treats the selected cells as one cohort from one donor.

## Conda / Mamba

```sh
conda create -n barcodecnv --override-channels --strict-channel-priority \
  -c https://jdm204.github.io/BarcodeCNV/channel \
  -c conda-forge -c bioconda barcodecnv
conda activate barcodecnv
barcodecnv setup --evidence dual --tools path --genome hg38
barcodecnv run --evidence dual --outs /path/to/cellranger/outs \
  --lineage-barcodes cells.tsv --out results
```

For Mamba, replace `conda` with `mamba` in the create and activate commands.
This installs the Python package, cellSNP-lite, bcftools and Java together;
`setup --tools path` uses those tools and downloads Beagle and the reference data.

## Pixi

```sh
pixi global install \
  -c https://jdm204.github.io/BarcodeCNV/channel \
  -c conda-forge -c bioconda barcodecnv
barcodecnv setup --evidence dual --tools path --genome hg38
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

These AnnData options also work with `preprocess`, `prepare`, `fit-reference`,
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

The default hg38 expression panel is B cells. Supply `--reference-panel PATH`
for another panel, or `--reference reference.tsv` for an existing fitted profile.
See [reference fitting](docs/REFERENCE_FITTING.md),
[resources](docs/RESOURCES.md) and [preprocessing](docs/PREPROCESSING.md).
Reference fitting prints the error and provisional mismatch category; these
thresholds are working diagnostics, not validated accuracy guarantees.

Preprocessing and inference can also run separately:

```sh
barcodecnv preprocess --evidence dual --outs /path/to/cellranger/outs \
  --lineage-barcodes cells.tsv --out prepared_sample
barcodecnv infer prepared_sample/prepared.h5 --out results \
  --clone-method hierarchical --depth-outlier-probability 0.9
```

`infer` and `run` both execute reference-free discovery, boundary extension,
reference-backed absolute calling inside discovered regions, and grouping of
those calls. No optional clonal-event pass is implemented yet. Regions outside
the discovered domain are **unassessed**, never implicitly diploid.

Counts defaults to `--model total-cn-3`; dual defaults to `--model haplotype-1`.
Other catalogues are `total-cn-6` and `haplotype-large`. Use
`--baseline-ploidy 3` for an independently supported near-triploid baseline.
Ploidy is supplied, not estimated. Evidence/model incompatibilities are rejected
before resource provisioning.

Discovery defaults to 5 Mb arm-aware windows and 64 whole-cell bootstrap
replicates per half; extension uses 1 Mb bins and 128 replicates.
`--bootstraps`, `--extension-bootstraps`, `--discovery-window`, `--extension-bin`,
`--expression-threshold` and `--allele-threshold` expose these controls.
The reciprocal discovery thresholds (3 for expression, 10 for HF) and
split-half acceptance rules remain provisional.

Grouping defaults to `hierarchical` (average linkage); `depth_spectral` remains
available. Both consume only assessed regions, using physical 5 Mb bins of
gain/loss/LOH probabilities. Hierarchical grouping considers 2 through N−1 groups
for N barcodes; `--max-groups` optionally caps that search. Neither
method produces a calibrated probability of clone identity. Spectral includes
its heuristic stopping/rejection rules; hierarchical selects a positive
silhouette, allowing single-barcode groups. A singleton contributes zero to the
silhouette score. Unresolved membership is zero.
Membership support is NaN where not estimated.

Absolute calling defaults to PLN depth emissions and a 5% CN-independent
outlier mixture. `--depth-outlier-probability P` adjusts it (`0 <= P < 1`);
higher values can help under reference mismatch but weaken true depth signal.
PLN inlier rates are log-scale centred. Counts-only and dual fitting both
estimate a baseline offset and noise by default.
Calibration uses the whole sample and is explicitly recorded as such.
`--no-restrict-boundaries` allows fine-grid transitions inside detected regions;
by default CN transitions are restricted to candidate endpoints. No messages
pass across unassessed gaps.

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

* `groups.tsv` and `grouping.json`: membership, method diagnostics and settings.
* `calls.png/pdf` and `signals.png/pdf`: calls, self-centred and reference-relative
  expression, plus observed phase-oriented HF for dual evidence. All panels share
  row order and group boundaries; x is genomic distance. Grey denotes unassessed
  calls or unavailable observations.
* `calls/posterior.npz`: barcode × marker × model-state marginals, assessed mask
  and barcode labels; `calling.json` records model, calibration and depth options.
* `calls/barcode_cn.tsv`: gene-level expected total copy number and assessment flag.
* `calls/discovery/`: detected regions, window scores, extension profiles and
  endpoint diagnostics, plus shared phase and HF checks for dual evidence.
* `calls/discovery/prepared.h5`: self-contained prepared evidence, including
  reference fitting and preprocessing provenance, reusable with `infer`.

Stage snapshot reloading is not implemented yet; prepared evidence remains
loadable with `api.load_prepared`. Outputs are generated from Python objects.
Group-pseudobulk calls and grouping-bootstrap uncertainty have not yet been
migrated to this staged path.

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
seeds = api.discover_subclonal(prepared_dual, options=api.DiscoveryOptions())
discovery = api.extend_regions(seeds, options=api.ExtensionOptions())
calls = api.call_regions(discovery, model=api.HaplotypeCNModelLarge())
# Default: only regions with supported between-barcode state differences.
result = api.group_clones(calls, method="hierarchical", region_filter="supported")
calls.region_status_table()  # Includes supported differences, shared states and unresolved regions.
calls.assess_regions().plot_scores()

windows = discovery.windows_table()
sampling = discovery.expression_sampling_table()  # Half contrasts and bootstrap SD.
extents = discovery.extensions_table()
hf_checks = discovery.hf_confirmation_table()  # Dual only.
probabilities = calls.probabilities  # barcode × marker × model state.
assessed = calls.assessed  # Unassessed entries in probabilities are NaN.
classes = calls.classes  # Baseline-relative CN classes.
total_cn = calls.copy_number_probabilities
barcode_calls = calls.barcode_cn_table()
membership = result.groups_table()
result.save("results")
```

The ownership chain is `result.calls.discovery.prepared`; each object retains
its inputs and diagnostics. `calls.model` supplies state labels and baseline
ploidy. `calls.parameters` supplies fitted likelihood parameters. Dual models
add haplotype copy-state labels, but homolog orientation is not guaranteed
consistent across separate regions. Counts objects have no allele-only fields.

`HaplotypeCNModel1(baseline_ploidy=3)` and
`HaplotypeCNModelLarge(baseline_ploidy=3)` select distinct haplotype catalogues.
`TotalCNModel3States` and `TotalCNModel6States` select total-CN catalogues.
At baseline 3N, CN2 is a loss from baseline; dosage scales as CN/baseline ploidy.
Discovery does not use these catalogues or the fitted reference.

An experimental alternative fits shared boundaries directly from counts or dual
likelihoods, without discovery seeds. Rich barcodes inform common cut positions;
each barcode retains its own CN path and event assignments.

```python
shared_counts = api.fit_shared_boundaries(prepared)
shared_dual = api.fit_shared_boundaries(
    prepared_dual,
    model=api.HaplotypeCNModelLarge(),
    options=api.SharedBoundaryOptions(),
)
shared_dual.boundaries_table()
shared_dual.events_table()
shared_dual.assignments_table()
shared_dual.save("shared-dual")
```

Dual boundaries can use count evidence, allele evidence, or both, including
copy-neutral LOH. CN is fixed within each segment while phase can switch inside
it. The new options learn cut strengths by default; `fit_count_boundaries`
remains a wrapper with the earlier counts defaults. This alternative is not yet
connected to `infer`, `group_clones` or `region_report`. See the
[API path map](docs/API_PATHS.org) and [boundary design](docs/BOUNDARIES.org).

`SharedBoundaryOptions(centromere_policy="include")` uses eligible centromeric
genes and SNPs by default. Choose `"mask"` to exclude those observations while
allowing an event to span the gap, or `"split"` to reproduce independent arm
fits. The counts compatibility wrapper retains the previous splitting default.

## Statistical scope and implementation

Discovery and extension use expression contrasts across barcodes and, in dual
mode, a beta-binomial shared-phase comparison. Expression-only candidates are
valid in dual mode; HF support is an additional evidence channel. Diagnostic
scores, split-half agreement and endpoint bootstrap ranges are retained for
evaluation. They are not calibrated confidence probabilities or p-values.
See [the multistage design](docs/MULTISTAGE.org) for selection rules and limitations.

Grouping and its default call plots use only `difference_supported` intervals.
Set `region_filter="nonclonal"` to also include unresolved candidates, or
`region_filter="all"` to include all assessed regions. The same option is available
in `InferenceOptions` and as CLI `--region-filter`. All absolute calls are retained;
`calls.region_status_table()` reports every interval, and
`calls.plot_summary(region_filter="all")` displays them all.

Classification compares one shared state with a two-state mixture using raw count
likelihoods, integrating uncertainty. Dual evidence preserves allele-specific
contrasts such as 2+0 versus 1+1. Shared-state classification requires informative
agreement and no strong dissent; uninformative barcodes do not manufacture differences.
These are provisional model-evidence categories, not calibrated genetic truth probabilities.
Saved calls include `region_evidence/regions.tsv` and the underlying regional likelihoods;
the gene-level call table also includes `region_status`.

Absolute regional calls reuse the existing count likelihoods and HMM engine.
Dual calls and depth calibration use the shared phase-path distribution learned
during discovery. Each barcode retains its own haplotype copy numbers, including
which homolog is gained or lost. Discovery saves normalized log SNP marginals and
posterior conditional transitions in `phase_paths.npz`; these preserve correlated
uncertainty in switch locations within each discovery window. Separate windows
remain independent phase blocks. Calling integrates the transferred paths with
the existing CN × phase HMM, initialized at the correct marginal when a region
starts inside a block. The original phase prior is replaced, not multiplied in
again. Loci without a discovery estimate retain the genetic-distance process.
`calling.json` records `absolute_phase="shared_discovery_paths_v1"`.

The integration is exact conditional on the fitted phase distribution. Learning
phase uses plug-in AF estimates from the same sample, so this is still empirical
Bayes, not an exact simultaneous phase/CN posterior across all barcodes. It does
not integrate uncertainty in fitted AFs, between discovery blocks, or in the
phase model itself. Older discoveries containing only `shared_phase.npy` retain
independent-marginal transfer (`shared_discovery_marginals_v1`); rerun discovery
to obtain correlated paths. Saved old calls retain their recorded interpretation.
Calibration caches include the phase marginals and transitions and reject changed
phase inputs. `shared_phase` remains available for plotting and compatibility.
Fitted reference, offset/noise, selected regions and grouping are also conditioned
on, so posteriors do not propagate all upstream uncertainty.
Selection can retain reference-mismatched shared calls
inside an interval where a genuine subclonal difference was detected.

`evidence.py` and `resource_set.py` own inputs and provisioning; `discovery.py`,
`discovery_phase.py`, `discovery_confirmation.py` and `region_extension.py` own
reference-free detection and its diagnostics. `regional.py` owns restricted
calling and grouping, and `stages.py` owns typed results and serialization.
Models own states and compatible numerical workspaces; `hmm.py` only consumes
potentials. `api.py` composes these stages; the CLI delegates to it.
The older whole-genome workflow remains internal while its numerical regression
checks are retained; it is no longer the public inference pipeline.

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
The prepared `cell-counts-v2` bundle stores sparse CSC matrices (feature × cell),
explicit cell/gene/SNP labels, original library sizes and zero-based grid indices.
`CellBundle`, `read_bundle` and `write_bundle` in `barcodecnv.bundle` provide the
same boundary for programmatic loading. Existing v1 bundles remain readable;
additional legacy cell metadata is ignored.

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
