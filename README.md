<img src="docs/assets/logo.png" alt="Two lineage barcodes beside copy-number heatmap blocks" width="420">

BarcodeCNV is a CNV-calling tool designed for static-barcode lineage tracing single cell RNA sequencing.
Here, static-barcode lineage tracing means transducing cells with inherited, expressed static nucleotide sequence barcodes (systems such as LARRY, CellTag, WILDseq, SPLINTR).

BarcodeCNV uses static lineage barcodes to pool sparse single-cell RNA counts, identify supported groups of genetically similar barcodes, and estimate their copy-number alterations.
The aim is to support genotype-phenotype analysis while leaving weakly supported memberships unresolved.
There are two evidence modes, **expression** and **dual**; expression uses gene counts only and can thus proceed from a suitable matrix or `scanpy` object, dual additionally uses haplotype frequency (HF) data and requires a BAM and a population haplotype reference (provided for hg38).

BarcodeCNV fits cohort-shared copy-number boundaries jointly across lineage barcodes from reference-backed expression counts (and phased haplotype frequencies in dual mode), then groups barcodes into clones by integrating segment-level copy-number likelihoods (`clone_profile`).
Both subclonal and clonal copy-number alterations are inferred on the shared partition.

For constraint-based grouping, use the shared-boundary calls and a regional
contrast table containing barcode IDs in `barcode1` and `barcode2`. If the
table includes a boolean `accepted` column, only accepted contrasts contribute.

```python
from barcodecnv import api

placement = api.place_constraint_barcodes(calls, contrasts)
print(placement.placements[["barcode", "allowed_groups", "group", "status"]])
clone_states = placement.grouping.call_clone_states()
```

The `allowed_groups` column records the original constraint options. A missing
final `group` denotes an abstention. `placement.comparisons` gives the predictive
score for each allowed pair and `placement.panels` identifies the supporting
segments. See the [placement checkpoint](scripts/contrast_only/baselines/placement/README.md)
for the decision rule and cohort replay commands.

# Quick Start

The [joint-cuts checkpoint](scripts/contrast_only/baselines/README.md) gives the
reproducible RBL1 and Watermelon workflows, including molecule-aware dual evidence,
genomic-profile grouping, strict regional contrasts and the known limitations of each.

Choose one installation route below; no manual repository clone is needed.
These instructions support **Linux x86_64** and start from **hg38 Cell Ranger
outputs**, using the B-cell normal expression panel by default. Supply a
`cells.tsv` file with `cell` and `barcode` columns mapping cell IDs to lineage
barcodes. Each run treats the selected cells as one cohort from one donor.


Clone grouping can use a shared genotype prior for each region with
`CloneProfileOptions(root_divergence=0.03)` or `--root-divergence 0.03`.
Each clone inherits the cohort genotype or redraws from the model state prior
with the supplied probability. This experimental option changes how much
shared alterations count against splitting clones. On the frozen RBL1 regional
likelihoods it also split several reviewed groups. The default retains independent
clone priors. After calling clone states, `cohort_table()` reports support for
a common altered genotype and for genotype disagreement among the assigned clones.

The experimental shared-reference backend takes prepared counts or dual
evidence. `api.infer_cohort` discovers shared
breakpoints and estimates clone memberships across all fitted segments.
For dual evidence, pass a gene annotation as `ase_annotation` and a positive
`ase_probability` to model allelic imbalance shared across the sites of a gene
in one barcode.

Supply `parameters` to use an existing calibration. Omit it to fit the
expression offset and dispersion across the selected domains, or pass
`fit_depth=True` to initialize from supplied parameters. The calibration
uses the first fit's boundaries and clone memberships. It alternates
offset and dispersion updates with copy-number, gene-scale and dual
allelic posterior updates, then repeats discovery and grouping with the
fitted calibration. The fitted values and calibration history are saved in
`grouping.settings`. Regions restrict the calibration data as well as
discovery. `api.calibrate_cohort_depth(grouping.domains)` exposes the
fixed-geometry fit separately.

For dual discovery, `phase_inner_iterations=8` lets donor phase, copy states,
segment frequencies and gene-level allelic imbalance update up to eight times
with the RNA reference held fixed. The next full step updates the reference
and checks convergence. The default of zero runs the original update schedule.
Both optimize the same objective, and the update order can affect the local
optimum. This option applies to discovery inside `api.infer_cohort` and
`api.iter_cohort_boundary_fits`.

For counts or dual discovery, `accelerate_profiles=True` speeds up the
frequency and reset fits used to score proposed breakpoint sets. It uses
recent EM updates to propose a larger step and accepts it only when it
improves the penalized objective over the ordinary EM step. The default is
`False`. Both schedules check convergence with an ordinary EM update.

`profile_reference_edges=True` asks native discovery to check whether a
breakpoint can move once the expression reference scales adjust to the new
segment assignments. At an otherwise converged solution, it checks every legal
position between the neighboring cuts. An improving move triggers a full
nuisance refit and another search. This experimental option keeps the number
of cuts fixed during the additional check and uses the same gene likelihood,
state priors and boundary penalty as discovery.

When all barcodes share one fitted copy-number chain, a gene absent from
the external reference has no absolute dosage information. A cut can move
past that marker if there is also no informative allele observation there.
Regional review shows the span of equivalent placements and retains the
selected gap in `fitted_start` and `fitted_end`. Whole-gene calls require
the gene to lie inside the same segment at every equivalent placement.

Different initializations can reach identical fitted distributions before
their first boundary search. Within a domain, the native engine reuses that
search when the one-segment fits have identical phase, gene-reference and
ASE distributions, frequencies, resets, score and convergence status. The
initialization record names the earlier start in `reused_start`. Distinct
fitted distributions continue through separate searches.

```python
from barcodecnv import api

grouping = api.infer_cohort(prepared, model=model, parameters=calibration)
if grouping.converged:
    print(grouping.memberships)  # barcode, group (0 means unresolved)
    for workspace, posterior, resets in grouping.domains:
        review = api.review_cohort_region(prepared, workspace, posterior)
```

Each cut allows a barcode to keep its copy state or draw a new one from a
segment-specific distribution. Counts-only discovery also tries boundaries
from a common trajectory across all barcodes. The unrestricted model refits
and ranks each proposed partition. During grouping, the cut locations stay
fixed. Each candidate clone contributes one copy-number chain. The fit
updates gene reference scales, donor phase, gene-level allelic imbalance,
state frequencies and reset probabilities as membership changes. By default
the grouper compares a start from the barcode fits with a start that pools
the informative barcodes into one clone. Both can split or merge clones.
`grouping.initializations` reports the scores and convergence of each start.
Pass `common_clone_start=False` to reproduce the single-start search.

`api.iter_cohort_boundary_fits` exposes the individual boundary fits before
grouping. Pass its saved `(workspace, fit)` pairs to
`api.group_cohort_fits(prepared, fits)` to reuse the boundaries. The supplied
domains must be disjoint and converged. A subset gives a regional grouping.
An empty assessment returns group zero for each barcode and no score.
`grouping.history` records objective values and convergence diagnostics.
Whole-genome validation is tracked in the [rethink roadmap](RETHINK_TODO.md).

### Save and review a native cohort fit

Pass `out=` to `api.infer_cohort` or call `grouping.save("native-fit")`.
The directory includes the prepared evidence, barcode memberships in
`groups.tsv`, and a versioned archive of each domain's fitted CN, phase,
reference and ASE distributions. Each domain retains its cut positions,
reset probabilities, state frequencies and gene-scale quadrature. Reload the
fit in a fresh process for regional review or full-annotation gene calls.

```python
grouping = api.load_result("native-fit")
workspace, posterior, resets = grouping.domains[0]
review = api.review_cohort_region(grouping.prepared, workspace, posterior)
genes = api.cohort_gene_calls(grouping.prepared, workspace, posterior, gene_gtf)
```

To test whether altered genes biased a normal panel mixture, call
`api.refit_cohort_reference(grouping, gene_gtf, holdout_regions=regions)`.
This optional update fits the panel to whole genes in segments with at least
95% probability that all assessed clones have the baseline state. Dual fits
require the baseline haplotype configuration at the supplied ploidy. Supply
`reference_panel=` when the input has no attached panel fit. The returned
`FittedReference` records the original and refitted weights, training genes
and a held-out comparison against both the original reference and a mixture
fit on all eligible training genes. To rerun inference with this profile,
pass `api.with_reference(grouping.prepared, fitted_reference)` to
`api.infer_cohort`.

For the same workflow from the CLI, supply the prepared counts or dual bundle
and a JSON configuration. An empty object requests fitted calibration with the
native defaults. This example supplies dispersion 0.04 and log offset 0.01.

```json
{
  "parameters": {"alpha": 0.04, "mu": 0.01},
  "options": {"focal_candidates": 12},
  "accelerate_profiles": true
}
```

```sh
barcodecnv infer-cohort prepared.h5 --config fit.json --out native-fit
```

The same configuration works with `barcodecnv infer prepared.h5
--cohort-config fit.json --out native-fit` and with `barcodecnv run` from
raw counts or BAM plus counts. Set the inference model and grouping seed
in the JSON. On `run`, the command-line `--seed` controls preprocessing.
In Python, pass `api.CohortInferenceOptions(...)` to `api.infer` as
`options=` or to `api.run_pipeline` as `inference=`. Both return a
`CohortCloneResult`; dual input estimates donor phase from measured alleles.

The configuration accepts the inference arguments of `api.infer_cohort`.
For dual data, `parameters` also accepts `allele_logit_bias`. The optional
`model` object takes a built-in model `type` such as `HaplotypeCNModelLarge`
and a `fields` object with its settings. The `options`, `depth_options` and
`grouping_options` objects override their native defaults. An
`ase_annotation` path is relative to the configuration file. The output
directory must be new.

### Breakpoint uncertainty in gene calls and grouping

To carry uncertainty about the placement of a discovered set of cuts into
gene calls, use a fitted domain from `grouping.domains`.

```python
workspace, posterior, resets = grouping.domains[0]
locations = api.cohort_boundary_locations(workspace, posterior, resets, radius=3)
conditional = locations.condition()
cut_gaps = conditional.gaps_table()
gene_states = conditional.gene_probabilities(gene_gtf, genome=prepared.genome)
```

Each layout places all cuts in genomic order. The barcodes share one layout
and one donor phase component. The model integrates clone copy-number paths
at the fitted reference, phase, ASE, frequency and reset parameters. It
conditions on the discovered number of cuts. The default prior gives equal
mass to each allowed layout of marker gaps. `location_prior="base"` gives
equal mass to each allowed tuple of physical breakpoint positions. Positions
within a gap are uniform under both priors. A radius counts marker gaps on
each side of the source cut. Use `radius=None` to include the whole domain
when the layout count and memory fit the explicit budgets. A finite radius
conditions all probabilities on that neighborhood.

The gene table covers annotated genes fully inside the assessment, including
unmeasured genes. Each row reports the probability that the entire gene lies
in one segment and the probabilities that all bases are baseline, all are
altered, or the gene spans both states. Gene coordinates are zero-based and
half-open. The gap table gives inclusive endpoints for the possible interbase
cut coordinates. A barcode with unresolved membership has missing state
probabilities.

To compare clone memberships over alternative placements, pass the location
objects from disjoint domains to
`api.group_cohort_locations(prepared, locations_by_domain)`. The search
integrates the location prior once per domain for each proposed partition.
Its `domains` contain the location posteriors conditional on the selected
membership. Check `budget_exhausted` before interpreting the result.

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
  --boundary-penalty 5.0 --depth-outlier-probability 0.05
```

`infer` and `run` both execute cohort-shared boundary inference (`fit_shared_boundaries`) followed by likelihood-integrated clone grouping (`group_clones` with `clone_profile`). Both subclonal and clonal events are called on the shared segment partition. Uncovered spans are **unassessed**, never implicitly diploid.

Counts defaults to `--model total-cn-3`; dual defaults to `--model haplotype-1`.
Other catalogues are `total-cn-6` and `haplotype-large`. Use
`--baseline-ploidy 3` or `--baseline-ploidy 4` for an independently supported
near-triploid or whole-genome-doubled baseline.
Ploidy is supplied, not estimated. Evidence/model incompatibilities are rejected
before resource provisioning.

Shared boundary search controls are exposed via `--boundary-penalty`,
`--no-learn-reset-probabilities`, `--centromere-policy` (`include`, `mask`, or `split`),
and `--search-threads`. Grouping uses `clone_profile` (selecting `difference_supported`
segments by default; override with `--region-filter nonclonal` or `all`).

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

* `groups.tsv`, `grouping.json` and `stage.json`: clone membership, method diagnostics, settings and versioned stage snapshot.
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
# Default: only segments with supported between-barcode state differences.
result = api.group_clones(calls, method="clone_profile", region_filter="supported")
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

Grouping and its default call plots use only `difference_supported` segments.
Set `region_filter="nonclonal"` to also include unresolved candidates, or
`region_filter="all"` to include all assessed segments. The same option is available
in `InferenceOptions` and as CLI `--region-filter`. All segment calls are retained;
`calls.region_status_table()` reports every interval, and
`calls.plot_summary(region_filter="all")` displays them all.

Classification compares one shared state with a two-state mixture using segment
log-likelihoods, integrating uncertainty. Dual evidence preserves allele-specific
contrasts such as 2+0 versus 1+1. Shared-state classification requires informative
agreement and no strong dissent; uninformative barcodes do not manufacture differences.
These are provisional model-evidence categories, not calibrated genetic truth probabilities.
Saved calls include `region_evidence/regions.tsv` and the underlying segment likelihoods;
the gene-level call table also includes `region_status`.

`evidence.py` and `resource_set.py` own inputs and provisioning;
`shared_boundaries.py`, `boundary_evidence.py` and `shared_boundary_result.py`
own cohort-shared boundary inference and event summaries; `clone_grouping.py`
and `grouping_profile.py` own likelihood-integrated clone grouping; `stages.py`
and `stage_io.py` own typed results and versioned serialization. Models own
states and compatible numerical workspaces; `hmm.py` only consumes potentials.
`api.py` composes these stages; the CLI delegates to it.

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
