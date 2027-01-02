# Architecture, Performance, and File Formats

This reference documents the codebase organisation, Numba compilation and threading model, and persistent on-disk schemas for contributors and pipeline integrators.

---

## 1. Package Layout (`src/barcodecnv/`)

The package has root entry/orchestration modules (`__init__.py`, `__main__.py`, `api.py`, `cli.py`, `output.py`, `stage_io.py`), seven internal subpackages (`core/` including `core/numerics/`, `io/`, `prep/`, `calling/`, `grouping/`, `cells/`, `plotting/`), and bundled human and mouse paralog tables under `data/`. `tests/test_architecture.py` checks that the dependency graph across packages is acyclic.

**Where to put new code**

- Keep the workflow in `api.py` and stage modules in `prep/`, `calling/`, `grouping/` and `cells/`. They validate inputs, choose the model and stages, adapt tables and bundles, manage checkpoints, log progress and assemble results. Both `call_boundaries()` and `infer()` resolve the same boundary plan and run the same search.
- Stage 2 builds `EvidenceChannels` once. Each ploidy candidate produces its own `AssembledEvidence` with its likelihoods, prior, offset nodes, weights and optional marginal. Keep the winning record together through placement and diagnostics. Tree starts own their mutable working arrays. Competing topology proposals receive read-only views of the pooled likelihoods.
- Put numerical algorithms in `core/numerics/`. Pass arrays, scalars or an objective function across the boundary. For example, `calling/calibration.py` owns the score cache and checkpoint, while `core/numerics/calibration.py` decides which offsets and noise levels to evaluate. The search can be tested without a prepared dataset or filesystem.
- Keep dependencies pointing into `core/`. Import named functions directly from their owning numerical module. Underscored helpers stay inside core. The architecture tests also restrict imports of Numba, SciPy optimisation and interpolation, and low-level quadrature backends to this layer.

```text
src/barcodecnv/
├── __init__.py          # Re-exports the curated public workflow API from api.py
├── __main__.py          # Entry point for python -m barcodecnv
├── api.py               # High-level typed workflow API (CountsEvidence, DualEvidence, preprocess, infer, ...)
├── cli.py               # Subcommand CLI (setup, preprocess, infer, run, signal, fit-reference, assign-cells)
├── output.py            # Full-gene interval/region/clone annotation tables backed by core/gene_overlap & io/prepared_io
├── stage_io.py          # Checksum-verified stage.json + stage_arrays.npz persistence (load_result)
├── data/                # Human and mouse clusters and tandem paralogs, human high-identity paralogs
├── core/                # Dependency-free domain primitives and pure numerical/Numba kernels
│   ├── genome.py        # Assembly definitions, PAR/chrY boundaries, contig & gene-ID normalisation
│   ├── cn_states.py     # CN state label parsing, formatting, and state grouping
│   ├── haploid.py       # Haploid karyotype / autosomal-B-loss masking helpers
│   ├── gene_overlap.py  # Vectorized 0-based half-open interval vs 1-based inclusive gene overlap
│   ├── options.py       # Option validation and stage-option merging helpers
│   ├── provenance.py    # Typed ReferenceProvenance, ParalogProvenance, SexProvenance dataclasses
│   └── numerics/        # Pure math, quadrature, HMM, and Numba kernels (all @njit & polynomial quadrature confined here)
│       ├── logmath.py / quadrature.py / quadrature_rules.py / distributions.py / depth.py
│       ├── calibration.py / cell_profiles.py / clonal_emissions.py / clonal_hmm.py / discriminant.py / matching.py / ploidy.py / reference.py / tree_scoring.py
│       ├── rna_drift.py / tree_offsets.py  # Held-out drift calibration and tree-adapted reference quadrature
│       ├── gene_variance.py  # Gene-specific excess RNA variance and dispersion batches
│       ├── hf_orientation.py  # Allele-only phase paths estimated from other barcodes
│       ├── rna_nuisance.py  # Dosage conditioning and posterior RNA shifts
│       ├── physical_phase.py  # Binary elimination for molecule-linked phase switches
│       ├── phase_comparison.py  # Batched shared-phase scores for competing trees
│       ├── regulatory.py  # Gene-level regulatory allele likelihoods
│       ├── phase_guides.py / phase_tree.py / shared_phase.py / hmm.py / joint_forward.py / boundary_phase.py / boundary_transitions.py / boundary_evidence_kernels.py
│       └── segment_grid.py / segment_evidence_kernels.py / clone_tree_kernels.py / flat_mixture_kernels.py / flat_mixture_polish.py / cohort_root.py / smoothing.py
├── io/                  # Data structures, expression adapters, HDF5 bundles
│   ├── fs.py            # Leaf filesystem/locking/hashing/atomic-JSON/BAM-index/array primitives
│   ├── bundle.py        # CellBundle + barcodecnv-bundle-v1 HDF5 reader/writer
│   ├── data.py          # Immutable Grid, Loci, GeneCounts, AlleleCounts, PreparedCounts
│   ├── expression.py    # from_10x(), from_anndata(), ExpressionInput
│   ├── anndata_input.py # Strict raw-count & library-size validation for AnnData
│   ├── barcode_filter.py # Lineage label validation and filtering after cell alignment
│   ├── loading.py       # GTF / coordinate parsing, cell maps, genetic maps, allele table normalization
│   ├── prepared_io.py   # Versioned prepared.h5 envelope (bundle + provenance + compact PanelSummary + ploidy + gene check)
│   ├── stage_codec.py   # Typed serialization codecs
│   └── software_identity.py  # Package/dependency/source SHA-256 provenance snapshots
├── prep/                # Resource provisioning, reference fitting, BAM/molecule allele pipelines, ploidy
│   ├── resources.py     # `barcodecnv setup`, checksum-verified downloads, auto/managed/path tool setup
│   ├── resource_set.py  # Resources & ResourceStore (relocatable config.json schema v1)
│   ├── downloads.py     # Resumable HTTP downloader with ETag/Last-Modified & SHA-256 verification
│   ├── reference.py     # ReferencePanel reader, mixture fitters, cohort_self_reference()
│   ├── evidence.py      # CountsEvidence, DualEvidence, PreparedCountsEvidence, PreparedDualEvidence, with_reference
│   ├── pipeline.py      # Unified high-level preprocessing coordinator (counts, allele-table, and BAM dual modes)
│   ├── bam_pipeline.py  # Native BAM counting, phasing, and molecule-counting orchestration
│   ├── phasing.py       # Pooled germline genotype selection & per-chromosome Beagle phasing
│   ├── tools.py         # External tool resolution, subprocess logging (Commands), config discovery, provenance
│   ├── preprocessing.py # Preprocessing CLI and settings
│   ├── preprocessing_checkpoints.py  # Workspace locking, sampled large-file fingerprinting (>64 MiB), & validated stage checkpoints (--resume)
│   ├── preprocessing_io.py / preprocessing_settings.py
│   ├── allele_counting.py / measured_alleles.py
│   ├── read_patterns.py # Decode and validate native physical read patterns
│   ├── molecule_counting.py # One-vote-per-molecule collapse and assembly of phase-link blocks
│   ├── panel_builder.py # Schema-1 ReferencePanel builder from AnnData or count tables
│   ├── paralogs.py      # Tandem-paralog expression collapsing & high-identity paralog SNP masking
│   ├── ploidy.py        # 100 Mb window HF soft-voting ploidy diagnostic
│   └── sex_chromosomes.py # Donor sex inference, chrX PAR/XCI, and per-arm chrY karyotyping
├── calling/             # CN/phase HMM models, depth calibration, shared-boundary search, clonal caller
│   ├── model.py         # HaplotypeCNModel1 / HaplotypeCNModelLarge + beta-binomial allele likelihoods
│   ├── total_cn.py      # TotalCNModel3States / TotalCNModel6States
│   ├── allele_genes.py  # Original gene spans for allele evidence after RNA row collapsing
│   ├── depth_controls.py / joint.py / phase_paths.py / posterior.py / workspaces.py  # Prepared phase and explicit posterior chains
│   ├── calibration.py / calibration_checkpoint.py / fitting.py
│   ├── shared_boundaries.py / shared_boundary_result.py / boundary_evidence.py / breakpoint_merge.py / focal_proposals.py
│   ├── clonal_hmm.py / clonal_corroboration.py  # Exploratory clonal HMM (NB-inverted detection, callable LOH, shrunk reference)
│   └── region_states.py / results.py / signal.py
├── grouping/            # Two-layer clone grouping, F81 clone tree, clone-state calling
│   ├── options.py           # Partition priors, evidence settings and grouping options
│   ├── grouping_result.py   # CloneGroupingResult, derived states and tables
│   ├── hf_tracks.py        # Matched observed and phase-adjusted haplotype bins
│   ├── nuisance.py          # Align reported clone dosages and replay fitted RNA effects
│   ├── export.py            # Grouping reports, figures, snapshot and summary
│   ├── reference_resolution.py  # Reference selection and mismatch diagnostics
│   ├── segment_inputs.py    # Shared pseudobulk, states and marker indices
│   ├── allele_channel.py    # ASE marginalisation, omission diagnostics and phase records
│   ├── segment_evidence.py  # Layer 1: RNA drift, reference offsets and channel assembly
│   ├── subclonal_mixture.py # Layer 2 orchestration: auto self-ref fallback, Stage-2 segment likelihoods, placement
│   ├── flat_mixture.py / tree_contraction.py  # Flat VB mixture & opt-in allele-corroborated edge collapse
│   ├── clone_tree.py / clone_tree_placement.py  # Unrooted F81 VB clone tree, topology moves, clade placement
│   ├── adaptive_tree.py    # Compare tree proposals on a common reference-offset grid
│   ├── local_topology.py   # Distinct local rearrangements of an unrooted tree
│   ├── regulatory.py       # Compare local topologies and clone mergers under shared phase
│   ├── partition_fit.py    # PartitionFit and TreeFit carry membership, scores and fitted parameters
│   ├── shared_phase.py     # Fixed-tree phase integration for placement and assigned clone states
│   ├── reporting.py        # Descriptive group annotations after fitting
│   ├── clone_states.py      # CloneStateCallResult, conflict tests, gene_table(), annotated_table()
│   └── compose.py / clonal_anchors.py  # ComposedCloneStatesResult, clonal + subclonal composition & self-ref anchoring
├── cells/               # Expression-based assignment to established clones
│   ├── cell_assignment.py   # fit_cell_assigner(), calibrate_cell_assignment(), assign_cells()
│   ├── cell_discriminant.py # Ridge multinomial logistic classifier
│   └── cell_assignment_anndata.py
└── plotting/            # Matplotlib figures (non-interactive Agg safe, Editorial Lato theme)
    ├── style.py / genomic_plot.py / cn_plotting.py / plotting.py
    ├── stage_plotting.py / clone_state_plotting.py / clonal_plotting.py / region_detail_plotting.py
    └── informativeness_plotting.py / tree_plotting.py
```

### Public API surface

`import barcodecnv` (and `from barcodecnv import api`) exposes the curated public workflow API defined in `api.__all__`. All internal modules communicate across subpackages via explicit relative imports; `cli.py` is a thin argument parser delegating directly to `api.py`.

---

## 2. Numba Compilation and Threading

Performance-critical numerical loops are compiled with Numba (`@njit(cache=True)`), caching bytecode in `__pycache__` across runs:

| Kernel                                    | Module                                                                                             | Role & Parallelism                                                                                                                                           |
|-------------------------------------------|----------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `integrate_serial` / `integrate_parallel` | `core/numerics/quadrature.py`                                                                      | Cached PLN cubic spline table (bounds), nested trapezoidal fast path, and adaptive 7/15-point Gauss–Kronrod PLN fallback (`nogil=True`, `prange`, controlled by `--likelihood-threads`, capped by `NUMBA_NUM_THREADS`). |
| Forward/backward & boundary scoring       | `core/numerics/hmm.py`, `core/numerics/joint_forward.py`, `core/numerics/boundary_evidence_kernels.py` | Exact CN $\times$ phase HMM sweeps and segment-tree phase products; candidate boundary moves run across `ThreadPoolExecutor(max_workers=search_threads)` releasing the GIL inside Numba. |
| `_unit_transfer` & RNA `xi_grid` accumulation | `core/numerics/segment_evidence_kernels.py`                                                    | Exact $2 \times 2$ log-semiring transfer matrices over gene islands for ASE marginalisation and fused parallel PLN cubic-table RNA accumulation.             |
| `f81_bp_step` & flat mixture polishing   | `core/numerics/clone_tree_kernels.py`, `core/numerics/flat_mixture_kernels.py`, `core/numerics/flat_mixture_polish.py` | Exact $O(Q R E S)$ upward–downward F81 belief propagation, edge transition expectations, and parallel partition scoring/polishing.                           |

> **Contributor note on Ruff `B905`:** Numba's compiled `zip()` does not accept `strict=True`, so `B905` is intentionally disabled in `pyproject.toml`.

---

## 3. Persistent File Formats

### 3.1 `prepared.h5` (`barcodecnv-bundle-v1` + `barcodecnv-prepared` v1)

Written by `io/bundle.py` and `io/prepared_io.py`; loaded via `barcodecnv.load_prepared(path, require_versioned=True)`.

Root HDF5 attributes:
- `bundle_schema = "barcodecnv-bundle-v1"`
- `prepared_schema = "barcodecnv-prepared"`, `prepared_schema_version = 1`
- `evidence_kind = "counts" | "dual"`, `genome = "hg38" | "mm10" | "mm39"` (dual requires `hg38`), `prepared_status = "complete"`
- `prepared_manifest` (JSON checksum manifest of every dataset/group) and `producer_software_identity`

HDF5 hierarchy (all sparse count arrays and numeric datasets use `gzip` level 4 compression):

```text
/
├── grid/
│   ├── chrom, start, end                  # Unified genomic marker axis
├── genes/
│   ├── id, marker                         # Gene IDs and indices into /grid
│   ├── start, end                         # Embedded 1-based gene spans (enables gene islands without external GTF)
│   └── reference_fraction                 # Normal/self reference fractions
├── cells/
│   ├── id, barcode, library               # Cell IDs, lineage barcodes, whole-assay UMI totals
├── counts/
│   └── expression/{data,indices,indptr,shape}   # CSC sparse int64 matrix (genes x cells)
├── snps/                                  # Dual bundles (empty for counts-only)
│   ├── marker, position, genetic_cm, het
│   ├── physical_phase_transitions         # (L-1, 2, 2) physical phase-conditioned transitions (when BAM-backed)
│   ├── h1/{data,indices,indptr,shape}     # CSC sparse int64 molecule-collapsed H1 votes
│   └── h2/{data,indices,indptr,shape}     # CSC sparse int64 molecule-collapsed H2 votes
├── allele_evidence/                       # Measured allele counts, derivation and compressed read patterns
├── fitted_reference/                      # Compact PanelSummary (metadata, weights, audit — never raw panel matrix)
├── ploidy/                                # Automatic HF ploidy votes & diagnostics (dual bundles)
└── preparation_provenance                 # Full JSON provenance record (including provenance["paralogs"] cluster & SNP-mask audit)
```

`prepared.h5` stores raw allele measurements in
the optional `allele_evidence` group. Its schema is `measured-derived-v3`.
The group stores cell IDs, VCF records, sparse REF and ALT counts, optional
other-base counts and an optional `derived` group for phase assignments.
When present, `read_patterns` contains the original compressed
`same-alignment-v2` binary stream. The reader checks its cell and variant
digests before using the patterns for molecule counting.

### 3.2 `snapshot/` (`stage.json` + `stage_arrays.npz`, schema v2)

Saved analysis stages (`snapshot/` inside inference output directories, plus `clone_states/` and `composed_clone_states/` directories) write a versioned JSON metadata envelope (`stage.json`) alongside a compressed NumPy archive (`stage_arrays.npz`) with SHA-256 integrity checks.

In schema v2, snapshots are **detached**—they never duplicate `prepared.h5`. Instead, they persist lightweight `grid`, `gene_markers`, `barcodes`, `barcode_cell_counts`, a full immutable-evidence `prepared_fingerprint`, `effective_reference_fractions`, Stage-2 `segment_log_likelihoods` and joint-offset grids (`segment_offset_log_likelihoods`, `segment_offset_log_weights`), and cached `clonal_profile` / `subclonal_states` / `composed_clone_states`. `barcodecnv.load_result(path)` validates every member before reconstructing the typed Python result object (`SharedBoundaryResult`, `CloneGroupingResult`, `CloneStateCallResult`, or `ComposedCloneStatesResult`) ready for tables and summary/clone/tree plots. Passing `prepared=...` to `load_result(path, prepared=prepared)` (or calling `result.with_prepared(prepared)`) verifies the bundle fingerprint, restores the effective `reference_fractions`, and unlocks raw-evidence methods such as `plot_signals()` and `plot_subclonal_region()`. Pre-`v0.7.0` schema v1 snapshots are not supported; re-run inference to generate a v2 snapshot.

### 3.3 Resource cache `config.json` (`barcodecnv-resources` v1)

Written by `barcodecnv setup` under `<cache_root>/<genome>/config.json`:
- `"schema": "barcodecnv-resources"`, `"schema_version": 1`
- All cache-internal paths (`resources`, managed `tools`, `expression_panels`) are stored **relative to `config.json`'s parent directory**, making the entire cache directory freely relocatable across filesystems or container mounts.
- Expression panels are registered under `expression_panels` by name (e.g. `"b-cells-v2"`, `"lung-epithelium-v1"`, `"immune-v1"`) and never applied implicitly unless requested via `--reference-panel`.

---

## 4. Development and Testing

Install the [native build dependencies](../guide/installation.md#rust-counter-for-source-installs) and samtools for the synthetic BAM fixtures.

```sh
uv sync --locked
uv run pre-commit install
cargo build --manifest-path native/Cargo.toml --release --locked
cargo test --manifest-path native/Cargo.toml --release --locked
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

- Python 3.13 is pinned via `.python-version` and `uv.lock`.
- `.github/workflows/ci.yml` builds and tests the Rust counter, runs Ruff lint and format checks, then runs the Python test suite.
- Conda packaging lives under `packaging/conda/` and is built/published by `.github/workflows/conda-release.yml` on `v*` release tags.
