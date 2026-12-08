# Architecture, Performance, and File Formats

This reference documents the codebase organisation, Numba compilation and threading model, and persistent on-disk schemas for contributors and pipeline integrators.

---

## 1. Package Layout (`src/barcodecnv/`)

The package has root entry/shared modules (`__init__.py`, `__main__.py`, `api.py`, `cli.py`, `genome.py`, `stage_io.py`, `_cn_states.py`, `_numba_math.py`, `_options.py`), six focused internal subpackages, and bundled GRCh38 paralog tables under `data/`:

```text
src/barcodecnv/
├── __init__.py          # Re-exports the curated public workflow API from api.py
├── api.py               # High-level typed workflow API (CountsEvidence, DualEvidence, preprocess, infer, ...)
├── cli.py               # Subcommand CLI (setup, preprocess, infer, run, signal, fit-reference, collect-cells)
├── genome.py            # Dependency-free GRCh38 coordinates, PAR/chrY boundaries, contig & gene-ID normalisation
├── _cn_states.py        # Dependency-free CN state label parsing, formatting, and state grouping
├── _numba_math.py       # Shared Numba log-sum-exp primitives and phase transition compression
├── _options.py          # Option validation and stage-option merging helpers
├── stage_io.py          # Checksum-verified stage.json + stage_arrays.npz persistence (load_result)
├── data/                # Bundled GRCh38 Ensembl tandem-paralog & high-identity paralog tables (.tsv.gz)
├── io/                  # Data structures, expression adapters, HDF5 bundles
│   ├── fs.py            # Leaf filesystem/locking/hashing/atomic-JSON/BAM-index/array primitives
│   ├── bundle.py        # CellBundle + barcodecnv-bundle-v1 HDF5 reader/writer
│   ├── data.py          # Immutable Grid, Loci, GeneCounts, AlleleCounts, PreparedCounts
│   ├── expression.py    # from_10x(), from_anndata(), ExpressionInput
│   ├── anndata_input.py # Strict raw-count & library-size validation for AnnData
│   ├── loading.py       # GTF / coordinate parsing, cell maps, genetic maps, allele table normalization
│   ├── prepared_io.py   # Versioned prepared.h5 envelope (bundle + provenance + compact PanelSummary + ploidy)
│   ├── stage_codec.py   # Typed serialization codecs
│   └── software_identity.py  # Package/dependency/source SHA-256 provenance snapshots
├── prep/                # Resource provisioning, reference fitting, BAM/molecule allele pipelines, ploidy
│   ├── resources.py     # `barcodecnv setup`, checksum-verified downloads, auto/managed/path tool setup
│   ├── resource_set.py  # Resources & ResourceStore (relocatable config.json schema v1)
│   ├── downloads.py     # Resumable HTTP downloader with ETag/Last-Modified & SHA-256 verification
│   ├── reference.py     # ReferencePanel reader, mixture fitters, cohort_self_reference()
│   ├── evidence.py      # CountsEvidence, DualEvidence, PreparedCountsEvidence, PreparedDualEvidence, with_reference
│   ├── provenance.py    # Typed ReferenceProvenance, ParalogProvenance, SexProvenance dataclasses
│   ├── gene_annotation.py # 0-based half-open interval/gene overlap tables
│   ├── pipeline.py      # Unified preprocessing lifecycle coordinator (counts, allele-table, and BAM dual modes)
│   ├── phasing.py       # Pooled germline genotype selection & per-chromosome Beagle phasing
│   ├── tools.py         # External tool resolution, subprocess logging (Commands), config discovery, provenance
│   ├── preprocessing.py # CLI parser/entry point and backwards-compatible facade
│   ├── preprocessing_checkpoints.py  # Workspace locking, sampled large-file fingerprinting (>64 MiB), & validated stage checkpoints (--resume)
│   ├── preprocessing_io.py / preprocessing_settings.py
│   ├── allele_counting.py / measured_alleles.py
│   ├── read_patterns.py # samtools primary-alignment physical read-pattern catalogue
│   ├── molecule_counting.py # One-vote-per-molecule collapse + exact binary VE physical phase conditioning
│   ├── panel_builder.py # Schema-1 ReferencePanel builder from AnnData or count tables
│   ├── paralogs.py      # Tandem-paralog expression collapsing & high-identity paralog SNP masking
│   ├── ploidy.py        # 100 Mb window HF soft-voting ploidy diagnostic
│   └── sex_chromosomes.py # Donor sex inference, chrX PAR/XCI, and per-arm chrY karyotyping
├── calling/             # CN/phase HMM models, PLN quadrature, depth calibration, shared-boundary search
│   ├── model.py         # HaplotypeCNModel1 / HaplotypeCNModelLarge + beta-binomial allele likelihoods
│   ├── total_cn.py      # TotalCNModel3States / TotalCNModel6States
│   ├── depth.py / depth_controls.py / depth_quadrature.py  # Cached PLN cubic table, nested trapezoidal fast path, & Gauss–Kronrod fallback + NB emissions
│   ├── hmm.py / joint.py / joint_forward.py / phase_paths.py / posterior.py / workspaces.py  # HMM sweeps + Spike-CV shared phase
│   ├── calibration.py / calibration_checkpoint.py / fitting.py
│   ├── shared_boundaries.py / shared_boundary_result.py / boundary_evidence.py / boundary_phase.py / breakpoint_merge.py
│   ├── clonal_hmm.py / clonal_hmm_math.py / clonal_corroboration.py  # Exploratory clonal HMM (NB-inverted detection, callable LOH, shrunk reference)
│   ├── count_boundary_transitions.py / focal_proposals.py
│   └── region_states.py / results.py / signal.py
├── grouping/            # Two-layer clone grouping, F81 clone tree, clone-state calling
│   ├── grouping_result.py   # CloneGroupingResult (Counts / Dual) containers, tables, non-mutating save()
│   ├── segment_evidence.py  # Layer 1: gene-island ASE transfer matrices, Student-t RNA drift, ref offset
│   ├── subclonal_mixture.py # Layer 2 orchestration: auto self-ref fallback, Stage-2 segment likelihoods, placement
│   ├── flat_mixture.py / flat_mixture_kernels.py / flat_mixture_polish.py / tree_contraction.py  # Flat VB mixture & opt-in allele-corroborated edge collapse
│   ├── clone_tree.py / clone_tree_kernels.py / clone_tree_placement.py  # Unrooted F81 VB clone tree, Numba BP, topology moves, clade placement
│   ├── cohort_root.py       # Cohort baseline / root helpers
│   ├── clone_states.py      # CloneStateCallResult, conflict tests, gene_table(), annotated_table()
│   └── compose.py / clonal_anchors.py  # ComposedCloneStatesResult, clonal + subclonal composition & self-ref anchoring
├── cells/               # Unbarcoded single-cell evidence collection & clone assignment
│   ├── cell_evidence.py     # collect_cell_evidence() + PreparedCellEvidence
│   ├── cell_assignment.py   # fit_cell_assigner(), calibrate_cell_assignment(), assign_cells()
│   ├── cell_discriminant.py # Ridge multinomial logistic & centroid classifiers
│   └── cell_assignment_anndata.py
└── plotting/            # Matplotlib figures (non-interactive Agg safe, Editorial Lato theme)
    ├── style.py / genomic_plot.py / cn_plotting.py / plotting.py / smoothing.py
    ├── stage_plotting.py / clone_state_plotting.py / clonal_plotting.py / region_detail_plotting.py
    └── informativeness_plotting.py / tree_plotting.py
```

### Public API surface

`import barcodecnv` (and `from barcodecnv import api`) exposes the curated public workflow API defined in `api.__all__`. All internal modules communicate across subpackages via explicit relative imports; `cli.py` is a thin argument parser delegating directly to `api.py`.

---

## 2. Numba Compilation and Threading

Performance-critical numerical loops are compiled with Numba (`@njit(cache=True)`), caching bytecode in `__pycache__` across runs:

| Kernel                                    | Module                                                                                     | Role & Parallelism                                                                                                                                           |
|-------------------------------------------|--------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `integrate_serial` / `integrate_parallel` | `calling/depth_quadrature.py`                                                              | Cached PLN cubic spline table (bounds), nested trapezoidal fast path, and adaptive 7/15-point Gauss–Kronrod PLN fallback (`nogil=True`, `prange`, controlled by `--likelihood-threads`, capped by `NUMBA_NUM_THREADS`). |
| Forward/backward & boundary scoring       | `calling/joint_forward.py`, `calling/boundary_evidence.py`, `calling/shared_boundaries.py` | Exact CN $\times$ phase HMM sweeps; candidate boundary moves run across `ThreadPoolExecutor(max_workers=search_threads)` releasing the GIL inside Numba.     |
| `_unit_transfer` & segment accumulation   | `grouping/segment_evidence.py`                                                             | Exact $2 \times 2$ log-semiring transfer matrices over gene islands for ASE marginalization.                                                                 |
| `_f81_bp_step`                            | `grouping/clone_tree_kernels.py`                                                           | Exact $O(Q R E S)$ upward–downward F81 belief propagation and edge transition expectations.                                                                  |

> **Contributor note on Ruff `B905`:** Numba's compiled `zip()` does not accept `strict=True`, so `B905` is intentionally disabled in `pyproject.toml`.

---

## 3. Persistent File Formats

### 3.1 `prepared.h5` (`barcodecnv-bundle-v1` + `barcodecnv-prepared` v1)

Written by `io/bundle.py` and `io/prepared_io.py`; loaded via `barcodecnv.load_prepared(path, require_versioned=True)`.

Root HDF5 attributes:
- `bundle_schema = "barcodecnv-bundle-v1"`
- `prepared_schema = "barcodecnv-prepared"`, `prepared_schema_version = 1`
- `evidence_kind = "counts" | "dual"`, `genome = "hg38"`, `prepared_status = "complete"`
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
├── allele_evidence/                       # Raw cellSNP counts, derivation, & compressed read_patterns sidecar
├── fitted_reference/                      # Compact PanelSummary (metadata, weights, audit — never raw panel matrix)
├── ploidy/                                # Automatic HF ploidy votes & diagnostics (dual bundles)
└── preparation_provenance                 # Full JSON provenance record (including provenance["paralogs"] cluster & SNP-mask audit)
```

### 3.2 `snapshot/` (`stage.json` + `stage_arrays.npz`, schema v2)

Saved analysis stages (`snapshot/` inside inference output directories, plus `clone_states/` and `composed_clone_states/` directories) write a versioned JSON metadata envelope (`stage.json`) alongside a compressed NumPy archive (`stage_arrays.npz`) with SHA-256 integrity checks.

In schema v2, snapshots are **detached**—they never duplicate `prepared.h5`. Instead, they persist lightweight `grid`, `gene_markers`, `barcodes`, `barcode_cell_counts`, a full immutable-evidence `prepared_fingerprint`, `effective_reference_fractions`, Stage-2 `segment_log_likelihoods` and joint-offset grids (`segment_offset_log_likelihoods`, `segment_offset_log_weights`), and cached `clonal_profile` / `subclonal_states` / `composed_clone_states`. `barcodecnv.load_result(path)` validates every member before reconstructing the typed Python result object (`SharedBoundaryResult`, `CloneGroupingResult`, `CloneStateCallResult`, or `ComposedCloneStatesResult`) ready for tables and summary/clone/tree plots. Passing `prepared=...` to `load_result(path, prepared=prepared)` (or calling `result.with_prepared(prepared)`) verifies the bundle fingerprint, restores the effective `reference_fractions`, and unlocks raw-evidence methods such as `plot_signals()` and `plot_subclonal_region()`. Pre-`v0.7.0` schema v1 snapshots are not supported; re-run inference to generate a v2 snapshot.

### 3.3 Resource cache `config.json` (`barcodecnv-resources` v1)

Written by `barcodecnv setup` under `<cache_root>/hg38/config.json`:
- `"schema": "barcodecnv-resources"`, `"schema_version": 1`
- All cache-internal paths (`resources`, managed `tools`, `expression_panels`) are stored **relative to `config.json`'s parent directory**, making the entire cache directory freely relocatable across filesystems or container mounts.
- Expression panels are registered under `expression_panels` by name (e.g. `"b-cells-v2"`, `"lung-epithelium-v1"`, `"immune-v1"`) and never applied implicitly unless requested via `--reference-panel`.

---

## 4. Development and Testing

```sh
uv sync --locked
uv run pre-commit install
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

- Python 3.13 is pinned via `.python-version` and `uv.lock`.
- `.github/workflows/ci.yml` runs Ruff lint/format checks and the full pytest suite (~726 tests) without external downloads.
- Conda packaging lives under `packaging/conda/` and is built/published by `.github/workflows/conda-release.yml` on `v*` release tags.
