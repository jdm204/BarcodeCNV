<img src="docs/assets/logo.png" alt="BarcodeCNV logo: two lineage barcodes beside copy-number heatmap blocks" width="420">

# BarcodeCNV

Copy-number and clone-tree inference for **human static-barcode lineage-tracing scRNA-seq** (LARRY, CellTag, WILD-seq, SPLINTR, Watermelon, and related systems).

BarcodeCNV pools sparse single-cell UMI counts within inherited lineage barcodes, discovers shared copy-number breakpoints across the cohort, infers an evolutionary clone tree, and reports both barcode-level and clone-level copy-number alterations—leaving weakly supported barcodes on their tightest supported clade, or abstained.

- **Two evidence modes:**
  - **Counts (`--evidence counts`)** — expression counts only (10x matrix or Scanpy `.h5ad`); no BAM or native bioinformatics tools needed.
  - **Dual (`--evidence dual`)** — adds molecule-collapsed, physically phased haplotype frequencies from an indexed BAM to call allele-specific states including copy-neutral LOH.
- **Works with or without a normal reference:** defaults to a barcode-balanced **cohort self-reference** for subclonal CNAs while automatically inferring a **clonal HMM profile** and writing the full clonal + subclonal triad (`clone_states.tsv`, `clonal_segments.tsv`, `subclonal_states.tsv`); also accepts a matched normal profile or curated panel (`--reference` / `--reference-panel b-cells-v2`, `lung-epithelium-v1`, `immune-v1`).
- **Paralog-aware preprocessing:** automatically collapses cis tandem-paralog clusters (e.g. `HIST1`, `HLA-II`, `MT1/2A`, `KRT`) in expression counts and masks heterozygous SNPs in high-identity (≥ 90%) paralogs on GRCh38 so co-regulated gene families and mismapped paralog reads do not mimic CNAs.

---

## Inputs and Outputs at a Glance

### What you provide (Inputs)

Each run operates on **one donor / genetic background** (human GRCh38 / hg38).

| Input | Counts mode (`--evidence counts`) | Dual mode (`--evidence dual`) | Format / notes |
| --- | :---: | :---: | --- |
| **Cell-to-lineage map** (`--lineage-barcodes`) | Required | Required | TSV/CSV (`.gz` ok) with `cell` and `barcode` columns, or an AnnData `.obs` column name. Cell IDs must match the matrix (and BAM `CB` tags in dual mode). |
| **Raw UMI counts** (`--matrix`, `--anndata`, or `--outs`) | Required | Required | Cell Ranger `outs/`, 10x `.h5`/MTX directory, or Scanpy `.h5ad` with unnormalised integer UMI counts. |
| **Aligned BAM** (`--outs` or `--bam`) *or* **phased alleles** (`--alleles`) | — | Required | Indexed BAM (`.bai`/`.csi`) with `CB`/`UB` tags, or a pre-counted phased `h1`/`h2` allele table. |
| **Normal reference** (`--reference` or `--reference-panel`) | Optional | Optional | Omit to use cohort self-reference + clonal HMM; pass a two-column Ensembl `gene`/`expression` TSV or a built-in panel (`b-cells-v2`, `lung-epithelium-v1`, `immune-v1`) if you have matched normals. |

Example `cells.tsv`:

```tsv
cell	barcode
AAACGACAGCAAGTGG-1	TTTCATCAATTGTAATTT
AAACGCCTCACTGGTA-1	TAGTGTTGCTTTGGGGTA
```

See **[Inputs and Preprocessing](docs/guide/inputs-and-preprocessing.md)** for full input specifications, AnnData flags, and reference preparation.

### What you get out (Outputs)

Running `barcodecnv infer prepared.h5 --out results` (or `barcodecnv run`, which writes `preprocessing/` and `inference/`) produces:

```text
results/
├── groups.tsv                     # Barcode IDs (B1..BN), sequences, clone assignments, clade & confidence margins
├── clone_states.tsv               # Primary output: composed clonal + subclonal CN state per clone and segment
├── clonal_segments.tsv            # Cohort-shared clonal HMM segments with dosage & LOH corroboration
├── subclonal_states.tsv           # Subclonal (clone-varying) segments only, with allele support & conflict checks
├── region_genes.tsv               # Region -> overlapping genes lookup (joinable on region_id / segment_region_id)
├── tree_edges.tsv                 # Inferred unrooted clone-tree edges and allele concordance (when >= 2 clones)
├── informativeness.tsv            # Per-barcode, per-segment power & independent Stage-2 posteriors
├── summary.json                   # Resolved settings, reference audit, diagnostics, and output manifest
├── plots/
│   ├── calls_genome_pooled.png    # Whole-genome CN per barcode using pooled clone calls (+ .pdf)
│   ├── calls_genome_unpooled.png  # Independent per-barcode CN posteriors, faded by support (+ .pdf)
│   ├── signals.png                # Observed expression, phased HF (dual), and clonal gene dosage (+ .pdf)
│   ├── clone_states.png           # Composed clone consensus CN across the genome (+ .pdf)
│   ├── clonal_segments.png        # Cohort clonal dosage & callable-site heterozygosity (+ .pdf)
│   ├── subclonal_states.png       # Whole-genome subclonal clone calls (+ .pdf)
│   ├── subclonal_states_regions.png # Equal-width tiles for subclonal intervals (+ .pdf)
│   ├── tree.png                   # Unrooted clone tree with separating CN events (+ .pdf)
│   └── regions/<id>_<chr>.png     # Zoomed per-region unpooled calls + pooled consensus + raw evidence (+ .pdf)
└── snapshot/                      # Lightweight reloadable Python snapshot for `bc.load_result("results")`
```

*(Pass `--save-segmentation` to also export raw Stage-1 breakpoint, segment, event, and posterior tables under `segmentation/`.)*

See **[Running Inference and Reading Outputs](docs/guide/running-and-outputs.md)** for how to read each table and figure.

---

## Documentation

Choose the track that fits what you're doing:

| Track                                              | Start here                                                                                                                                                                                                                                                                 |
|----------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **User Guide** *(how to run it on data)*           | **[docs/guide/installation.md](docs/guide/installation.md)** → **[inputs & preprocessing](docs/guide/inputs-and-preprocessing.md)** → **[running & reading outputs](docs/guide/running-and-outputs.md)** → **[unbarcoded cell assignment](docs/guide/cell-assignment.md)** |
| **Methods & Technical Reference** *(how it works)* | **[docs/methods/statistical-model.md](docs/methods/statistical-model.md)** · **[calibration & reference fitting](docs/methods/calibration-and-reference.md)** · **[architecture & file formats](docs/methods/architecture-and-formats.md)**                                |

Or browse the hosted site at **https://jdm204.github.io/BarcodeCNV/**.

---

## Quick Start

Linux x86_64, Python 3.13, human hg38.

### Install (Conda / Mamba)

```sh
conda create -n barcodecnv --override-channels --strict-channel-priority \
  -c https://jdm204.github.io/BarcodeCNV/channel \
  -c conda-forge -c bioconda barcodecnv
conda activate barcodecnv
```

*(Also installable via **Pixi** or **uv** — see [Installation and Setup](docs/guide/installation.md).)*

### One-time resource setup

Only human data (currently) is supported in dual mode due to the need for germline resources for haplotype-frequency (HF) calling.
Counts-only can in principle be run on mouse and other organisms, but this is currently untested.

```sh
# Expression-only (~50 MB download):
barcodecnv setup --evidence counts --genome hg38

# Dual mode (expression + BAM alleles; ~10 GB disk space):
barcodecnv setup --evidence dual --genome hg38
```

### Run on data (CLI)

```sh
# Expression-only from a 10x matrix (or --anndata sample.h5ad --layer counts)
barcodecnv run --evidence counts \
  --matrix filtered_feature_bc_matrix.h5 \
  --lineage-barcodes cells.tsv \
  --out counts_results

# Dual evidence from Cell Ranger outs/
barcodecnv run --evidence dual \
  --outs /path/to/cellranger/outs \
  --lineage-barcodes cells.tsv \
  --out dual_results
```

### Run in Python

```python
import barcodecnv as bc

expression = bc.from_anndata(
    adata,
    lineage_barcodes="lineage_barcode",
    layer="counts",
    library_size_key="total_counts",
)
prepared = bc.preprocess(bc.CountsEvidence(expression), out="prepared")
result = bc.infer(prepared, out="results")

result.groups_table()  # B1..BN barcode IDs, clones, clades & margins
result.composed_clone_states.table()  # Composed clonal + subclonal clone CN states
result.clonal_profile.events()  # Cohort-shared clonal CN segments
result.tree_edges_table()  # Clone tree branches & allele concordance
result.plot_summary(pooled=True)  # Whole-genome pooled clone calls per barcode
result.plot_signals()  # Observed expression + phased HF + clonal dosage

# Reload saved results later without copying prepared.h5:
reloaded = bc.load_result("results")
```

See [Running Inference and Reading Outputs](docs/guide/running-and-outputs.md) for full output directory listings, example plots, table descriptions, and tuning options.

---

## Development

```sh
uv sync --locked
uv run pre-commit install
uv run ruff check . && uv run ruff format --check .
uv run pytest
```

See [Architecture, Performance, and File Formats](docs/methods/architecture-and-formats.md) for the six-subpackage layout, Numba kernels, and file schemas, and [packaging/conda/README.md](packaging/conda/README.md) for Conda channel releases.

### Authorship & LLM Use

The design of the tool is by Jamie D Matthews with input from Chris Steel.
The initial Python implementation was ported by `codex:gpt6-astra` and `antigravity:gemini-4-neon` from earlier prototype Julia code written by Jamie D Matthews and `codex:gpt6-astra`.
