<img src="docs/assets/logo.png" alt="BarcodeCNV logo: two lineage barcodes beside copy-number heatmap blocks" width="420">

# BarcodeCNV

Copy-number and clone-tree inference for **human and mouse static-barcode lineage-tracing scRNA-seq** (LARRY, CellTag, WILD-seq, SPLINTR, Watermelon, and related systems).

BarcodeCNV pools sparse single-cell UMI counts within inherited lineage barcodes, discovers shared copy-number breakpoints across the cohort, infers an evolutionary clone tree, and reports both barcode-level and clone-level copy-number alterations—leaving weakly supported barcodes on their tightest supported clade, or abstained.

- **Two evidence modes:**
  - **Counts (`--evidence counts`)** — expression counts only (10x matrix or Scanpy `.h5ad`); no BAM or native bioinformatics tools needed.
  - **Dual (`--evidence dual`, human `hg38` only)** — adds molecule-collapsed, physically phased haplotype frequencies from an indexed BAM to call allele-specific states including copy-neutral LOH.
- **Works with or without a normal reference:** defaults to a barcode-balanced **cohort self-reference** for subclonal CNAs while automatically inferring a **clonal HMM profile** and writing the full clonal + subclonal triad (`clone_states.tsv`, `clonal_segments.tsv`, `subclonal_states.tsv`); also accepts a matched normal profile or curated human panel (`--reference` / `--reference-panel b-cells-v2`, `lung-epithelium-v1`, `immune-v1`).
- **Paralog-aware preprocessing** pools expression across related genes in clusters such as human HLA-II and mouse H2. Human dual runs also mask heterozygous SNPs in high-identity (≥ 90%) paralogs to reduce false signals from mismapped reads.

---

## Inputs and Outputs at a Glance

### What you provide (Inputs)

Each run operates on **one donor / genetic background** and one genome assembly.

| Input | Counts mode (`--evidence counts`) | Dual mode (`--evidence dual`) | Format / notes |
| --- | :---: | :---: | --- |
| **Cell-to-lineage map** (`--lineage-barcodes`) | Required | Required | TSV/CSV (`.gz` ok) with `cell` and `barcode` columns, or an AnnData `.obs` column name. Cell IDs must match the matrix (and BAM `CB` tags in dual mode). |
| **Raw UMI counts** (`--matrix`, `--anndata`, or `--outs`) | Required | Required | Cell Ranger `outs/`, 10x `.h5`/MTX directory, or Scanpy `.h5ad` with unnormalised integer UMI counts. |
| **Aligned BAM** (`--outs` or `--bam`) *or* **phased alleles** (`--alleles`) | — | Required | Indexed BAM (`.bai`/`.csi`) with `CB`/`UB` tags, or a pre-counted phased `h1`/`h2` allele table. |
| **Normal reference** (`--reference` or `--reference-panel`) | Optional | Optional | Omit to use cohort self-reference + clonal HMM; pass a two-column Ensembl `gene`/`expression` TSV or a built-in human panel (`b-cells-v2`, `lung-epithelium-v1`, `immune-v1`) if you have matched normals. |

Example `cells.tsv`:

```tsv
cell	barcode
AAACGACAGCAAGTGG-1	TTTCATCAATTGTAATTT
AAACGCCTCACTGGTA-1	TAGTGTTGCTTTGGGGTA
```

See **[Inputs and Preprocessing](docs/guide/inputs-and-preprocessing.md)** for full input specifications, AnnData flags, and reference preparation.

### What you get out (Outputs)

Open **`results/index.html`** after `infer` or **`run_results/inference/index.html`** after `run`. The overview works offline. Keep the inference directory together when copying it so the relative links and images work. With `--no-plots`, the page still shows clone membership and links to the tables.

Running `barcodecnv infer prepared.h5 --out results` (or `barcodecnv run`, which writes `preprocessing/` and `inference/`) produces:

```text
results/
├── index.html                     # Offline clone overview, figures and links to all files
├── groups.tsv                     # Barcode IDs (B1..BN), sequences, clone assignments, clade & confidence margins
├── clone_states.tsv               # Primary output: composed clonal + subclonal CN state per clone and segment
├── clonal_segments.tsv            # Cohort-shared clonal HMM segments with dosage & LOH corroboration
├── subclonal_states.tsv           # Subclonal (clone-varying) segments only, with allele support & conflict checks
├── clone_gene_states.tsv          # Final clone calls per gene overlap (--gene-states)
├── region_genes.tsv               # Region -> overlapping genes lookup (joinable on region_id / segment_region_id)
├── tree_edges.tsv                 # Inferred unrooted clone-tree edges and allele concordance (when >= 2 clones)
├── phase_edges.tsv                # Per-region branch evidence in shared-phase dual trees
├── informativeness.tsv            # Per-barcode, per-segment power & independent Stage-2 posteriors
├── summary.json                   # Resolved settings, reference audit, diagnostics, and output manifest
├── plots/
│   ├── calls_genome_pooled.png    # Whole-genome CN per barcode using pooled clone calls (+ .pdf)
│   ├── calls_genome_unpooled.png  # Independent per-barcode CN posteriors, faded by support (+ .pdf)
│   ├── signals.png                # RNA before and after adjustment, plus paired HF panels in dual mode (+ .pdf)
│   ├── clone_states.png           # Composed clone consensus CN across the genome (+ .pdf)
│   ├── clonal_segments.png        # Cohort clonal dosage & callable-site heterozygosity (+ .pdf)
│   ├── subclonal_states.png       # Whole-genome subclonal clone calls (+ .pdf)
│   ├── subclonal_states_regions.png # Equal-width tiles for subclonal intervals (+ .pdf)
│   └── tree.png                   # Unrooted clone tree with separating CN events (+ .pdf)
└── snapshot/                      # Lightweight reloadable Python snapshot for `bc.load_result("results")`
```

*(Use `--region-plots` for zoomed per-region plots, or generate them on demand via `result.plot_subclonal_region(...)` or `result.save(..., region_plots=True)`. Pass `--save-segmentation` to also export raw Stage-1 breakpoint, segment, event, and posterior tables under `segmentation/`.)*

See **[Running Inference and Reading Outputs](docs/guide/running-and-outputs.md)** for how to read each table and figure.

---

## Documentation

For a statistical introduction, follow a chromosome-arm gain and a copy-neutral loss of heterozygosity from molecule counts through clone placement and consensus calling. [How BarcodeCNV reads copy number from RNA](docs/methods/model-walkthrough.md)

Choose the track that fits what you're doing:

| Track                                              | Start here                                                                                                                                                                                                                                                                 |
|----------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **User Guide** *(how to run it on data)*           | **[docs/guide/installation.md](docs/guide/installation.md)** → **[inputs & preprocessing](docs/guide/inputs-and-preprocessing.md)** → **[running & reading outputs](docs/guide/running-and-outputs.md)** → **[unbarcoded cell assignment](docs/guide/cell-assignment.md)** |
| **Methods & Technical Reference** *(how it works)* | **[docs/methods/statistical-model.md](docs/methods/statistical-model.md)** · **[calibration & reference fitting](docs/methods/calibration-and-reference.md)** · **[architecture & file formats](docs/methods/architecture-and-formats.md)**                                |

Or browse the hosted site at **https://jdm204.github.io/BarcodeCNV/**.

---

## Quick Start

Linux x86_64, Python 3.13. Human datasets support counts and dual evidence. Mouse datasets support counts only.

### Install (Conda / Mamba)

```sh
conda create -n barcodecnv --override-channels --strict-channel-priority \
  -c https://jdm204.github.io/BarcodeCNV/channel \
  -c conda-forge -c bioconda barcodecnv
conda activate barcodecnv
```

*(Also installable via **Pixi** or **uv** — see [Installation and Setup](docs/guide/installation.md).)*

### One-time resource setup

Choose the assembly used to quantify your reads. Pass the same `--genome` to `setup` and `run` or `preprocess`.

| Assembly | `--genome` | Evidence |
| --- | --- | --- |
| Human GRCh38 | `hg38` (default) | Counts or dual |
| Mouse GRCm38 | `mm10` | Counts only |
| Mouse GRCm39 | `mm39` | Counts only |

For human data, run the setup command for your evidence mode.

```sh
# Expression-only (~50 MB download):
barcodecnv setup --evidence counts --genome hg38

# Dual mode (expression + BAM alleles; ~10 GB disk space):
barcodecnv setup --evidence dual --genome hg38
```

### Human example (CLI)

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

### Mouse example (CLI)

For GRCm39, use the raw count matrix and the same [cell-to-lineage map](docs/guide/inputs-and-preprocessing.md#cell-to-lineage-barcode-map-cellstsv) as for human data. For GRCm38, replace `mm39` with `mm10` in both commands.

```sh
barcodecnv setup --evidence counts --genome mm39
barcodecnv run --evidence counts --genome mm39 \
  --matrix filtered_feature_bc_matrix.h5 \
  --lineage-barcodes cells.tsv \
  --out mouse_results
```

This uses the cohort as the expression reference. Find the clone assignments in `mouse_results/inference/groups.tsv`. Mouse calls describe total copy number. Counts alone cannot distinguish copy-neutral LOH from a balanced state with the same dosage. See [Mouse counts](docs/guide/inputs-and-preprocessing.md#mouse-counts) for a reusable preprocessing workflow.

### Run in Python

```python
import barcodecnv as bc

expression = bc.from_anndata(
    adata,
    lineage_barcodes="lineage_barcode",
    layer="counts",
    library_size_key="total_counts",
)
# For mouse, use bc.CountsEvidence(expression, genome="mm39") or genome="mm10".
prepared = bc.preprocess(bc.CountsEvidence(expression), out="prepared")
result = bc.infer(prepared, out="results")

result.groups_table()  # B1..BN barcode IDs, clones, clades & margins
result.composed_clone_states.table()  # Composed clonal + subclonal clone CN states
result.clonal_profile.events()  # Cohort-shared clonal CN segments
result.tree_edges_table()  # Clone tree branches & allele concordance
result.plot_summary(pooled=True)  # Whole-genome pooled clone calls per barcode
result.plot_signals()  # Observed and adjusted expression, plus both HF views in dual mode

# Reload saved results later without copying prepared.h5:
reloaded = bc.load_result("results")
```

See [Running Inference and Reading Outputs](docs/guide/running-and-outputs.md) for full output directory listings, example plots, table descriptions, and tuning options.

---

## Development

See the [native build requirements](docs/guide/installation.md#rust-counter-for-source-installs). The BAM integration tests also use samtools to generate indexed fixtures.

```sh
uv sync --locked
uv run pre-commit install
cargo build --manifest-path native/Cargo.toml --release --locked
cargo test --manifest-path native/Cargo.toml --release --locked
uv run ruff check . && uv run ruff format --check .
uv run pytest
```

See [Architecture, Performance, and File Formats](docs/methods/architecture-and-formats.md) for the six-subpackage layout, Numba kernels, and file schemas, and [packaging/conda/README.md](packaging/conda/README.md) for Conda channel releases.

### Authorship & LLM Use

The design of the tool is by Jamie D Matthews with input from Chris Steel, and directly inspired by [InferCNV](https://github.com/broadinstitute/infercnv) and [Numbat](https://github.com/kharchenkolab/numbat).
The initial Python implementation was ported by `codex:gpt6-astra` and `antigravity:gemini-4-neon` from earlier prototype Julia code written by Jamie D Matthews and `codex:gpt6-astra`.
