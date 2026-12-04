<img src="docs/assets/logo.png" alt="BarcodeCNV logo: two lineage barcodes beside copy-number heatmap blocks" width="420">

# BarcodeCNV

Copy-number and clone-tree inference for **human static-barcode lineage-tracing scRNA-seq** (LARRY, CellTag, WILD-seq, SPLINTR, Watermelon, and related systems).

BarcodeCNV pools sparse single-cell UMI counts within inherited lineage barcodes, discovers shared copy-number breakpoints across the cohort, infers an evolutionary clone tree, and reports both barcode-level and clone-level copy-number alterations—leaving weakly supported barcodes on their tightest supported clade, or abstained.

- **Two evidence modes:**
  - **Counts (`--evidence counts`)** — expression counts only (10x matrix or Scanpy `.h5ad`); no BAM or native bioinformatics tools needed.
  - **Dual (`--evidence dual`)** — adds molecule-collapsed, physically phased haplotype frequencies from an indexed BAM to call allele-specific states including copy-neutral LOH.
- **Works with or without a normal reference:** defaults to a barcode-balanced **cohort self-reference** for subclonal CNAs, supports an exploratory reference-free or shrunk-reference **clonal HMM** (`infer_clonal_profile` + explicit `compose_clone_states`), or accepts a matched normal panel (`--reference-panel b-cells-v1` or a custom panel/profile).
- **Paralog-aware preprocessing:** automatically collapses cis tandem-paralog clusters (e.g. `HIST1`, `HLA-II`, `MT1/2A`, `KRT`) in expression counts and masks heterozygous SNPs in high-identity (≥ 90%) paralogs on GRCh38 so co-regulated gene families and mismapped paralog reads do not mimic CNAs.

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

Other than expression counts (counts-only) or CellRanger output (dual), you need a cell to lineage table like the following:

```
cell    barcode
AAACGACAGCAAGTGG-1  TTTCATCAATTGTAATTT
AAACGCCTCACTGGTA-1  TAGTGTTGCTTTGGGGTA
```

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

# Dual mode (expression + BAM alleles; ~15–20 GB disk space):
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

result.groups_table()  # Barcode -> clone, clade, and placement margins
result.calls.events_table()  # Shared & clonal CN events
clone_states = result.call_clone_states()  # Clone-level consensus states & gene tables
clonal = bc.infer_clonal_profile(
    result
)  # Exploratory clonal HMM (ref-free or shrunk ref)
composed = bc.compose_clone_states(
    clone_states, clonal_profile=clonal
)  # Explicit clonal + subclonal composition
result.plot_signals()  # Pure observed expression + phased HF figure
clone_states.plot()  # Whole-genome clone consensus CN states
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
