# BarcodeCNV Documentation

Copy-number and clone-tree inference for **human and mouse static-barcode lineage-tracing scRNA-seq** (LARRY, CellTag, WILD-seq, SPLINTR, Watermelon, and related systems).

BarcodeCNV pools sparse single-cell UMI counts within inherited lineage barcodes, discovers shared copy-number breakpoints across the cohort, infers an evolutionary clone tree, and reports both barcode-level and clone-level copy-number alterations—leaving weakly supported barcodes on their tightest supported clade, or abstained.

---

## Inputs and Outputs at a Glance

Use counts for human GRCh38 (`hg38`, the default) or [mouse GRCm38 (`mm10`) and GRCm39 (`mm39`)](guide/inputs-and-preprocessing.md#mouse-counts). Dual evidence and the built-in normal panels require `hg38`.

- **What you provide:**
  - **Always required:** unnormalised single-cell UMI counts (Cell Ranger `outs/`, 10x matrix, or Scanpy `.h5ad`) and a **cell-to-lineage-barcode table** (`cell`, `barcode`, or an AnnData `.obs` column).
  - **Dual mode (`--evidence dual`) additionally requires:** an indexed BAM (`--outs` or `--bam`) or pre-counted phased alleles (`--alleles`).
  - **Optional:** a matched normal expression profile (`--reference`) or panel (`--reference-panel`); omit to run with the default cohort self-reference and automatic clonal HMM.
- **What you get out:**
  - **Tables:** `groups.tsv` (with deterministic `B1..BN` barcode IDs and clone/clade placements), `clone_states.tsv` (composed clonal + subclonal CN per clone), `clonal_segments.tsv`, `subclonal_states.tsv`, `region_genes.tsv` (region-to-gene lookup for joining), `tree_edges.tsv`, `informativeness.tsv`, and `summary.json`.
  - **Plots (`plots/`):** pooled and unpooled whole-genome barcode calls (`calls_genome_pooled.png`, `calls_genome_unpooled.png`), observed and model-adjusted signals (`signals.png`), clone/clonal/subclonal summaries, and the unrooted clone tree (`tree.png`). Zoomed per-region plots can be generated on demand via `result.plot_subclonal_region(...)` or `result.save(..., region_plots=True)`.
  - **Snapshot (`snapshot/`):** a lightweight reloadable Python snapshot (`bc.load_result("results")`). Pass `--save-segmentation` if you also want raw Stage-1 breakpoint and posterior tables under `segmentation/`.

---

The documentation is organised into two tracks depending on what you need:

## Using BarcodeCNV on Your Data

Practical, step-by-step guides focused on inputs, commands, outputs, figures, and choosing the right options.

1. **[Installation and Setup](guide/installation.md)** — Install via Conda/Mamba, Pixi, or `uv`, and run `barcodecnv setup` to provision resources for your assembly.
2. **[Inputs and Preprocessing](guide/inputs-and-preprocessing.md)** — What files you need to provide (Cell Ranger, 10x, or Scanpy/AnnData inputs, `cells.tsv`, BAM/alleles), choosing cohort self-reference vs a normal panel, running `barcodecnv preprocess`, and reading the automatic HF ploidy hint.
3. **[Running Inference and Reading Outputs](guide/running-and-outputs.md)** — Run `barcodecnv infer` / `run` (CLI and Python), inspect the full output directory tree, read all plots (`calls_genome_pooled.png`, `calls_genome_unpooled.png`, `signals.png`, `tree.png`, and on-demand per-region plots) and tables (`groups.tsv`, `clone_states.tsv`, `clonal_segments.tsv`, `subclonal_states.tsv`, `tree_edges.tsv`), and see which flags matter in practice.
4. **[Assigning Unbarcoded Cells](guide/cell-assignment.md)** — Use regional expression to transfer established clone labels to unbarcoded cells from the same sample.

---

## How BarcodeCNV Works (Methods & Technical Reference)

Mathematical formulation, algorithmic details, performance architecture, and on-disk formats.

For a first reading, follow a chromosome-arm gain and a copy-neutral loss of heterozygosity from the captured RNA molecules through the final clone calls. The walkthrough introduces the notation as each biological question arises. [How BarcodeCNV reads copy number from RNA](methods/model-walkthrough.md)

1. **[Statistical Model and Inference](methods/statistical-model.md)** — PLN/NB expression emissions with outlier mixture, molecule-aware allele collapse and physical phase conditioning, cohort-shared boundary HMM search, Layer-1 nuisance marginalization (gene-island ASE outliers, Student-$t$ RNA drift, bounded reference offset), and Layer-2 unrooted Felsenstein-1981 variational-Bayes clone tree with leave-one-out clade placement.
2. **[Depth Calibration and Reference Fitting](methods/calibration-and-reference.md)** — Joint $(\mu, \alpha)$ multi-start depth calibration, normal expression panel fitting (`global` Adam vs `regional_consensus` BFGS), mismatch diagnostics, and `reference_mode="auto"` self-reference fallback.
3. **[Architecture, Performance, and File Formats](methods/architecture-and-formats.md)** — Six-subpackage contributor map, Numba JIT/threading model, `barcodecnv-bundle-v1` HDF5 schema, detached checksum-verified `snapshot/` archives, relocatable resource configs, and CI/development setup.
