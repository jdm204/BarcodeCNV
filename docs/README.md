# BarcodeCNV Documentation

Copy-number and clone-tree inference for **human static-barcode lineage-tracing scRNA-seq** (LARRY, CellTag, WILD-seq, SPLINTR, Watermelon, and related systems).

BarcodeCNV pools sparse single-cell UMI counts within inherited lineage barcodes, discovers shared copy-number breakpoints across the cohort, infers an evolutionary clone tree, and reports both barcode-level and clone-level copy-number alterations—leaving weakly supported barcodes on their tightest supported clade, or abstained.

The documentation is organised into two separate tracks depending on what you need:

---

## Using BarcodeCNV on Your Data

Practical, step-by-step guides focused on inputs, commands, outputs, figures, and choosing the right options.

1. **[Installation and Setup](guide/installation.md)** — Install via Conda/Mamba, Pixi, or `uv`, and run `barcodecnv setup` to provision hg38 resources.
2. **[Inputs and Preprocessing](guide/inputs-and-preprocessing.md)** — Format Cell Ranger, 10x, or Scanpy/AnnData inputs and `cells.tsv`; choose cohort self-reference vs a normal panel; run `barcodecnv preprocess`; read the automatic HF ploidy hint.
3. **[Running Inference and Reading Outputs](guide/running-and-outputs.md)** — Run `barcodecnv infer` / `run` (CLI and Python), inspect the output directory tree, read `calls.png`, `signals.png`, `groups.tsv`, `events.tsv`, and `clone_states.tsv`, and see which few flags matter in practice.
4. **[Assigning Unbarcoded Cells](guide/cell-assignment.md)** — Collect per-cell evidence and transfer established clones to unbarcoded cells from the same sample.

---

## How BarcodeCNV Works (Methods & Technical Reference)

Mathematical formulation, algorithmic details, performance architecture, and on-disk formats.

1. **[Statistical Model and Inference](methods/statistical-model.md)** — PLN/NB expression emissions with outlier mixture, molecule-aware allele collapse and physical phase conditioning, cohort-shared boundary HMM search, Layer-1 nuisance marginalization (gene-island ASE outliers, Student-$t$ RNA drift, bounded reference offset), and Layer-2 unrooted Felsenstein-1981 variational-Bayes clone tree with leave-one-out clade placement.
2. **[Depth Calibration and Reference Fitting](methods/calibration-and-reference.md)** — Joint $(\mu, \alpha)$ multi-start depth calibration, normal expression panel fitting (`global` Adam vs `regional_consensus` BFGS), mismatch diagnostics, and `reference_mode="auto"` self-reference fallback.
3. **[Architecture, Performance, and File Formats](methods/architecture-and-formats.md)** — Six-subpackage contributor map, Numba JIT/threading model, `barcodecnv-bundle-v1` HDF5 schema, checksum-verified `stage.json` snapshots, relocatable resource configs, and CI/development setup.
