# Cell Ranger to BarcodeCNV

## Optional evidence collection for cells without lineage labels

`collect-cells` gathers unpooled measurements for later cell-to-clone assignment.
Lineage labels are optional. It keeps every selected cell, including cells with
zero allele observations, and applies no additional QC filtering. By default it
uses all cells in the supplied filtered matrix; `--cells` selects an exact list
of cell IDs, one per line without a header. Missing or duplicate IDs are errors.

```bash
barcodecnv collect-cells --evidence dual --outs /path/to/cellranger/outs \
  --config /path/to/resources/config.json \
  --phased-vcf /path/to/existing-donor-phased.vcf.gz \
  --out cell-evidence
```

This optional step uses the full BAM when gathering cells omitted from an
earlier barcode-selected BAM. Counting uses the same cellSNP implementation and
explicit UMI/filter settings as ordinary preprocessing. Only an existing SNP
catalogue, cellSNP-lite and bcftools are required. Resources are not downloaded.
The optional `--phased-vcf` applies an existing phase from the same donor/build;
omit it to retain raw REF/ALT/other measurements only. No donor genotype/phase,
expression reference, copy number or clone membership is fitted. A phased VCF
defines the external haplotype orientation, not a newly fitted shared CN phase.

For BAM-backed collection or dual preprocessing, `--physical-phasing` adds a
samtools pass over the measured biallelic SNPs. In Python, set
`physical_phasing=True` on `CellEvidenceOptions` or `PreprocessingOptions`.
The prepared artifact retains physical allele patterns before donor phasing.
`measured_alleles.iter_read_patterns()` yields chromosome, cell ID, corrected
UMI, BAM gene tag (empty when absent), and the distinct patterns observed.
Each pattern lists the measured variant row and REF (0) or ALT (1) for the
bases on one alignment. Repeated copies of the same pattern collapse within
the key. Disjoint patterns, disagreements and separately sequenced mates
require interpretation before counting molecules across SNPs. The reader
uses primary alignments, the configured tags, mapping quality and flag masks,
and bases of quality at least 20. The cellSNP depth, length and pileup limits
apply to the original count matrices. Collection is opt-in. Exporting and
reimporting the cellSNP directory preserves the optional compressed sidecar. Dual
preprocessing can also backfill an older count directory from its indexed BAM
when physical phasing is requested.

For expression alone use `--evidence counts` (the default), without a BAM or
allele resources. `--matrix` and `--anndata` with the usual raw-count layer and
gene/library-size options are also supported. `--cellsnp-dir` imports existing
counts for **exactly** the selected cell set; a barcode-subset count directory
cannot supply omitted cells. When importing, the caller supplies the count
provenance; requested counting settings are not reported as applied filters.

The equivalent Python API is:

```python
expression = api.from_10x("/path/to/filtered_feature_bc_matrix.h5")
cells = api.collect_cell_evidence(
    expression,
    bam="/path/to/full.bam",
    resources=api.load_resources("/path/to/resources/config.json"),
    phased_vcf="/path/to/existing-donor-phased.vcf.gz",  # optional
    options=api.CellEvidenceOptions(threads=8),
    out="cell-evidence",  # omit for an in-memory result and temporary native files
)
qc = cells.cell_qc()
restored = api.PreparedCellEvidence.load("cell-evidence")
```

The result owns raw gene-by-cell counts, original whole-assay library totals,
exact cell/gene/variant IDs, optional lineage labels, measured alleles and any
supplied phase derivation. `cell_evidence.h5` is a distinct, versioned,
integrity-checked artifact; it is not an input to `infer` or a clone assignment.
`cell_qc.tsv` reports expression/allele coverage and `collection.json` records
inputs, settings, software and counting checkpoints. `save()`/`write()` support
explicit later export. Raw measurements remain available when phase is changed.

Persistent counting can be resumed with identical inputs and options using
`--resume` or `resume=True`. Completed stages are validated before reuse;
partial native-tool attempts remain for diagnosis and restart from their stage
boundary. Existing completed artifacts are not overwritten. The optional
`grouping.assign_cells()` / `grouping.fit_cell_assigner()` methods consume this
evidence to score cells against fixed clones. By default, without a held-out acceptance
policy they retain preferences and leave cells unassigned. Explicit
`decision="maximum_score"` returns full assignments;
`CellAssignmentOptions(prior="cell_frequency")` uses reference cell-size priors.
The selected RBL1 workflow instead uses `method="logistic"`,
`channel="expression"`, and `prior="uniform"` explicitly. Expression-only
assignment can use counts-only collection without additional BAM processing;
dual collection also supports HF diagnostics. See
[CELL_ASSIGNMENT.org](CELL_ASSIGNMENT.org) for the API, validation and RBL1 results.

## Barcode-labelled preprocessing

This page describes `--evidence dual` preprocessing. Counts-only preprocessing
uses `--evidence counts` and requires neither a BAM nor allele resources. The
Python evidence/model workflow is described in the [README](../README.md#python-workflows).

`barcodecnv preprocess` invokes the Python preprocessing module. It uses cellSNP-lite
for per-cell UMI allele counts and Beagle for population-reference phasing,
following `GermlineCalling` in the Julia BarcodeCNV implementation. Julia, R and
Eagle are not dependencies. Use `barcodecnv run` for preprocessing and inference together, or `preprocess`
followed by `infer` to reuse preprocessing when changing inference options.

```bash
uv run barcodecnv setup --evidence dual --genome hg38
uv run barcodecnv preprocess --evidence dual \
  --outs /path/to/cellranger/outs \
  --lineage-barcodes /path/to/cell_lineage_map.tsv \
  --out /path/to/prepared_sample
uv run barcodecnv infer /path/to/prepared_sample/prepared.h5 \
  --reference-panel b-cells-v1 --out results
```

For AnnData input, replace `--outs` with `--anndata sample.h5ad --bam sample.bam`.
Use `--lineage-barcodes LB` to select an `obs` column, or give an existing mapping
table path (an `obs` column takes precedence). `--layer counts` selects an
unnormalized count layer; `--use-raw` selects `raw.X` with `raw.var` instead.
Without either flag, counts come from `X`. `--gene-id-key gene_ids` selects gene
IDs from `var` rather than `var_names`. After filtering genes, supply
`--library-size-key total_counts` with original whole-assay UMI totals in `obs`.
The file is read into memory and remains unchanged. Its selected cell IDs must
match the BAM `CB` tags. For counts-only analysis, use `--evidence counts` and
omit `--bam`.

The map needs header columns `cell,barcode` (or
`cell_barcode,lineage_barcode`). CSV and TSV are accepted. All selected cells
form one cohort. The signal diagnostic shuffles lineage labels across this cohort,
preserving barcode cell counts. These are lineage labels, not inferred clones.
All selected cells must occur in the filtered 10x matrix. Empty labels and
repeated cell IDs are errors. Barcodes are kept as strings, including leading zeros.

The Cell Ranger `outs` directory must contain an indexed
`possorted_genome_bam.bam` and `filtered_feature_bc_matrix.h5` or the corresponding
MTX directory. Standard CB/UB tags are used. Each preprocessing invocation must
contain **one donor/genotype**; demultiplex multi-donor libraries first. This
initial provisioning targets human hg38; BAM, annotation, SNP catalogue, genetic
maps and phasing panel must use that build. Chromosome-name normalization does
not convert builds. The default allele catalogue is restricted to 1–22 and X;
X uses the available non-PAR panel. Expression genes retain their original scope.

Preprocessing alone does not fit or provision an expression reference. Supply
one during preprocessing or later with `infer`: a normal expression table
with `--reference` (`gene,fraction` or
`gene,expression`) or a Julia-format panel with `--reference-panel`. The latter
fits a mixture to the selected cells. During preprocessing it saves the fit
under `reference_fit/` before allele counting; during inference it embeds the fit
in the saved prepared evidence. See [REFERENCE_FITTING.md](REFERENCE_FITTING.md) for details.
The end-to-end `run` command retains the configured/default B-cell panel when no
reference is supplied. The population haplotype panel remains separate from the
expression reference. Changing expression references does not require repeating
SNP counting or phasing.

Fitting reports the reference error on the console. Values above the provisional
cutoff of **1** are labelled **reference mismatch regime**, escalating to
**severe mismatch** above **2**. Both thresholds are provisional; see the
reference-fitting guide for interpretation and limitations.

For a single end-to-end command, replace `preprocess` with `run` in the example.
It writes intermediate files to `OUT/preprocessing/`, final tables/plots to
`OUT/inference/`, and overall status to `OUT/pipeline.json`. Both `run` and
`preprocess` report stages on the console. `infer` accepts the inference options
that previously belonged to `run`.

## Tools and resources

Use `barcodecnv setup --evidence dual --genome hg38` to download the B-cell expression panel,
annotation, SNP catalogue, genetic maps and phasing reference, and install private
cellSNP-lite, bcftools and Java tools. Beagle is downloaded as a pinned jar.
See [RESOURCES.md](RESOURCES.md) for platform support, storage requirements,
configuration discovery, cache validation and retry behaviour.

The setup config is discovered automatically. Explicit `--config`, the
`BARCODECNV_PREPROCESS_CONFIG` environment variable and existing `.preprocessing/`
configs take precedence over the shared download cache. Individual resource
options still override config values. `--chromosomes` defaults to 1–22,X; use it explicitly for a chromosome subset. The legacy `setup_preprocessing.py` can still link
an existing Julia-style cache and native tools, without downloading them.

## Processing and outputs

1. Validate cells, matrix, reference and chromosome resources before expensive work.
2. Restrict the common-SNP catalogue to requested chromosomes; run cellSNP-lite
   with `--minMAF 0 --minCOUNT 2` and UMI tags CB/UB. Its AD/DP matrices are retained.
3. Make one donor pseudobulk VCF: discard sites with OTH>0; call heterozygous when
   pooled AF is 0.1–0.9, or homozygous alternate when AF=1 and DP≥10. These are the
   Julia pipeline's hard filters, not a new probabilistic genotype caller. Only
   biallelic SNVs are included. Allelic imbalance/low depth can therefore exclude
   true heterozygotes; reference matching and germline genotype ascertainment remain
   limitations of this preprocessing.
   Repeated records for the same chromosome, position, REF and ALT are used once,
   even when their rsIDs differ; their counts must agree. Positions with competing
   alleles are excluded entirely before genotype filtering. Duplicate counts are
   never summed. The same selection is applied when exporting phased counts,
   preserving the original matrix row indices. Removals are logged and recorded
   under `snp_selection` in `preprocessing.json`; this also applies to reused
   cellSNP count directories. Conflicting counts for duplicate variants remain an
   error.
4. Run Beagle sequentially per nonempty chromosome, with `impute=false`, bounded
   threads/heap (`--threads 8 --memory-gb 12`) and a recorded seed. Skip only
   chromosomes without pooled genotypes; tool failures abort the run. Index and
   concatenate chromosome outputs.
   If Beagle reports that a 40 cM window contains no reference markers or only
   one position, retry that chromosome once with an 80 cM window and the same
   inputs and heap limit. This handles sparse target windows, including those
   whose early sites are absent from the panel. Both
   attempts are logged and successful window sizes are recorded in
   `phasing_window_cm`. Other errors and failed retries abort; no chromosome is
   silently discarded.
5. Match phased hets to count rows by chromosome, position, REF and ALT. For
   `GT=0|1`, H1=DP−AD and H2=AD; for `GT=1|0` the assignment reverses. Keep each
   cell separate for downstream resampling. SNPs absent from the panel or with
   mismatched alleles are not used. No matching phased counts is an error.
6. Use the production loader to write `prepared.h5` with cell-level expression,
   allele counts, lineage labels, genetic distances and normal expression reference.

Without GP, heterozygosity is conditional on the hard genotype call (`het=1`).
Without PQ, `phase_prob=0.99` is the existing Python loader assumption, **not** a
measured phasing confidence. GQ is not treated as phase quality. These assumptions
are recorded in `preprocessing.json`; phase is subsequently inferred in the CN HMM.

Outputs include `cells.tsv`, `alleles.tsv.gz`, intermediate VCFs/count matrices,
per-command logs, `prepared.h5`, `infer.sh` and `preprocessing.json`. Each numbered
tool log contains the invoked command and its stdout/stderr; failures also record
the exit status. Console output reports stages and concise failure messages with
the log path, rather than native command lines or tool diagnostics. Logs are
named `00-bcftools.log`, `01-cellsnp-lite.log`, etc., in invocation order under
the preprocessing directory (`OUT/preprocessing/` for `run --out OUT`). Existing
log files are never overwritten. The manifest
records commands, parameters, source paths, sizes/timestamps, selected checksums,
counts and complete/failed status. Existing output directories are never overwritten;
a failure retains logs and does not publish a completed bundle. No automatic
checkpoint reuse occurs. For deliberate reuse, `--cellsnp-dir` accepts counts for
exactly the same selected cells/BAM, and `--phased-vcf` accepts an existing
single-donor phased VCF. The caller is responsible for their provenance; cell
sets, matrix axes and allele identities are checked. `--chromosomes 22` is useful
for a small smoke test; it restricts the allele processing, not expression genes.

Automated preprocessing regression checks are in
[`tests/test_preprocessing.py`](../tests/test_preprocessing.py).
