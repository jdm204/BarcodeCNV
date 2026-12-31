# Inputs and Preprocessing

Use **one donor / genetic background** and one assembly (`hg38`, `mm10` or `mm39`) per run. BarcodeCNV treats all selected cells as one cohort. If a library pools multiple donors, demultiplex donors first.

---

## 1. What You Have to Provide (Inputs)

### Inputs at a glance

| Input | CLI flag | Counts mode (`--evidence counts`) | Dual mode (`--evidence dual`) | What it is |
| --- | --- | :---: | :---: | --- |
| **Cell-to-lineage map** | `--lineage-barcodes` | **Required** | **Required** | TSV/CSV (`.gz` ok) with `cell` and `barcode` columns, or an AnnData `.obs` column name. |
| **Raw UMI counts** | `--outs`, `--matrix`, or `--anndata` | **Required** | **Required** | Cell Ranger `outs/`, 10x `.h5`/MTX directory, or Scanpy `.h5ad` with **unnormalised integer UMI counts**. |
| **Aligned BAM** *(or pre-counted phased alleles)* | `--outs`, `--bam`, or `--alleles` | — | **Required** | Indexed BAM (`.bai`/`.csi`) with `CB`/`UB` tags, or a pre-counted phased `h1`/`h2` table. |
| **Normal reference** | `--reference` or `--reference-panel` | Optional | Optional | Omit to run with a barcode-balanced cohort self-reference + automatic clonal HMM; supply a profile or panel if you have matched normals. |
| **Assembly-specific resources** | `barcodecnv setup` | **Required once** (~50 MB) | **Required once** (~10 GB) | Downloaded once per assembly by `barcodecnv setup` (see [Installation & Setup](installation.md)). |

### Chromosomes and library depth

BarcodeCNV uses chromosomes 1–22 in human or 1–19 in mouse, plus X and Y. Sex-specific calling rules still apply. BAM-based allele counting covers human autosomes and X.

Preparation subtracts UMIs assigned to mitochondrial and other nonprimary genes from each cell's gene-expression total before pooling. It removes those features and any nonprimary SNPs from the inference grid. Reference fractions are rescaled using the nonprimary mass present in the profile. Use the full gene annotation so that IDs and unique gene symbols can be matched.

A filtered matrix can hide mitochondrial UMIs inside a supplied library total. BarcodeCNV preserves depth it cannot attribute to visible rows. If excluded features are already absent, supply totals computed over the primary chromosomes **before** any other gene selection. When those rows are still present, include their counts in the input total so they are subtracted only once.

### Mouse counts

Choose the build used to generate the matrix. For mouse GRCm38 use `mm10` as shown below. For GRCm39 replace `mm10` with `mm39` in both commands. If you omit `--genome`, BarcodeCNV assumes human `hg38`.

```sh
barcodecnv setup --evidence counts --genome mm10
barcodecnv preprocess --evidence counts --genome mm10 \
  --matrix filtered_feature_bc_matrix.h5 \
  --lineage-barcodes cells.tsv \
  --out prepared_mouse
barcodecnv infer prepared_mouse/prepared.h5 --out mouse_results
```

The prepared bundle records the assembly, so `infer` reads it automatically. Find the clone assignments in `mouse_results/groups.tsv`. To run the same analysis in Python, specify the assembly on the evidence object.

```python
import barcodecnv as bc

expression = bc.from_10x("filtered_feature_bc_matrix.h5", lineage_barcodes="cells.tsv")
prepared = bc.preprocess(
    bc.CountsEvidence(expression, genome="mm10"), out="prepared_mouse"
)
result = bc.infer(prepared, out="mouse_results")
```

- Use mouse Ensembl gene IDs (`ENSMUSG...`). For AnnData with gene symbols in `.var_names` and IDs in `.var["gene_ids"]`, pass `--gene-id-key gene_ids`.
- The default uses the cohort as the expression reference. If you have matched mouse normals, you can supply a [reference profile](#option-a-providing-a-single-reference-profile-reference-referencetsv) with matching gene IDs. The built-in normal panels are human only.
- Both mouse builds support **counts only**, even if you have a BAM. You can infer gains, losses and clone relationships. Copy-neutral LOH requires allele evidence.
- Counts default to a diploid baseline. If independent evidence establishes a tetraploid baseline, pass `--baseline-ploidy 4` to `infer` or `run`. At 4N, inspect `subclonal_states.tsv`. The clonal HMM and composed calls support only 2N and 3N.

### Cell-to-lineage-barcode map (`cells.tsv`)

A CSV or TSV file (optionally `.gz`) mapping each cell ID to its static lineage barcode:

```tsv
cell	barcode
AAACGACAGCAAGTGG-1	TTTCATCAATTGTAATTT
AAACGCCTCACTGGTA-1	TAGTGTTGCTTTGGGGTA
AAACGTAAGCCCTGGA-1	TAGTGTTGCTTTGGGGTA
AAACGTAAGCCGCGTA-1	GGTATAGTACAAAAACTG
```

- Accepted column names: `cell,barcode` or `cell_barcode,lineage_barcode`.
- IDs are always kept as strings (including numeric-looking barcodes with leading zeros).
- Duplicate cell IDs or empty values are rejected.
- Cell IDs must match your expression matrix **and** (in dual mode) the BAM `CB` tags exactly, including lane suffixes such as `-1`.

### Expression counts

Three input formats are supported:

1. **Cell Ranger `outs/` directory** (`--outs /path/to/outs`): automatically uses `filtered_feature_bc_matrix.h5` (or `filtered_feature_bc_matrix/`) and, in dual mode, `possorted_genome_bam.bam` (must have a `.bai` or `.csi` index).
2. **10x count matrix** (`--matrix filtered_feature_bc_matrix.h5` or `--matrix filtered_feature_bc_matrix/`): Matrix Market directory or 10x HDF5 file. Only `Gene Expression` features enter library totals.
3. **Scanpy / AnnData `.h5ad`** (`--anndata sample.h5ad`):
   - Counts **must be unnormalised, nonnegative integer UMI counts**. Normalised or log-transformed values are rejected.
   - By default reads `.X`; pass `--layer counts` for a raw-count layer or `--use-raw` for `.raw.X`.
   - `--lineage-barcodes` can be either an `.obs` column name (e.g. `--lineage-barcodes LB`) or a path to a `cells.tsv` file (an `.obs` column takes precedence if both exist).
   - When reading from an `.obs` column, true missing values (`NaN`, `None`, `pd.NA`), `""`, and any labels listed in `--na-barcodes` are excluded as unbarcoded cells (integer clone columns are coerced to strings). Common missing-value sentinel strings (`"NA"`, `"NaN"`, `"None"`, `"null"`, `"N/A"`) raise an error unless skipped via `--na-barcodes NA` (or explicitly permitted in Python with `na_barcodes=()`). Explicit `cells.tsv` files and DataFrames still reject missing or empty entries.
   - To filter an existing `.h5ad` without rewriting it on disk, pass `--filter col=val1,val2` (repeatable across `.obs` columns), `--gene-prefix GRCh38-` (retain and strip a multi-species gene prefix before GENCODE matching and library sizing for the selected species), or `--min-barcode-cells N` (drop small barcodes during preparation).
   - Gene IDs default to `.var_names`; pass `--gene-id-key gene_ids` if Ensembl IDs live in a `.var` column.
   - **Important after gene filtering:** if your `.h5ad` was subset to highly variable genes or a partial gene list, pass `--library-size-key total_counts` pointing to an `.obs` column of pre-filtering UMI totals as described above (otherwise summing only retained genes biases exposure).
   - AnnData selects the intersection of `adata.obs_names` and your barcode map in AnnData order. 10x inputs require every cell in `cells.tsv` to be present in the matrix.

### BAM or pre-counted alleles (human hg38 dual mode only)

- **From a BAM:** pass `--outs /path/to/outs` or `--matrix ... --bam possorted_genome_bam.bam`. Standard `CB`/`UB` tags are used (override with `--cell-tag` / `--umi-tag`).
- **From pre-counted phased alleles (no BAM processing):** pass `--alleles alleles.tsv.gz` with columns `cell,chromosome,position,h1,h2` (or phased Numbat `cell,CHROM,POS,AD,DP,GT,cM` with `GT` in `0|1`, `1|0`).

---

## 2. Choosing and Preparing an Expression Reference

With cohort self-reference, an alteration carried by many barcodes shifts the reference itself. This can weaken the expression signal at its boundaries in counts mode. If a breakpoint matters for interpretation and you have matched normals, compare the same prepared data against that reference.

| Option | When to use it | What it calls |
| --- | --- | --- |
| **Omit `--reference` / `--reference-panel`** *(or pass `--reference self`)* | Default—when you don't have a matched normal reference (e.g. cell lines, solid tumours without matched normals). | **Subclonal CNAs** (differences between clones in your cohort), all dual allelic imbalances, plus automatic **clonal HMM segments** (`clonal_segments.tsv`) composed into `clone_states.tsv`. |
| `--reference reference.tsv` | When you have a single matched normal pseudobulk profile (or untreated baseline profile). | **Clonal CNAs** (relative to the supplied reference) and **subclonal CNAs**. |
| `--reference-panel b-cells-v2` *(or `lung-epithelium-v1`, `immune-v1`, a local panel directory, or Python `ReferencePanel`)* | When you have multiple normal cell-type profiles and want BarcodeCNV to fit their optimal convex mixture to your sample. | Both **clonal** and **subclonal CNAs**. |

> **Automatic mismatch guard:** If you supply an external reference that severely mismatches your assay (for example, fitting a B-cell panel to an epithelial cell line), `infer` detects the mismatch and automatically falls back to a barcode-balanced cohort self-reference during clone grouping (logged clearly on the console). Override with `--reference-mode external` or `--reference-mode self`.

> **Tip—swapping references without re-running BAM preprocessing:** You can run `barcodecnv preprocess` once without a reference and then compare references directly at inference time (`barcodecnv infer prepared.h5 --reference normal.tsv --out res_ref` vs `--reference self`).

### Option A: Providing a single reference profile (`--reference reference.tsv`)

Supply a two-column CSV or TSV (optionally `.gz`) with Ensembl gene IDs (`ENSG...` for human, `ENSMUSG...` for mouse, with version suffixes stripped automatically) and either:
- `gene` and `expression`: nonnegative summed UMI counts or mean expression across your reference cells (BarcodeCNV normalises the column over all rows in the table), or
- `gene` and `fraction`: already-normalised whole-assay fractions summing to at most 1.

```tsv
gene	expression
ENSG00000186092	12
ENSG00000241860	408
ENSG00000187634	1951
```

**Important:** Export **all measured genes** from your reference cells (do not filter to highly variable genes before summing), and use **Ensembl gene IDs** matching your query matrix rather than gene symbols. If your reference is a matched diploid normal, clonal CNAs are called against diploid; if you instead supply untreated baseline cells from the same cell line, calls reflect treatment-induced changes relative to that baseline.

**Exporting `reference.tsv` from Scanpy (Python):**

```python
import numpy as np
import pandas as pd

# `ref_adata` contains raw, unnormalised UMI counts for your reference cells
counts = np.asarray(ref_adata.layers["counts"].sum(axis=0)).ravel()  # or ref_adata.X
gene_ids = ref_adata.var["gene_ids"]  # or ref_adata.var_names if already Ensembl IDs
pd.DataFrame({"gene": gene_ids.values, "expression": counts}).to_csv(
    "reference.tsv", sep="\t", index=False
)
```

**Exporting `reference.tsv` from Seurat (R):**

```r
library(Matrix)

# Raw RNA counts for reference cells (ensure rownames are Ensembl IDs, or map via features.tsv)
ref_counts <- GetAssayData(ref_seurat, assay = "RNA", layer = "counts")
ref_df <- data.frame(gene = rownames(ref_counts), expression = rowSums(ref_counts))
write.table(ref_df, "reference.tsv", sep = "\t", row.names = FALSE, quote = FALSE)
```

### Option B: Fitting a mixture of multiple reference profiles

When you have several normal cell types or cell-state profiles (for example, epithelial subtypes or normal stromal/immune populations), BarcodeCNV can fit a non-negative convex mixture to your selected cells and report a mismatch score.

For an installed or schema-1 panel directory on the CLI:

```sh
barcodecnv fit-reference \
  --matrix filtered_feature_bc_matrix.h5 \
  --lineage-barcodes cells.tsv \
  --genes gencode.v44.annotation.gtf.gz \
  --reference-panel b-cells-v2 \
  --out fitted_reference
```

For your own custom normal reference atlas, build a schema-1 panel directory with `barcodecnv build-panel` from either a raw-count AnnData `.h5ad` file or a gene × profile TSV/CSV table:

```sh
# From an AnnData .h5ad normal atlas (uses X by default, or --layer / --use-raw)
barcodecnv build-panel \
  --anndata normal_atlas.h5ad \
  --groupby donor_id,cell_type \
  --min-cells 30 \
  --genes gencode.v44.annotation.gtf.gz \
  --id custom-normal \
  --out custom_panel

# Or from a gene x profile raw-count / fraction TSV or CSV table
barcodecnv build-panel \
  --table custom_profiles.tsv \
  --genes gencode.v44.annotation.gtf.gz \
  --id custom-normal \
  --out custom_panel
```

Useful `build-panel` options include `--gene-id-key` / `--gene-column`, `--filter col=val1,val2` (repeatable), `--include-pooled`, and `--chunk-size` for backed `.h5ad` streaming. Once saved, pass `--reference-panel custom_panel` directly to `barcodecnv fit-reference` or `barcodecnv preprocess` / `barcodecnv run`.

In Python, use `bc.panel_from_anndata()`, `bc.panel_from_table()`, and `bc.merge_panels()`:

```python
import barcodecnv as bc

# Build from AnnData (.h5ad path or AnnData object) or a gene x profile table/DataFrame
panel_a = bc.panel_from_anndata(
    "normal_atlas.h5ad",
    groupby=("donor_id", "cell_type"),
    min_cells=30,
    genes="gencode.v44.annotation.gtf.gz",
    id="atlas-a",
)
panel_b = bc.panel_from_table(
    "custom_profiles.tsv",
    genes="gencode.v44.annotation.gtf.gz",
    id="atlas-b",
    out="atlas_b_panel",
)

# Optionally intersect shared genes and combine multiple panels
panel = bc.merge_panels([panel_a, panel_b], id="combined-normal", out="combined_panel")

expr = bc.from_10x("filtered_feature_bc_matrix.h5", lineage_barcodes="cells.tsv")
fitted = bc.fit_reference(
    expr,
    genes=bc.load_resources(
        "/path/to/resources/hg38/config.json"
    ).genes,  # or GENCODE GTF path
    reference_panel=panel,
    out="fitted_reference",  # saves reference.tsv, weights.tsv, and fit.json
)
```

`fit-reference` writes `reference.tsv` (ready for `--reference fitted_reference/reference.tsv`), `weights.tsv` (fitted weight per profile), and `fit.json` (including the mean squared natural-log fitting error: values above `1` indicate reference mismatch, above `2` severe mismatch). Passing `--reference-method regional_consensus` fits chromosome-local windows first to reduce sensitivity to large clonal CNAs biasing the mixture weights.

---

## 3. Running `barcodecnv preprocess`

Running `preprocess` ahead of `infer` produces a reusable, self-contained `prepared.h5` bundle so you can experiment with inference models, baseline ploidy, or reference choices without re-reading the BAM.

### Counts-only preprocessing (~10–20 seconds)

```sh
barcodecnv preprocess \
  --evidence counts \
  --matrix filtered_feature_bc_matrix.h5 \
  --lineage-barcodes cells.tsv \
  --out prepared_counts
```

### Dual preprocessing from Cell Ranger `outs/` (~15–30 minutes for ~800 cells)

```sh
barcodecnv preprocess \
  --evidence dual \
  --outs /path/to/cellranger/outs \
  --lineage-barcodes cells.tsv \
  --threads 8 \
  --memory-gb 12 \
  --out prepared_dual
```

Add `--reference-panel b-cells-v2` (or `--reference self` / `--reference reference.tsv`) if you want the reference baked directly into `prepared.h5`.

### AnnData + BAM preprocessing

```sh
barcodecnv preprocess \
  --evidence dual \
  --anndata sample.h5ad \
  --lineage-barcodes LB \
  --layer counts \
  --gene-id-key gene_ids \
  --library-size-key total_counts \
  --bam possorted_genome_bam.bam \
  --threads 8 \
  --out prepared_dual
```

### BAM counting

When preprocessing a BAM, `preprocess` calls the Rust counter once with the following settings.

| CLI | Python | Default | Meaning |
|---|---|---|---|
| `--cell-tag` | `cell_tag` | `CB` | Corrected cell barcode |
| `--umi-tag` | `umi_tag` | `UB` | Corrected UMI |
| `--min-mapq` | `min_mapq` | 20 | Minimum mapping quality for both evidence types |
| `--min-read-length` | `min_read_length` | 30 | Aligned bases for counts, query bases for physical patterns |
| `--min-site-umis` | `min_site_umis` | 2 | Minimum distinct cell and UMI pairs across all selected cells at a site |

A site with two observations of the same allele can pass. Filtering by observed
minor allele fraction at this stage would discard sites with extreme imbalance,
including possible loss of heterozygosity. Depth is uncapped so a cutoff cannot
favor the earliest reads in the BAM. The pooled filters still govern phasing.

Unmapped, secondary, QC-failed and improperly paired reads are excluded.
Duplicate-marked reads remain eligible because the counter collapses observations
by cell, site and UMI. The first eligible base wins for counts. Other bases
contribute to site support but stay out of REF and ALT depth. Physical patterns
require a nonempty UMI, a REF or ALT call at Q20 or higher and a
non-supplementary alignment. A clipped read may therefore carry a physical
link even when too few bases align for counting.

Custom catalogues must be sorted BGZF VCFs with one biallelic A/C/G/T SNP per
position on each requested `chr`-prefixed GRCh38 chromosome. Supply a matching
`.tbi` or `.csi` to avoid temporary indexing on every run. No automatic
filtering or contig renaming is applied to panels.

BAM runs save a private checkpoint in `checkpoints/counting/counts/`.
It contains a retained-site VCF, sparse allele counts and physical read patterns.
The full read evidence stays available for later masking and phasing. When
collapsing molecules, Python skips a cell's UMI group on a chromosome only
if none of its observations overlap eligible sites.

### Pooled genotypes and phasing

For a BAM from one donor, BarcodeCNV pools UMI counts across selected cells to choose genotypes for Beagle. Two different thresholds happen to be 1%.

- **Population frequency.** The default GRCh38 catalogue contains biallelic SNPs with a minor allele frequency of at least 1% in the 1000 Genomes high-coverage panel. This determines where the counter looks.
- **Unexpected bases in this sample.** Let `DP = REF + ALT` and let `OTH` count observations matching neither allele. A site needs positive `DP` and `OTH / (DP + OTH) ≤ 0.01` by default. One unexpected base among 100 observations passes. One among 20 fails. This tolerates occasional sequencing errors at deep sites while limiting contamination from other alleles or mismapped reads. Set `--pooled-max-other-fraction` to change the fraction. The optional `--pooled-max-other` adds an absolute cap.

BarcodeCNV then uses the following defaults for sites passing those checks.

| Pooled observations | Genotype | Role |
|---|---|---|
| `ALT / DP` from 0.10 through 0.90, inclusive | `0/1` | Candidate heterozygote for haplotype counts |
| Only REF or only ALT among at least 10 REF + ALT observations | `0/0` or `1/1` | Homozygous anchor for population phasing |
| Any other pattern | Unassigned | Omitted from the Beagle input |

`--pooled-min-het-af` sets the symmetric heterozygote threshold. `--pooled-homo-alt-min-depth` applies to both kinds of homozygous anchor. Anchors help Beagle match reference haplotypes without contributing heterozygous dosage votes.

Beagle phases each chromosome with imputation disabled. RNA coverage and allelic skew influence which sites pass these filters, so estimating population and error parameters from the retained sites can distort switch probabilities. BarcodeCNV disables Beagle EM by default (`--beagle-em` enables it). Downstream inference still allows phase switches and uses physical links from molecules spanning multiple SNPs.

With a same-donor `--phased-vcf`, BarcodeCNV uses the supplied phase assignments and still counts the BAM. A phased allele table supplied with `--alleles` bypasses BAM counting and Beagle.

### Automatic tandem-paralog collapsing and paralog SNP masking

On both mouse builds, preprocessing uses the bundled mouse tandem-paralog and co-regulated gene tables. It pools counts within a cluster (for example, an H2 gene cluster) so that coordinated expression across related genes contributes one locus to the copy-number evidence.

On human GRCh38 inputs, `preprocess` (and `run`) applies two paralog safeguards by default using bundled Ensembl GRCh38 paralog tables:

- **Tandem-paralog and co-regulated cluster collapsing (`--collapse-paralogs`, `--collapse-coregulated`, enabled by default):** clusters same-chromosome paralogs with at least `--paralog-min-perc-id` (`25%`) sequence identity and genomic gap at most `--paralog-max-gap-bp` (`1000000` bp), plus curated co-regulated multi-gene loci (`HIST1`, `HIST2`, `HLA` class I/II, `IGH`/`IGK`/`IGL`, `TRA`/`TRD`/`TRB`, `KLK`, `VCX`, `MALAT1`/`NEAT1`), summing their raw UMI counts (and any attached or later-swapped external reference fractions via `with_reference()`) onto the central member's genomic coordinate while leaving intervening non-paralog genes untouched. This prevents co-regulated tandem arrays from acting as multiple independent markers of a focal CNA.
- **High-identity paralog and immune-locus SNP masking (`--mask-paralog-snps`, enabled by default in dual mode):** excludes heterozygous SNPs within `± --paralog-snp-pad-bp` (`5000` bp) of cis or trans paralogs with at least `--paralog-snp-min-perc-id` (`90%`) sequence identity, as well as hyper-polymorphic/V(D)J-rearranging immune loci: whole-locus intervals (plus `± --paralog-snp-pad-bp`) for the six dense clusters (`HLA_CLASS_II`, `IGH`, `IGK`, `IGL`, `TRA_TRD`, `TRB`) and per-gene intervals (plus `± --paralog-snp-pad-bp`) for dispersed `HLA_CLASS_I` (preserving intervening non-HLA MHC housekeeping genes such as `TUBB`/`DDR1`/`VARS2`). Non-immune co-regulated clusters (`HIST1`, `HIST2`, `KLK`, `VCX`, `MALAT1_NEAT1`) retain their germline SNPs. When physical read patterns are present, excluded SNPs are removed before molecule anchoring and physical phase-link construction so molecules spanning an excluded SNP and a retained flanking SNP anchor on the retained site and preserve exact flanking physical phase transitions across the masked interval without using excluded base calls. Persisted exclusion intervals (`provenance["paralogs"]["snp_mask_spans"]`) are also enforced during clonal LOH screening.

Disable any step with `--no-collapse-paralogs`, `--no-collapse-coregulated`, or `--no-mask-paralog-snps`, or configure custom thresholds/tables in Python via `bc.PreprocessingOptions` / `bc.ParalogOptions` and `bc.load_paralog_resource()`. Applied steps, cluster mappings, pre-collapse spans, and content-addressed paralog policies are recorded in `prepared.h5` (`provenance["paralogs"]`): repeated calls with matching settings and `--reuse` counts-to-dual upgrades are idempotent, while incompatible paralog policies or custom tables on `--reuse` / `--resume` are rejected with an error.

### Upgrading counts to dual later (human hg38 only)

If you already ran counts-only preprocessing, you can add BAM allele data without reloading/refitting expression:

```sh
barcodecnv preprocess \
  --evidence dual \
  --matrix filtered_feature_bc_matrix.h5 \
  --lineage-barcodes cells.tsv \
  --bam possorted_genome_bam.bam \
  --reuse prepared_counts/prepared.h5 \
  --out prepared_dual
```

### Resuming an interrupted BAM run

Dual preprocessing checkpoints allele counting and read patterns (`bcnv-allele-counter`), pooled genotypes, and every chromosome's Beagle phasing step. If a job is interrupted (e.g. cluster wall-time limit), resume with the exact same arguments plus `--resume`:

```sh
barcodecnv preprocess --resume \
  --evidence dual \
  --outs /path/to/cellranger/outs \
  --lineage-barcodes cells.tsv \
  --threads 8 \
  --memory-gb 12 \
  --out prepared_dual
```

---

## 4. What `preprocess` Produces

A completed dual preprocessing directory looks like this:

```text
prepared_dual/
├── prepared.h5            # Self-contained gzip-compressed bundle (input to `barcodecnv infer`)
├── preprocessing.json     # Full audit log: inputs, checksums, settings, tool versions, SNP counts
├── cells.tsv              # Validated cell -> lineage barcode table
├── alleles.tsv.gz         # Phased per-cell h1/h2 allele counts
├── allele_cell_qc.tsv     # Per-cell allele coverage QC
├── infer.sh               # Convenience one-liner to run `barcodecnv infer` on this bundle
├── ploidy/
│   ├── ploidy.json        # Automatic HF ploidy soft votes (2N / 3N / 4N / abstain)
│   ├── ploidy.png         # Visual check of genome-wide haplotype-frequency modes
│   ├── bins.tsv
│   └── observations.tsv
├── reference_fit/         # Present when --reference-panel was fitted
├── checkpoints/           # Validated counting & per-chromosome phasing checkpoints
└── logs/                  # Numbered tool logs such as 00-bcnv-allele-counter.log
```

### Check the automatic ploidy hint before running `infer`

In dual mode, `preprocess` automatically computes **haplotype-frequency (HF) ploidy votes** in 100 Mb bins and prints a line like:

```text
HF ploidy suggestion: 3N; votes 2N 37.7%, 3N 51.3%, 4N 8.1%, abstain 2.9% (not ploidy probabilities)
```

Inspect `ploidy/ploidy.png` and `ploidy/ploidy.json`. BarcodeCNV **does not silently switch baseline ploidy**—if your sample is near-triploid (`3N`) or whole-genome doubled (`4N`) and the HF vote (or orthogonal karyotype/FACS data) supports it, pass `--baseline-ploidy 3` or `--baseline-ploidy 4` to `barcodecnv infer`.

---

## 5. Optional: Quick Barcode Signal Check (No CN Model)

Before running full CN inference, you can run a fast permutation test to check whether lineage barcodes carry any genome-wide regional expression differences at all (requires no normal reference):

```sh
barcodecnv signal prepared_counts/prepared.h5 --out signal_check --permutations 199
```

---

## Next

- [Running and Reading Outputs](running-and-outputs.md) — run `infer` / `run`, inspect the output files, and interpret plots and clone tables.
