# Running Inference and Reading Outputs

This guide walks through running BarcodeCNV on a dataset, what files appear in the output directory, how to read the main plots and tables, and which few flags you are most likely to adjust.

All example outputs and figures below come from a **synthetic 4-chromosome dual-evidence dataset** (10 lineage barcodes, 352 cells) with:
- a **clonal** gain (`2+1`) on the first half of `chr1` shared by every barcode,
- a **subclonal** gain (`2+1`) on `chr2` shared by two sister clones,
- a **subclonal** loss (`1+0`) on `chr3` in one clone,
- a **subclonal** copy-neutral LOH (`2+0`) on `chr4` in one clone (total copy number 2 — invisible to expression counts alone), and
- one very sparse 2-cell barcode (`BC10`).

---

## 1. Running Inference

### From a prepared bundle (recommended)

```sh
barcodecnv infer prepared_dual/prepared.h5 \
  --out results \
  --search-threads 8 \
  --likelihood-threads 8
```

### Or end-to-end in one command (`preprocess` + `infer`)

```sh
barcodecnv run \
  --evidence dual \
  --outs /path/to/cellranger/outs \
  --lineage-barcodes cells.tsv \
  --out run_results
```

`run` places preprocessing artifacts in `run_results/preprocessing/`, inference outputs in `run_results/inference/`, and overall status in `run_results/pipeline.json`.

### Equivalent Python workflow

```python
import barcodecnv as bc

# Load from an AnnData object (or bc.from_10x("/path/to/filtered_feature_bc_matrix.h5"))
expression = bc.from_anndata(
    adata,
    lineage_barcodes="lineage_barcode",  # obs column or path to cells.tsv
    layer="counts",  # unnormalized UMI counts
    library_size_key="total_counts",  # whole-assay UMI totals
)
counts = bc.CountsEvidence(expression)
dual = bc.DualEvidence(counts, bc.BamSource("/path/to/possorted_genome_bam.bam"))

prepared = bc.preprocess(dual, out="prepared_dual")
result = bc.infer(
    prepared,
    options=bc.InferenceOptions(search_threads=8, likelihood_threads=8),
    out="results",
)

# Inspect key tables and plots directly in a notebook
groups = result.groups_table()
edges = result.tree_edges_table()
events = result.calls.events_table()
clone_states = result.call_clone_states()
clone_genes = clone_states.gene_table(
    bc.load_resources("/path/to/resources/hg38/config.json")
)  # or pass a GENCODE GTF path directly
result.plot_signals()
clone_states.plot()
result.plot_tree()  # unrooted F81 clone tree with branch CN events
```

You can reload any saved directory later without rerunning inference:

```python
result = bc.load_result("results")
```

To inspect Stage-1 breakpoints before clone grouping whilst reproducing `bc.infer()` identically (including shared-phase estimation and decoupled RNA + allele discovery in dual mode), split the workflow into `bc.call_boundaries()` and `bc.group_clones()`:

```python
opts = bc.InferenceOptions(search_threads=8, likelihood_threads=8)
calls = bc.call_boundaries(prepared, options=opts)
result = bc.group_clones(calls, options=opts.resolved_grouping_options())
```

---

## 2. Output Directory Layout (`ls`)

Running `barcodecnv infer prepared.h5 --out results` produces:

```text
results/
├── groups.tsv                     # Main table: barcode -> clone group, status, clade, confidence margins
├── grouping.json                  # Clone tree edges, resolved inference provenance, and diagnostics
├── clone_states.tsv               # Consensus CN state per clone and segment (+ conflict checks)
├── clone_states.png / .pdf        # Whole-genome clone-state calls aligned to signals.png + support
├── clone_states_regions.png/.pdf  # Equal-width tiles for variable clone intervals (un-squished labels)
├── calls.png / calls.pdf          # Per-barcode Stage-1 copy-number heatmap ordered by inferred clone
├── signals.png / signals.pdf      # Pure observed signals (expression + depth-faded phased HF in dual mode)
├── tree.png / tree.pdf            # Unrooted F81 clone tree (written when >= 2 clones)
├── informativeness.png / .pdf     # Where data actually has power to distinguish CN states
├── informativeness.tsv            # Per-barcode, per-segment informativeness summary
├── stage.json / stage_arrays.npz  # Checksum-verified snapshot for `bc.load_result("results")`
└── calls/
    ├── events.tsv                 # Shared and clonal CN events with carrier barcodes & coordinates
    ├── segments.tsv               # Cohort-shared genomic segment partition
    ├── boundaries.tsv             # Inferred breakpoints and positional uncertainty intervals
    ├── assignments.tsv            # Per-barcode event carrier assignments
    ├── barcode_cn.tsv             # Gene-level expected total CN per barcode
    ├── informativeness.tsv
    ├── profiles.tsv               # Boundary relocation log-likelihood profiles
    ├── search.tsv                 # Boundary search trace
    ├── posterior.npz              # Full barcode x marker x state posterior probabilities
    ├── prepared.h5                # Self-contained copy of prepared inputs
    ├── stage.json / stage_arrays.npz
    └── region_evidence/
        ├── regions.tsv            # Clonal vs subclonal classification per segment
        ├── informativeness.tsv
        ├── evidence.json
        └── likelihoods.npz
```

Check `grouping.json["metadata"]["resolved"]` for a single-place audit of the resolved reference mode (`external`, `self_input`, `self`, or `self_fallback`), external vs. self-reference dispersions, Stage-1 and Layer-1 depth-outlier probabilities, shared-phase window counts, and clone/placement totals.

If you also save the full clone-state stage (`clone_states.save("results/clone_states", genes=...)`), you get the additional member-level and gene-annotated tables:

```text
results/clone_states/
├── clone_states.tsv               # Consensus CN state per clone and segment (+ conflict checks)
├── clone_gene_states.tsv          # Gene-level CN state per clone (requires GTF / gene spans)
├── clone_regions_annotated.tsv    # Clone segments annotated with overlapping gene lists
├── conflicts.tsv                  # Any within-clone barcode disagreements
├── member_evidence.tsv            # Per-member support inside each clone
└── cohort_evidence.tsv
```

---

## 3. Reading the Figures

### `calls.png` — Copy-number calls ordered by clone

![Example barcode copy-number calls ordered by inferred clone](../assets/example-calls.png)

- **Rows** are lineage barcodes grouped into inferred clones (`G1`, `G2`, `G3`, or `U` for unresolved/abstained barcodes), with cell counts in parentheses.
- **Columns** are genomic segments in physical distance (Mb). Unassessed gaps are omitted; grey marks unassessed regions.
- **Color** shows copy-number class (`Diploid`, `Gain`, `Loss`, `CN-LOH`, plus `CN-imbalance` at 4N baseline). **Opacity** fades when posterior confidence is lower.
- **Labels** (`2+1`, `1+0`, `2+0`, `1+1`) show major + minor allele-specific copy numbers in dual mode.

### `signals.png` — Observed evidence ordered by inferred clone

![Example signal verification plot](../assets/example-signals.png)

Always inspect `signals.png` alongside `clone_states.png` — every panel shares the exact same barcode row order, clone separators, and whole-genome physical coordinate axis (2 panels in counts mode, 3 panels in dual mode):

1. **Observed self-centred expression:** 101-gene smoothed log-expression relative to the cohort median on a `RdBu_r` scale (blue = lower expression, red = higher expression), with symmetric limits set from the nuclear 99.5th percentile so mitochondrial or tiny-barcode outliers never wash out nuclear contrast (clipped extremes are marked with pointed colour-bar caps). Subclonal gains and losses pop out cleanly even without an external reference; clonal events cancel out.
2. **Observed reference-relative expression:** 101-gene smoothed log-expression relative to the supplied reference (scaled over nuclear reference-supported genes). Brings back clonal alterations when an external diploid reference is used, while copy-neutral LOH (`2+0`) remains flat because total copy number is unchanged.
3. **Observed phased HF (dual mode):** binned phased haplotype frequency `H1 / (H1 + H2)` in 5 Mb windows using shared-phase orientation where supported and input Beagle phase elsewhere. By default (`hf_palette="symmetric"`, `hf_fade_depth=15.0`), the palette anchors `1/2` at white, `1/3` & `2/3` at blue, `1/4` & `3/4` at amber, and `0` & `1` (LOH) at purple, smoothly fading sparse bins (`< 15` allele UMIs) toward neutral grey so low-depth speckles do not mimic LOH. Pass `hf_palette="signed"` to `result.plot_signals()` when homolog orientation sign is needed.

### `clone_states.png` and `clone_states_regions.png` — Clone consensus calls

- **`clone_states.png` (`layout="genome"`):** draws consensus clone MAP states (upper panel) and conditional support (lower panel) on the exact same physical whole-genome chromosome axis as `signals.png` (excluding mitochondrial contigs by default). In dual mode, purple diagonal hatching highlights `LOH (minor = 0, CN ≥ 2)` so copy-neutral LOH (`2+0`) stands out from diploid `1+1`, and yellow diamonds mark segments with within-clone barcode disagreement (`conflict_count > 0`). Under a cohort self-reference (`self_input`, `self`, or `self_fallback`), clonal (non-varying) intervals are unidentifiable against the cohort median and are shaded neutral grey (`Unassessed (clonal under self-reference)`).
- **`clone_states_regions.png` (`layout="regions"`):** renders each variable subclonal interval as an equal-width tile so narrow focal events, their state labels, support percentages, and genomic coordinates remain legible without label overlap.

### `tree.png` — Unrooted clone tree

![Example unrooted F81 clone tree with branch CN events](../assets/example-tree.png)

- **Solid teal circles** (`G1`, `G2`, `G3`) are observed clones, sized by cell count and labelled with their barcode and cell totals. **Open circles** are inferred ancestral branch points (Steiner nodes).
- **Branches** are annotated with expected segment-level CN transitions (`ev`) and the largest-span nuclear separating CN events (mitochondrial contigs excluded; capped at 2 per branch with a `(+N)` overflow badge; pass `show_events=False` or `max_branch_events=...` to `result.plot_tree()` to adjust).
- Sparse barcodes placed onto a deeper branch (`status == "clade"`) are drawn as dashed amber attachments on their separating edge; abstained barcodes are summarised in the footer.

---

## 4. Reading the Main Tables

### `groups.tsv` — Clone membership and placement confidence

```text
barcode  group  cells  fit_group   status  clade  log_margin  clade_log_margin
   BC01      2     45          2 assigned      2      360.91            360.91
   BC02      2     40          2 assigned      2      336.08            336.08
   BC03      2     35          2 assigned      2      338.86            338.86
   BC04      1     45          1 assigned      1      338.65            338.65
   BC05      1     38          1 assigned      1      333.98            333.98
   BC06      1     32          1 assigned      1      320.59            320.59
   BC07      3     45          3 assigned      3      336.71            336.71
   BC08      3     38          3 assigned      3      318.11            318.11
   BC09      3     32          3 assigned      3      311.19            311.19
   BC10      1      2          1 assigned      1       30.45             30.45
```

- `group`: final clone assignment (`1, 2, ...`, or `0` if the barcode could not be placed into a single clone at `--placement-odds`).
- `status`:
  - `assigned` — placed onto a single clone. When multiple clones were fitted, the best clone must clear `log(placement_odds)` against all remaining clones combined: $s_* - \operatorname{logsumexp}_{c \neq c_*} s_c \ge \log(\text{placement\_odds})$.
  - `clade` — placed on the smallest proper tree bipartition side $A$ containing the credible clones that satisfies both $\Delta_{\text{mass}} = \operatorname{logsumexp}_{c \in A} s_c - \operatorname{logsumexp}_{c \notin A} s_c \ge \log(\text{placement\_odds})$ and $\Delta_{\text{BF}} = \log \operatorname{BF}(A : A^c) \ge \log(\text{placement\_odds})$ (`clade_log_margin` records their minimum, unifying the leaf and clade rule). Inspect `clade` for its members (e.g. `1,3`); `group` is `0`.
  - `abstained` — no containing bipartition side qualifies (`group` is `0`; `clade` retains the pairwise credible set and `clade_log_margin` reports the fallback margin of the smallest containing side).
- `fit_group`: clone in the fitted partition before leave-one-out placement (diagnostic only; use `group` and `status` for downstream genotype–phenotype analysis).
- `log_margin`: leave-one-out pairwise log score gap between the best clone and runner-up ($s_* - s_{(2)}$); `clade_log_margin` records the unified $\min(\Delta_{\text{mass}}, \Delta_{\text{BF}})$ placement margin (which reduces to $s_* - \operatorname{logsumexp}_{c \neq c_*} s_c$ for a single clone).

### `result.tree_edges_table()` — Clone phylogeny

```text
 parent  child  parent_is_observed  child_is_observed  expected_events  reset_probability  n_diff_segments  n_supported_segments  n_rna_only_segments  n_opposed_segments  allele_log_bf    allele_support
      4      2               False               True             1.08             0.0285                1                     1                    0                   0          84.12  allele_supported
      4      3               False               True             1.03             0.0276                1                     1                    0                   0          71.40  allele_supported
      1      4                True              False             1.03             0.0276                1                     1                    0                   0          92.05  allele_supported
```

Each row is an edge in the inferred clone tree. Nodes with `*_is_observed == False` (here node `4`) represent unobserved ancestral branch points; `expected_events` gives the expected number of segment-level CN changes along that branch. In dual mode, `n_diff_segments`, `n_supported_segments`, `n_rna_only_segments`, `n_opposed_segments`, `allele_log_bf`, and `allele_support` (`allele_supported`, `rna_only`, `allele_opposed`, or `counts_only`) report whether the split across that edge is corroborated by allele evidence over all differing nuclear segments (also summarised in `grouping.json["metadata"]["cohort_diagnostics"]["edge_concordance"]`). An edge is only marked `allele_opposed` when `allele_log_bf <= -2.0` with zero supporting segments (`n_supported_segments == 0`), so a single high-copy amplicon mismatch cannot mask multiple genuinely allele-supported CNAs on the same branch.

If a dual-mode cohort triggers `rna_only_warning` (e.g. cell-type heterogeneity across barcodes) and you explicitly want an allele-corroborated partition, call the opt-in `result.collapse_unsupported_edges(min_allele_log_bf=2.0)` (or `drop_statuses=("allele_opposed",)` to keep `rna_only` balanced/focal splits whilst dropping actively allele-opposed edges). This iteratively contracts unsupported edges, refits F81 branch lengths and leave-one-out placements on the contracted tree, and records contraction provenance in `metadata["edge_collapse"]`. It is never enabled by default because balanced CNAs (`1+1 <-> 2+2`) and SNP-sparse focal events carry little or no allelic contrast.

### `calls/events.tsv` — Shared and clonal CN events

```text
 event_id  chromosome     start        end  copy_number  carrier_count       sharing  state_label  carriers
D001.E001        chr1   2012499   60012499            3             10  all_barcodes          2+1  (BC01, ..., BC10)
D002.E001        chr2   2012499  118012500            3              7        shared          2+1  (BC04, ..., BC10)
D003.E001        chr3   2012499  118012500            1              4        shared          1+0  (BC04, BC05, BC06, BC10)
D004.E001        chr4   2012499  118012500            2              3        shared          2+0  (BC07, BC08, BC09)
```

### `clone_states.tsv` — Consensus state per clone and segment

```text
 group  region_id  chromosome     start        end  members  state  conditional_support  conflict_count
     1       R001        chr1   2012499   60012499        4    2+1                 1.00               0
     1       R002        chr1  60012499  118012500        4    1+1                 1.00               0
     1       R003        chr2   2012499  118012500        4    2+1                 1.00               0
     1       R004        chr3   2012499  118012500        4    1+0                 1.00               0
     1       R005        chr4   2012499  118012500        4    1+1                 1.00               0
```

Check `conflict_count` and `conflicts.tsv` to see whether any barcode inside a clone disagrees with the clone consensus in a specific segment. In dual mode, `allele_log_bf` and `allele_support` (`allele_supported`, `rna_only`, `allele_opposed`, `balanced_state`, `baseline`, `haploid_region`, `unassessed`) report whether the allele channel independently corroborates each clone-level call over the ploidy baseline; `allele_supported` additionally requires that the leave-one-island-out minimum allele log-BF remain strictly positive (`> 1e-6`), preventing a single cis-ASE or monoallelically expressed gene island from conferring `allele_supported` status. Under a cohort self-reference (`self_input`, `self`, or `self_fallback`), clonal (non-varying) intervals are gated by Layer-2 `segment_subclonal_probability` (when present) and have empty `state` (`NA`) and `NaN` `conditional_support` because clonal absolute copy number is unidentifiable against the cohort median (pass `allow_self_ref_clonal=True` to `result.call_clone_states()` only if you explicitly want exploratory calls there). Use `clone_states.gene_table(genes)` to look up any gene of interest across clones (e.g. `clone_genes.loc[clone_genes.gene_name == "MYC"]`).

---

## 5. Exploratory Clonal Profiling and Explicit Composition

When a matched diploid normal reference is unavailable—or when Stage 1/2 fell back to a cohort self-reference—you can inspect cohort-shared clonal copy-number structure separately from clone grouping using `bc.infer_clonal_profile()` and optionally combine it with clone states via `bc.compose_clone_states()`:

```python
# 1. Infer exploratory clonal HMM segments (automatically shrinks any preserved
#    external reference, or pass reference="none" for pure reference-free mode)
clonal = bc.infer_clonal_profile(result)
clonal_rf = bc.infer_clonal_profile(result, reference="none")

clonal.events()  # Non-baseline segments with corroboration & ref-offset diagnostics
clonal.plot()  # Whole-genome clonal dosage & callable-site heterozygosity

# 2. Explicitly compose clonal + subclonal states on the same grouping
composed = bc.compose_clone_states(clone_states, clonal_profile=clonal)
composed.table()  # Exact half-open partition with call_source & LOH diagnostics
composed.plot()
composed.save("results/composed_clone_states")  # Versioned snapshot (load_result)

# 3. Independent arm-level measurement summary (fixed-threshold screening candidates)
arm_screen = bc.diagnostics.screen_clonal_arms(prepared)
arm_screen.table()
```

Key columns to inspect:

- **`ClonalProfileResult.table()`:**
  - `obs_dosage` and `obs_dosage_ref_free` (NB-inverted detection dosage), `ref_free_state`, `log_bf_cna_vs_ref_offset`, and `ref_dependent_call` expose whether an altered call depends on the external reference panel or can be explained by a shared regional reference offset.
  - `n_callable_sites`, `n_callable_genes`, `callable_het_rate`, and `allelic_status` (`resolved` vs `unresolved`) use pre-filter `measured_alleles` coverage to distinguish callable homozygosity (genuine LOH) from missing SNP coverage. In BAM-backed dual runs, physical phase links are propagated across allele-bearing genes (`clonal.metadata["physical_phase_used"]`), and adjacent decoded segments share a single non-overlapping TSS-midpoint breakpoint.
  - `n_barcodes_informative`, `n_barcodes_supporting`, `n_barcodes_conflicting`, `ancestral_log_bf`, `corroboration_status` (`supported`, `rejected`, `unassessed`), and `ancestral_supported` test whether the pooled segment state is corroborated across barcodes rather than driven by a subclonal subset.
- **`ComposedCloneStatesResult.table()`:**
  - Builds an exact 0-based half-open partition over clone-state intervals, retaining uncovered gaps as `unassessed` (`state = None`) and re-scoring clone posteriors independently on each piece whenever a varying region straddles a clonal breakpoint. Under self-reference (`anchor_subclonal_to_clonal=True`), self-reference fractions are de-biased on non-baseline clonal segments that either pass `ancestral_supported` or have a strict majority of supporting barcodes with cohort `obs_dosage` closer in log-space to `expected_fold` than to `1.0`, resolving subclonal changes atop clonal backgrounds (such as `2+1 -> 1+1`) whilst keeping unassessed clonal fills strictly gated on `ancestral_supported=True`.
  - Inherits the grouping's baseline ploidy (`2N` or `3N` in dual mode; `2N` in counts-only mode) and raises `ValueError` for unsupported baseline ploidies (e.g. `4N`) or mismatched `clonal_profile` / `clonal_options` ploidies (whereas standalone `infer_clonal_profile()` compares `2N` vs `3N` automatically in dual mode).
  - `call_source` records provenance from evidence of variation across clones: `subclonal`, `clonal_hmm` (filled only when `clonal_ancestral_supported` is `True`), `clonal_external` / `clonal_cohort`, or `unassessed` (uncovered gaps and rejected pooled candidates, which still preserve `clonal_background` and `clonal_support` for review).
  - Clonal-LOH ladder conditioning is **opt-in** (`enforce_clonal_loh=False` by default). Every dual-mode assessed row preserves `raw_loh_mass`, `loh_conflict`, and `loh_conditioned`; even when `enforce_clonal_loh=True`, conditioning is vetoed when `raw_loh_mass < min_loh_mass` (`1e-3`), `not ancestral_supported`, or `allelic_status == "unresolved"`, and propagates uncertainty in the clonal LOH premise.
  - `composed.save(out)` writes `stage.json`, `stage_arrays.npz`, `composed_clone_states.tsv`, `clonal_profile.tsv`, and the nested `clone_states/` snapshot; `bc.load_result(out)` (or `bc.ComposedCloneStatesResult.load(out)`) restores the exact supplied `clonal_profile`, states, conflicts, metadata, and plots without refitting.

---

## 6. Choosing a CN Model and Baseline Ploidy

If you omit `--model` (or `model=` in Python), BarcodeCNV picks the compact default matching your evidence mode and rejects incompatible choices (such as a haplotype model on counts-only data):

| Mode | CLI `--model` | Python class | Default | States (`2N` baseline) | When to use |
| --- | --- | --- | :---: | --- | --- |
| **Counts** | `total-cn-3` | `TotalCNModel3States` | Yes | CN `1, 2, 3` (`2, 3, 4` at `3N`; `3, 4, 5` at `4N`) | Standard counts-only runs (loss / baseline / gain around ploidy). |
| **Counts** | `total-cn-6` | `TotalCNModel6States` | — | CN `0, 1, 2, 3, 4, 5` | Homozygous deletions (`CN0`) or high-level gains (`CN4–5`). |
| **Dual** | `haplotype-1` | `HaplotypeCNModel1` | Yes | `1+1`, `1+0`, `2+0` (CN-LOH), `2+1`, `5+1`, `0+0` *(at `4N`: `2+2`, `2+1`, `1+1`, `4+0`, `3+1`, `3+2`, `5+1`, `0+0`)* | Standard dual runs — compact, fast, covers the canonical events. |
| **Dual** | `haplotype-large` | `HaplotypeCNModelLarge` | — | All 16 unordered `(major+minor)` pairs with total CN `0..6` | Complex karyotypes, multi-copy gains/losses, or `3N` samples where `CN4` states (`2+2`, `3+1`, `4+0`) matter. |

### Switching model or baseline ploidy

In dual mode, check the HF ploidy diagnostic produced during preprocessing (`ploidy/ploidy.png` and `ploidy/ploidy.json`). If your cohort is near-triploid (`3N`) or whole-genome doubled (`4N`), pass `--baseline-ploidy` explicitly; for `3N` dual cohorts, pairing `--baseline-ploidy 3` with `--model haplotype-large` exposes `CN4` (`2+2`, `3+1`, `4+0`) and `CN5` states that `haplotype-1` omits:

```sh
barcodecnv infer prepared_dual/prepared.h5 \
  --model haplotype-large \
  --baseline-ploidy 3 \
  --out results_3n
```

In Python:

```python
result = bc.infer(
    prepared_dual,
    model=bc.HaplotypeCNModelLarge(baseline_ploidy=3),
    out="results_3n",
)
```

For `4N` dual runs, copy-neutral imbalance (`3+1`, dosage `1.0` with a 3:1 allelic ratio) is reported as its own fifth class (`cnimbalance`) alongside `4+0` CN-LOH and `2+2` baseline.

---

## 7. Other Flags You May Want to Tune

Most runs work out of the box with defaults. Beyond `--model` and `--baseline-ploidy`, the main flags are:

| Flag                                        | Default                                      | When to change it                                                                                                                                                                                   |
|---------------------------------------------|----------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `--reference-mode {auto,external,self}`     | `auto`                                       | `auto` checks external-reference dispersion before Stage 1 and falls back to cohort self-reference on severe mismatch. Force `self` for relative subclonal grouping or `external` to retain clonal calls against an external reference. |
| `--depth-outlier-probability`               | `auto` (`0.30` self Stage 1; `0.05` ext/L1)  | Controls the CN-independent depth outlier weight. Setting an explicit value overrides both Stage 1 and Layer 1 (e.g. `0.5` when forcing a mismatched external reference). |
| `--no-shared-phase`                         | off (shared phase on)                        | Disable allele-only cohort shared-phase refinement in dual mode and rely solely on Beagle + physical phase transitions. |
| `--placement-odds`                          | `10.0`                                       | Raise (e.g. `50`) for stricter single-clone placement (more barcodes placed on clades or abstained); lower cautiously if inspecting borderline small barcodes.                                      |
| `--grouping-structure {tree,flat}`          | `tree`                                       | `tree` models evolutionary branching and enables clade placement; `flat` treats clones as unrelated groups.                                                                                         |
| `--boundary-penalty`                        | `5.0`                                        | Raise (e.g. `8–10`) for fewer, coarser breakpoints; lower slightly if a real focal event is missed.                                                                                                 |
| `--centromere-policy {include,mask,split}`  | `include`                                    | `mask` skips centromeric markers while letting events span the centromere; `split` fits p and q arms independently.                                                                                 |
| `--search-threads` / `--likelihood-threads` | `8` / `8`                                    | Match to your allocated CPU cores.                                                                                                                                                                  |

---

## Next

- [Assigning Unbarcoded Cells](cell-assignment.md) — transfer your established clones to cells in the same sample that lacked a detected lineage barcode.
- [How BarcodeCNV Works](../methods/statistical-model.md) — full mathematical and algorithmic documentation.
