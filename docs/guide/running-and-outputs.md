# Running Inference and Reading Outputs

This guide walks through running BarcodeCNV on a dataset, **what files you get out**, how to read every table and figure, how to reload saved results in Python, and which flags you are most likely to adjust.

All example figures and tables below come from a **synthetic 6-chromosome dual-evidence dataset** (`chr1`–`chr6`, 10 lineage barcodes, 352 cells) with:
- a **clonal** gain (`2+1`) on `chr1p` shared by every barcode,
- a **subclonal** gain (`2+1`) on `chr2` shared by two sister clones (`G1` and `G3`),
- a **subclonal** loss (`1+0`) on `chr3` in `G1`,
- a **subclonal** copy-neutral LOH (`2+0`) on `chr4` in `G3` (total copy number 2 — invisible to expression counts alone), and
- one sparse 2-cell barcode (`B10` / `BC10`) in `G1`.

---

## 1. Running Inference

For [mouse counts](inputs-and-preprocessing.md#mouse-counts), use `run --evidence counts --genome mm10` or `--genome mm39` with raw inputs. For prepared data, `infer` reads the assembly from the bundle. The haplotype fractions, allele-specific labels and copy-neutral LOH calls in the human dual example below are unavailable in counts mode.

### From a prepared bundle (recommended)

```sh
barcodecnv infer prepared_dual/prepared.h5 \
  --out results \
  --search-threads 8 \
  --likelihood-threads 8
```

Both evidence modes estimate how much each gene varies across barcodes after accounting for expression at nearby genes. Genes that vary unusually strongly contribute less to boundary discovery and clone grouping. Coordinated expression changes across several genes can still look like a copy-number change.

### Or end-to-end in one command (`preprocess` + `infer`)

```sh
barcodecnv run \
  --evidence dual \
  --outs /path/to/cellranger/outs \
  --lineage-barcodes cells.tsv \
  --out run_results
```

`run` places preprocessing artefacts in `run_results/preprocessing/`, inference outputs in `run_results/inference/`, and overall status in `run_results/pipeline.json`.

### Equivalent Python workflow

```python
import barcodecnv as bc

# Load from an AnnData object (or bc.from_10x("/path/to/filtered_feature_bc_matrix.h5"))
expression = bc.from_anndata(
    adata,
    lineage_barcodes="lineage_barcode",  # obs column name (str) or pathlib.Path("cells.tsv")
    layer="counts",  # unnormalised UMI counts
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
groups = result.groups_table()  # B1..BN IDs, clone & clade placements
clone_states = result.composed_clone_states  # Composed clonal + subclonal clone CN
clonal = result.clonal_profile  # Cohort-shared clonal HMM segments
edges = result.tree_edges_table()  # Clone phylogeny & allele support
clone_genes = result.clone_gene_states_table()  # Final calls for overlapping genes

result.plot_summary(pooled=True)  # Whole-genome pooled clone calls per barcode
result.plot_summary(pooled=False)  # Independent per-barcode Stage-2 posteriors
result.plot_signals()  # Observed and adjusted expression, plus both HF views in dual mode
result.plot_tree()  # Unrooted F81 clone tree with branch CN events
```

### Reloading saved results later

By default, each saved inference directory includes a lightweight `snapshot/` (no duplicated `prepared.h5`) so you can reload tables, calls, and summary/clone/tree plots directly:

```python
result = bc.load_result("results")
```

To unlock raw-evidence methods that read individual gene counts or SNPs (such as `result.plot_signals()`, `result.plot_subclonal_region(...)`, or re-running `bc.infer_clonal_profile()`), re-attach the original `prepared.h5` (verified by fingerprint):

```python
prepared = bc.load_prepared("prepared_dual/prepared.h5")
result = bc.load_result("results", prepared=prepared)
# or: result = result.with_prepared(prepared)
```

To inspect Stage-1 breakpoints before clone grouping whilst reproducing `bc.infer()` identically (including decoupled RNA + allele discovery in dual mode), split the workflow into `bc.call_boundaries()` and `bc.group_clones()`:

```python
opts = bc.InferenceOptions(search_threads=8, likelihood_threads=8)
calls = bc.call_boundaries(prepared, options=opts)
result = bc.group_clones(calls, options=opts.resolved_grouping_options())
```

---

## 2. What You Get Out (Output Directory Layout)

Open **`results/index.html`** after `infer` or **`run_results/inference/index.html`** after `run`. The overview works offline. Keep the inference directory together when copying it so the relative links and images work. With `--no-plots`, the page still shows clone membership and links to the tables.

Running `barcodecnv infer prepared.h5 --out results` produces a clean directory separating primary tables at the top level, all figures under `plots/`, and the reloadable Python state under `snapshot/`:

```text
results/
├── index.html                         # Offline clone overview, figures and links to all files
├── groups.tsv                         # Barcode IDs (B1..BN), sequences, clone/clade assignment & confidence
├── clone_states.tsv                   # Primary CN table: composed clonal + subclonal state per clone & segment
├── clonal_segments.tsv                # Cohort-shared clonal HMM segments (dosage, LOH & barcode corroboration)
├── subclonal_states.tsv               # Subclonal (clone-varying) segments only, with allele support & conflicts
├── clone_gene_states.tsv              # Optional final state per clone and gene overlap (--gene-states)
├── region_genes.tsv                   # Region -> overlapping genes lookup (joinable on region_id / segment_region_id)
├── tree_edges.tsv                     # Unrooted clone-tree branches & allele concordance (when >= 2 clones)
├── phase_edges.tsv                    # Per-region branch evidence in shared-phase dual trees
├── informativeness.tsv                # Per-barcode, per-segment power & independent Stage-2 posteriors
├── summary.json                       # Resolved settings, reference audit, diagnostics & output manifest
├── diagnostics.json                   # Only with --no-snapshot and fitted drift or shared-phase details
├── plots/
│   ├── calls_genome_pooled.png/.pdf   # Whole-genome CN per barcode using pooled clone calls
│   ├── calls_genome_unpooled.png/.pdf # Independent per-barcode Stage-2 posteriors (faded by support)
│   ├── signals.png/.pdf               # RNA comparisons, gene detection and paired HF panels in dual mode
│   ├── clone_states.png/.pdf          # Whole-genome composed clone consensus states + support
│   ├── clonal_segments.png/.pdf       # Cohort clonal dosage & callable-site heterozygosity
│   ├── subclonal_states.png/.pdf      # Whole-genome subclonal clone calls
│   ├── subclonal_states_regions.png/.pdf # Equal-width tiles for subclonal intervals (readable labels)
│   └── tree.png/.pdf                  # Unrooted F81 clone tree with separating CN events (when >= 2 clones)
└── snapshot/
    ├── stage.json / stage_arrays.npz  # Checksum-verified detached snapshot for `bc.load_result("results")`
    └── calls/                         # Lightweight Stage-1 metadata snapshot (no duplicated prepared.h5)
```

### Matching regions across files

Use `region_id` (for example `R002`) to match phase evidence, barcode evidence and subclonal states. The phase tables also include genomic coordinates and the discovery `segment_id` for joining to optional `segmentation/segments.tsv`.

A clonal breakpoint can divide `R002` into `R002.1` and `R002.2`. Both `clone_states.tsv` and `region_genes.tsv` keep the exact piece in `region_id` and the original `R002` in `segment_region_id`. Join those two tables on the exact piece. Use the original ID to look up evidence for the whole segment. Count a segment's evidence once even when it has several pieces.

### What to look at first

| Question | Start with |
| --- | --- |
| Which lineage barcodes belong to the same clone, and how confident is each placement? | `groups.tsv` and `plots/tree.png` |
| What is the full copy-number profile of each clone (clonal background + subclonal changes)? | `clone_states.tsv` and `plots/calls_genome_pooled.png` |
| Do the raw expression and haplotype-frequency data visibly back up the inferred clones? | `plots/signals.png` alongside `plots/calls_genome_pooled.png` |
| How strongly does each individual barcode support a call on its own (without clone pooling)? | `plots/calls_genome_unpooled.png` and `informativeness.tsv` |
| What distinguishes clones at a specific subclonal locus, and is any barcode ambiguous there? | `subclonal_states.tsv` and `result.plot_subclonal_region("<region_id>")` |
| What clonal alterations are shared across the entire cohort? | `clonal_segments.tsv` and `plots/clonal_segments.png` |
| Is my gene of interest (e.g. `MYC`, `RB1`, `TP53`) altered in any clone? | Join `region_genes.tsv` to `clone_states.tsv` on `region_id` (or `subclonal_states.tsv` / `informativeness.tsv` on `segment_region_id`) |
| Which settings and reference mode were actually resolved? | `summary.json` (`metadata.resolved`) |

### Optional advanced outputs

Dual tree grouping uses shared phase by default, including when you call
`group_clones()` directly. Set `SubclonalMixtureOptions(shared_phase=False)`
at grouping time or `InferenceOptions(shared_phase=False)` for an end-to-end
run to disable it. Flat grouping and counts-only runs skip this step.
If you supplied explicit phase probabilities or paths to
`fit_shared_boundaries()`, grouping respects those inputs and skips the
clone-shared phase model. Set `InferenceOptions(calibration_iterations=60)` or
`--calibration-iterations 60` to control the maximum number of Stage 1
calibration EM iterations. This setting leaves the shared-phase sampler unchanged.

By default, shared-phase dual trees allow allele imbalance at a gene or other observation unit to follow a shared
local haplotype pattern independently of clone membership. The probability
applies per unit conditional on the ordinary ASE outlier being absent.
The default probability is 0.05. To disable this component, set
`regulatory_probability=0` on `InferenceOptions` or `SubclonalMixtureOptions`.

On adaptive dual trees, the ordinary search and ploidy selection run first.
Each refinement round compares adjacent observed groups and pairs of terminal
groups that meet at a degree-three unobserved ancestor. For both the current
partition and each possible merge, the algorithm tests nearby arrangements
of branches. Each tree refits its branch rates and shares phase draws with
the other candidates. If a merge wins, the algorithm applies it and repeats.
Otherwise it keeps the best local tree for the current groups and stops.
This can change the topology even when all fitted groups stay separate.
`result.metadata["regulatory_comparisons"]` records group numbers within
each round, the ordinary margin (`original`), the shared-phase margin
(`paired`) and the merge decision. Both margins compare the same two trees,
selected by shared-phase score for the current and merged partitions. Positive margins favour keeping
the groups separate. Small margins near zero can change sign with numerical
integration or sampling. The local search cannot add splits and may miss
merges between distant groups.

Placement and shared-phase clone calls use the regulatory component, including
on fixed offset grids where the merge pass is skipped. Boundary discovery,
ordinary fit diagnostics and optional allele-only contraction keep their
existing models. Counts-only inputs, flat grouping, disabled shared phase and explicit phase
inputs skip this component.

- **Dual tree runs with shared phase** also write `phase_edges.tsv`. Use `result.phase_states_table()` for unordered state probabilities by **fit_group** and segment. These condition on the fitted tree before placement. Use this table to audit the fit. For biological interpretation use the post-placement states below. Use `result.phase_edges_table()` for segment contributions to the `tree_edges.tsv` columns. Positive `joint_log_bf` favours retaining the fitted branch. Positive `conditional_allele_log_bf` means alleles increase that support relative to RNA alone. Optional edge contraction uses `allele_log_bf` and `allele_support`, which measure a separate allele-only contrast.
- **Stage-1 segmentation tables (`--save-segmentation` / `InferenceOptions(save_segmentation=True)` / `result.save(..., segmentation=True)`):** omitted by default to keep the output directory focused on final Stage-2 calls. When enabled, writes raw Stage-1 shared-boundary outputs under `results/segmentation/`:
  - `segments.tsv` (cohort-shared segment partition with `n_markers`), `boundaries.tsv` (breakpoints, support intervals, and leave-one-gene-out diagnostics), `events.tsv` (Stage-1 carrier events), `assignments.tsv` (per-barcode event probabilities), `region_evidence.tsv` (Stage-1 region metrics), `barcode_cn.tsv.gz` (gene-level expected total CN per barcode), and `posterior.npz`. (Relocation profiles `profiles.tsv.gz` can also be exported via `result.calls.save(..., write_profiles=True)`.)
- **Skip snapshots (`--no-snapshot` / `snapshot=False`):** omits `snapshot/` if you only need flat TSVs and figures.
- **Final calls by gene** — pass `--gene-states`, `InferenceOptions(gene_states=True)` or `result.save(out, gene_states=True)`. This can generate a large table. Each clone gets a row for each gene–region overlap, including unassessed intervals. A gene spanning a breakpoint can have multiple rows. Check `gene_overlap_fraction` and `fully_contained` before assigning a state to a whole gene. An overlap alone does not establish gene expression or functional impact. The annotation source is recorded in `summary.json` under `region_genes.source`.
- **Standalone segment diagnostics** — `result.call_clone_states().save("segment_details", genes=...)` writes `segment_states.tsv` for all original segments before composition, including those with no variation. It includes `conflicts.tsv`, `member_evidence.tsv` and `cohort_evidence.tsv`. Supplying gene spans also produces `segment_gene_states.tsv` and `clone_regions_annotated.tsv`. For final calls including the clonal background use the inference directory's `clone_states.tsv`.
- **Zoomed per-region detail plots (`plots/regions/`):** use `--region-plots` or `InferenceOptions(region_plots=True)`. Off by default so highly aneuploid cohorts do not spend minutes rendering hundreds of per-locus files. Generate individual regions on demand via `result.plot_subclonal_region("<region_id>")` (with `prepared` attached), or write all subclonal regions at once via `result.save(out, region_plots=True)`.

---

## 3. Reading the Figures (`plots/`)

All barcode-level figures use deterministic short barcode IDs (`B1..BN`, ranked by descending cell count and listed alongside raw sequences in `groups.tsv`), formatted as `G1 | B1 (168)` (clone, barcode ID, cell count), and share the exact same barcode row order and whole-genome coordinate axis.

### `plots/calls_genome_pooled.png` vs `plots/calls_genome_unpooled.png`

Both plots show whole-genome copy-number calls with barcodes grouped by inferred clone (`G1`, `G2`, `G3`, or `U` for clade/abstained barcodes):

- **`calls_genome_pooled.png` (clone-pooled calls):** shows each barcode's final composed clone-level CN state (`clone_states.tsv`), giving the cleanest overview of what alterations each clone carries across the cohort once barcodes are pooled within clones.

![Example whole-genome clone-pooled per-barcode calls](../assets/example-calls-pooled.png)

- **`calls_genome_unpooled.png` (independent per-barcode calls):** shows each barcode's own Stage-2 posterior CN call *without* sharing strength across its clone, faded smoothly toward neutral grey where posterior confidence is lower. Use this to see which individual barcodes carry strong standalone evidence and which smaller barcodes (such as 2-cell `B10`) rely on clone pooling.

![Example whole-genome independent per-barcode calls](../assets/example-calls-unpooled.png)

Colors indicate CN class (`Diploid`, `Gain`, `Loss`, `CN-LOH`, plus `CN-imbalance` at 4N baseline); purple diagonal hatching marks LOH states (`minor = 0`, total CN ≥ 2). To keep narrow segments legible across the whole genome, text state labels (`2+1`, `1+0`, `2+0`) are omitted on these whole-genome views and shown on the zoomed region and tile plots instead.

### `plots/signals.png` — Comparing expression and haplotype fractions

Read down the same barcode rows and genomic positions in each panel. Compare them with `calls_genome_pooled.png` to see which expression changes coincide with a reported gain or loss.

1. **Observed expression relative to the external reference** appears when a supplied reference is available. If grouping used self-reference, this panel still shows the original external comparison. A mismatched reference can make many barcodes look altered together.
2. **Self-centred expression** compares each barcode with the mean gene fractions across positive-depth barcodes. Each barcode has equal weight. This highlights differences between barcodes and centres changes shared by the whole cohort near zero.
3. **Model-adjusted expression** removes estimated barcode-wide and regional shifts, including reference bias. Within each fitted segment, the model uses RNA to weigh possible copy numbers separately for each barcode. The adjustment uses the fitted reference, which can include clonal corrections. It uses neither clone assignments nor reported clone dosages. This panel requires Stage-2 evidence.
4. **Observed haplotype fraction (HF)** shows H1 / (H1 + H2) using the input phase or an explicitly supplied phase estimate.
5. **Phase-adjusted HF** uses other barcodes to estimate where the haplotype labels may have switched. Each row still shows only that barcode’s own reads. Opposite orientations can cancel within a bin, so aligning them can reveal imbalance that was hard to see above.
6. **Clonal gene-detection signal** shows how often genes are detected across all cells. The curve uses the clonal caller’s negative-binomial conversion from detection frequency to expression rate, before segmentation. It shows a rolling median over up to 101 active genes divided by the autosomal median. A value of 1 marks typical detection. The curve requires at least 20 active genes on a chromosome and omits chrY. It uses no external reference, fitted breakpoints or copy-number calls.

Only dual runs include the two HF panels. They share the same 5 Mb bins, heterozygosity weights and depth shading. White indicates balance, blue marks 1/3 and 2/3, amber marks 1/4 and 3/4, and purple marks 0 and 1. Bins below 15 allele observations fade towards grey by default. With `result.plot_signals(hf_palette="signed")`, the sign in the adjusted panel is relative to the estimated local orientation. It does not identify a parental homolog across regions or rows.

For the phase-adjusted view, barcodes are divided deterministically into five folds. A separate allele-only model estimates orientation from the other folds using the prepared haplotypes, switch probabilities and counts grouped by gene unit. It uses no RNA expression, clone assignments or copy-number calls. Shared allele-specific expression or a change in which homolog is amplified can mimic a phase switch. Compare both panels before interpreting a change. The display adjustment does not affect inference.

All expression panels use the same log₂ fold scale from −1 (blue) to +1 (red) and the same centred windows of up to 101 genes within each chromosome. Each panel uses genes supported by its own reference. A gene with expected count E gets weight 1/(1 + E) to limit the influence of abundant genes. Each window compares weighted count and expectation sums with 0.5 added to both. Smoothing can blur sharp boundaries.

**Use the adjusted expression panel to compare barcodes.** A gain shared across the cohort can look like regional reference bias and fade after adjustment. Check the external comparison and detection curve for shared changes. In dual runs, alleles can influence the fitted reference and segment boundaries used for adjustment.

In the simulation below, chr3 has 25% less RNA across all barcodes with no DNA change. Its median fold goes from 0.74 against the external reference to 1.00 after adjustment. The detection curve also dips on chr3, so a dip alone cannot establish a DNA loss. The planted chr2 gain in half the barcodes goes from 1.49-fold to 1.46-fold.

On chr5, eight barcodes carry copy-neutral loss of heterozygosity. Their RNA stays near baseline. Simulated phase switches break up the purple band in the observed HF panel. After adjustment, the mean major haplotype fraction across those barcodes and bins rises from 0.76 to 0.95, matching the simulated fraction of 0.95.

![Observed and adjusted expression and haplotype fractions](../assets/example-signals.png)

### Zoomed per-region detail (`result.plot_subclonal_region(...)` / `plots/regions/<region_id>_<chrom>.png`)

Zoomed per-region plots are off by default, and can be generated on demand in Python via `result.plot_subclonal_region("<region_id>")` (with `prepared` attached) or written in bulk for all subclonal (clone-varying) regions with `result.save(out, region_plots=True)`, pairing inferred states directly with raw local evidence (shown below for the `chr4` copy-neutral LOH in `G3`):

![Example zoomed subclonal region plot showing CN-LOH](../assets/example-region-detail.png)

1. **Top panel (states):** independent per-barcode Stage-2 CN calls faded by posterior support, with the **pooled clone consensus state** (`2+1`, `1+0`, `2+0`, `1+1`, etc.) overlaid in a high-contrast white pill badge for each clone.
2. **Middle panel (expression):** local smoothed observed expression per barcode across the region and flanking context (completely flat here because CN-LOH leaves total copy number unchanged).
3. **Bottom panel (dual mode — phased HF):** local phased haplotype frequency across the region so you can directly verify allelic shifts and LOH against the called states (sparse 2-cell `B10` smoothly fades to grey).

### `plots/clone_states.png`, `plots/clonal_segments.png`, `plots/subclonal_states*.png`

- **`clone_states.png`:** whole-genome composed clone consensus states (combining `clonal_segments.tsv` and `subclonal_states.tsv`) with conditional support below. Purple diagonal hatching highlights LOH (`minor = 0`, CN ≥ 2) and yellow diamonds mark within-clone barcode disagreements (`conflict_count > 0`).
- **`clonal_segments.png`:** cohort-wide clonal HMM segments showing observed dosage (with reference-free detection check) and callable-site heterozygosity to separate genuine clonal LOH from low-coverage gaps.
- **`subclonal_states.png` and `subclonal_states_regions.png`:** subclonal clone consensus calls on the genome axis (`subclonal_states.png`) and as equal-width tiles for varying intervals (`subclonal_states_regions.png`) so narrow focal events, state labels, support percentages, and coordinates remain legible without overlap.

### `plots/tree.png` — Unrooted clone tree

![Example unrooted F81 clone tree with branch CN events](../assets/example-tree.png)

- **Solid teal circles** (`G1`, `G2`, `G3`, ...) are observed clones, sized by cell count and labelled with their barcode and cell totals. **Open circles** are inferred ancestral branch points (Steiner nodes).
- **Branches** are annotated with expected segment-level CN transitions (`ev`) and the largest-span nuclear separating CN events (mitochondrial contigs excluded; capped at 2 per branch with a `(+N)` overflow badge; pass `show_events=False` or `max_branch_events=...` to `result.plot_tree()` to adjust).
- Sparse barcodes placed onto a deeper branch (`status == "clade"`) are drawn as dashed amber attachments labelled with their `B1..BN` IDs; abstained barcodes are summarised in the footer.

---

## 4. Reading the Main Tables

### `groups.tsv` — Barcode IDs, clone membership, and placement confidence

The **primary** summary highlights groups with barcode replication or allele support. It uses final assignments (`group`), regardless of cell count or `fit_group`. The full fit, group IDs, tree and copy states are unchanged. Replication alone cannot rule out shared expression programmes.

| `group_evidence` | Meaning | `primary` |
| --- | --- | --- |
| `replicated` | At least two assigned barcodes | True |
| `allele_supported_private` | One assigned barcode at a leaf whose only edge is `allele_supported` | True |
| `uncorroborated_private` | Any other singleton, including those without a tree | False |
| `unresolved` | Group 0 | False |

An internal singleton has `internal_private=True`. Its incident edges can distinguish other groups, so none uniquely supports that singleton. The `reporting` section in `summary.json` counts assigned and primary groups, unresolved barcodes, connecting edges and contrasting regions. In Python use `result.groups_table().query("primary")` to select primary assignments.

Selected columns are shown below.

```text
barcode_id  barcode  group  cells  fit_group  status    clade  log_margin  clade_log_margin
B1          BC01         2     45          2  assigned      2      399.02            399.01
B4          BC02         2     40          2  assigned      2      372.71            372.71
B7          BC03         2     35          2  assigned      2      367.63            367.63
B2          BC04         1     45          1  assigned      1      364.62            364.62
B5          BC05         1     38          1  assigned      1      318.87            318.87
B8          BC06         1     32          1  assigned      1      288.53            288.53
B3          BC07         3     45          3  assigned      3      357.26            357.26
B6          BC08         3     38          3  assigned      3      338.64            338.64
B9          BC09         3     32          3  assigned      3      313.70            313.70
B10         BC10         1      2          1  assigned      1       39.81             39.81
```

- `barcode_id`: deterministic short name (`B1..BN`), ranked by `(-cells, barcode)` so `B1` is always the largest barcode and IDs stay identical across reruns on the same prepared cohort. Used on all plot y-axes and tree annotations.
- `barcode`: original lineage barcode string from `cells.tsv`.
- `group`: final clone assignment (`1, 2, ...`, or `0` if the barcode could not be placed into a single clone at `--placement-odds`).
- `status`:
  - `assigned` — placed onto a single clone. When multiple clones were fitted, the best clone must clear `log(placement_odds)` against all remaining clones combined: $s_* - \operatorname{logsumexp}_{c \neq c_*} s_c \ge \log(\text{placement\_odds})$.
  - `clade` — placed on the smallest proper tree bipartition side $A$ containing the credible clones that satisfies both $\Delta_{\text{mass}} = \operatorname{logsumexp}_{c \in A} s_c - \operatorname{logsumexp}_{c \notin A} s_c \ge \log(\text{placement\_odds})$ and $\Delta_{\text{BF}} = \log \operatorname{BF}(A : A^c) \ge \log(\text{placement\_odds})$ (`clade_log_margin` records their minimum, unifying the leaf and clade rule). Inspect `clade` for its members (e.g. `1,3`); `group` is `0`.
  - `abstained` — no containing bipartition side qualifies (`group` is `0`; `clade` retains the pairwise credible set and `clade_log_margin` reports the fallback margin of the smallest containing side).
- `fit_group`: clone in the fitted partition before leave-one-out placement (diagnostic only; use `group` and `status` for downstream genotype–phenotype analysis).
- `log_margin`: leave-one-out pairwise log score gap between the best clone and runner-up ($s_* - s_{(2)}$); `clade_log_margin` records the unified $\min(\Delta_{\text{mass}}, \Delta_{\text{BF}})$ placement margin.

### `clone_states.tsv` — Primary composed clone copy-number table

The main biological output combining cohort-shared clonal background (`clonal_segments.tsv`) and subclonal clone differences (`subclonal_states.tsv`) on an exact 0-based half-open genomic partition:

```text
group  region_id  chromosome     start        end  members  state  conditional_support  independent_phase_allele_support    call_source
    1       R001        chr1   1999999  117591799        4    2+1                 1.00  allele_supported  clonal_external
    1       R004        chr2   1999999  239234070        4    2+1                 1.00  allele_supported  subclonal
    1       R005        chr3   1999999  195339130        4    1+0                 1.00  allele_supported  subclonal
    1       R006        chr4   1999999  187259364        4    1+1                 1.00  baseline          subclonal
    3       R006        chr4   1999999  187259364        3    2+0                 1.00  allele_supported  subclonal
```

Key columns:
- `state` & `conditional_support`: consensus CN state and posterior support for `group` in `region_id` (blank when `call_source == "unassessed"`).
- `call_source`: provenance of the call — `subclonal` (varies across clones, scored with Stage-2 marginalised evidence), `clonal_hmm` (ancestrally supported clonal HMM fill), `clonal_external` / `clonal_cohort`, or `unassessed` (uncovered gaps or uncorroborated clonal candidates, which still preserve `clonal_background` and `clonal_support` for inspection).
- `conflict_count` & `conflicting_barcodes`: whether any barcode inside the clone disagrees with the clone consensus in that segment.
- `independent_phase_allele_log_bf` & `independent_phase_allele_support` (dual mode): whether the allele channel independently corroborates the call (`allele_supported`, `rna_only`, `allele_opposed`, `balanced_state`, `baseline`, `haploid_region`, `unassessed`). `allele_supported` additionally requires the leave-one-island-out minimum allele log-BF to remain strictly positive (`> 1e-6`), preventing a single cis-ASE gene island from conferring `allele_supported` status.
- `raw_loh_mass`, `loh_conflict`, `loh_conditioned`: clonal-LOH diagnostics (clonal-LOH ladder conditioning is opt-in via `compose_clone_states(..., enforce_clonal_loh=True)`).

### `clonal_segments.tsv` — Cohort-shared clonal HMM segments

Cohort-level clonal copy-number segmentation (automatically run for both self-reference and external-reference cohorts at supported baseline ploidies: `2N`/`3N` dual, and `2N` or opt-in `3N` counts):

- `obs_dosage` and `obs_dosage_ref_free` (NB-inverted detection dosage), `ref_free_state`, `log_bf_cna_vs_ref_offset`, and `ref_dependent_call` expose whether a clonal call depends on an external reference or can be explained by a shared regional reference offset.
- `n_callable_sites`, `n_callable_genes`, `callable_het_rate`, and `allelic_status` (`resolved` vs `unresolved`) use pre-filter `measured_alleles` coverage to separate genuine clonal LOH from missing SNP coverage.
- In counts-only mode, `3N` is **never** auto-inferred without alleles — it runs only when you explicitly pass `--baseline-ploidy 3` (or `TotalCNModel3States(baseline_ploidy=3)` / `ClonalHMMOptions(baseline_ploidy=3.0)`), uses a 3-state `2/3/4` ladder (`loss`/`neutral`/`gain`), and stamps an explicit caveat noting that absolute ploidy and CN-LOH are unverified without allele evidence.
- `n_barcodes_informative`, `n_barcodes_supporting`, `n_barcodes_conflicting`, `ancestral_log_bf`, `corroboration_status` (`supported`, `rejected`, `unassessed`), and `ancestral_supported` test whether the pooled clonal segment is corroborated across barcodes rather than driven by a subclonal subset.

### `subclonal_states.tsv` — Subclonal (clone-varying) segments only

On dual trees with shared phase enabled, `call_clone_states()` uses shared
homolog orientation on whole autosomal segments included in grouping. It
holds the fitted topology and branch reset rates fixed and updates the
state probabilities using the active RNA reference and final leaf assignments.
A reassigned barcode contributes to its destination. Clade-only and abstained
barcodes contribute no observation likelihood, including in the ASE outlier
component. An empty fitted node stays in the tree but has no output rows.
The same state estimates feed pooled plots and composition. Sex chromosomes,
excluded segments, custom likelihood grids and pieces rescored after a
clonal breakpoint cuts a segment use the independent barcode likelihoods.

With self-reference, a segment needs at least two assigned clones and a
lower bound of 0.5 on the probability that their states differ. BarcodeCNV
uses the final clone probabilities, after barcode placement. Two clones
with 95% and 10% support for the same state give at least 85% support for
a difference. A small change in which state wins can leave much less
support. Segments excluded from grouping remain ineligible.

The same rule selects regions in `subclonal_states.tsv` and identifies
subclonal regions for composition. An external reference also permits
calls on regions below the threshold. A blank self-reference call means
unassessed. During composition the clonal HMM can supply a supported
background call there.

Two diagnostics deliberately ask narrower questions.

- `independent_phase_allele_log_bf` compares the reported state with baseline using only the
  assigned clone's allele observations, integrating phase separately for each
  barcode. `independent_phase_allele_support` also checks robustness to omitting an evidence
  unit. A high tree posterior can coexist with `rna_only` or `allele_opposed`
  when the clone's own alleles give weak or contrary evidence. This diagnostic
  reuses the reads and is not an independent validation dataset.
- Member and conflict scores compare each barcode with its peers using
  per-barcode likelihoods. `log_lr_against_clone` uses the reported clone
  state. The conflict flag tests whether giving the barcode a separate state
  improves the peer comparison. It does not change the assignment.

The variation bound uses all state probabilities, so a region can qualify even when the most probable state is the same in every clone. The `contrast` column is repeated across the region's clone rows. Missing calls are ignored.

- `primary_contrast` means at least two primary groups have different called states.
- `private_only` means at least one primary call exists and the difference disappears when uncorroborated singletons are excluded.
- `insufficient_primary` means no primary group has a call.
- `no_state_difference` means there is a primary call and all called states agree.

Use `result.subclonal_states_table().query("contrast == 'primary_contrast'")` to inspect all clone rows at these regions. Count distinct `region_id` values. Several intervals can belong to one event. Check `independent_phase_allele_support` and `conflict_count` for the individual calls.

### `region_genes.tsv` — Region-to-gene lookup table

One row per `(region_id, gene)` overlap (avoiding repeating gene lists across every clone or barcode row), automatically annotated with Ensembl IDs, gene symbols (`gene_name`), biotypes (`gene_biotype`), strand, overlap fraction, and whether the gene was measured in the expression matrix (`in_expression`).

- Join to `clone_states.tsv` on `region_id` (covers composed sub-intervals such as `R009.1` / `R009.2` as well as unsplit regions like `R002`).
- Join to `subclonal_states.tsv` or `informativeness.tsv` using `segment_region_id` (the base Stage-2 region ID, e.g. `R009`, `R002`).

```python
import pandas as pd

genes = pd.read_csv("results/region_genes.tsv", sep="\t")
states = pd.read_csv("results/clone_states.tsv", sep="\t")

# Check CN state of MYC across all clones
genes.query("gene_name == 'MYC'").merge(states, on="region_id")[
    ["gene_name", "group", "region_id", "state", "conditional_support", "call_source"]
]
```

### `tree_edges.tsv` — Clone phylogeny

`connects_primary` is true when each side of the edge contains a primary group. This preserves paths through latent nodes and internal singletons. All edges remain available in `result.tree_edges_table()`. Selected columns are shown below.

```text
parent  child  parent_is_observed  child_is_observed  expected_events  reset_probability  n_diff_segments  n_supported_segments  n_rna_only_segments  n_opposed_segments  allele_log_bf  allele_support
     4      2               False               True             1.13             0.0278                1                     1                    0                   0          18.88  allele_supported
     4      3               False               True             1.08             0.0270                1                     1                    0                   0         982.25  allele_supported
     1      4                True              False             1.08             0.0270                1                     1                    0                   0         925.00  allele_supported
```

Each row is an edge in the inferred unrooted clone tree (also accessible in Python via `result.tree_edges_table()`). Nodes with `*_is_observed == False` are unobserved ancestral branch points; `expected_events` gives expected segment-level CN transitions along that branch. In dual mode, `n_diff_segments`, `n_supported_segments`, `n_rna_only_segments`, `n_opposed_segments`, `allele_log_bf`, and `allele_support` (`allele_supported`, `rna_only`, `allele_opposed`, or `counts_only`) report whether the split is corroborated by allele evidence over differing nuclear segments (also summarised in `summary.json["metadata"]["cohort_diagnostics"]["edge_concordance"]`). An edge is only marked `allele_opposed` when `allele_log_bf <= -2.0` with zero supporting segments (`n_supported_segments == 0`).

If a dual-mode cohort triggers `rna_only_warning` (e.g. cell-type heterogeneity across barcodes) and you explicitly want an allele-corroborated partition, call the opt-in `result.collapse_unsupported_edges(min_allele_log_bf=2.0)` (or `drop_statuses=("allele_opposed",)` to keep `rna_only` balanced/focal splits whilst dropping actively allele-opposed edges). This iteratively contracts unsupported edges, refits F81 branch lengths and leave-one-out placements, and records contraction provenance in `metadata["edge_collapse"]`.

### `informativeness.tsv` — Per-barcode, per-segment power & posteriors

One row per `(barcode, segment)` with `barcode_id`, `group`, `cells`, Stage-2 `informativeness` (0–1 power to distinguish CN states), `likelihood_state`, `likelihood_support`, `log_bf_best_vs_next`, `posterior_state`, and `posterior_support`. Useful for filtering low-power barcodes or segments programmatically.

> **Why `informativeness.tsv` / `calls_genome_unpooled.png` can differ from `member_evidence.tsv`:** Both use each barcode's **own** regional observations to call its state (neither assumes the barcode shares its clone's copy number), but they treat the shared regional reference offset $\mu_{\text{ref},r}$ differently:
> - `informativeness.tsv` and the unpooled plots (`calls_genome_unpooled.png`, top panel of `plot_region_detail()`) integrate each barcode over the **full unconditioned reference-offset prior** — standalone per-barcode evidence with zero cohort calibration.
> - `member_evidence.tsv` (`individual_state`, `individual_support`, and `log_lr_against_clone` from `result.call_clone_states()`) estimates the regional reference offset $\mu_{\text{ref},r}$ strictly from the **other clones** (leave-one-clone-out, holding out the barcode's entire clone) and evaluates the barcode's own likelihood at that calibrated regional offset (reverting to the full prior only for unassigned barcodes or single-clone partitions). On segments with a shifted cohort baseline (e.g. a majority-gained region under self-reference), the two posteriors can therefore legitimately disagree: the unpooled posterior reflects standalone uncalibrated evidence, whereas `member_evidence.tsv` reflects the cohort-calibrated regional baseline.

### `summary.json` — Run audit and output manifest

Records the run kind (`counts` / `dual`), resolved reference mode (`external`, `self_input`, `self`, or `self_fallback`), external vs self-reference dispersions, Stage-1 and Layer-1 depth-outlier probabilities, the phase model, tree concordance diagnostics (`metadata["resolved"]` and `metadata["cohort_diagnostics"]`), and the status of exported tables, plots and snapshots.

`files` lists all files in the inference directory at export time, including individual snapshot files and regional plots. Paths are relative to that directory. Check the matching table key (for example, `subclonal_states`) for its path or the reason it was skipped. When plots are enabled, `plotting.figures` records which figures were available and where to find them. With `--no-plots`, the whole `plotting` entry is marked as skipped.

In Python, `result.fitted_options` holds the settings used for grouping, including the resolved regulatory ASE probability. The summary records these under `metadata.method_options`. For runs through `infer()`, `metadata.options` records the original inference request, where automatic choices can still be unset.

The top-level `diagnostics` entry reports the number of chromosomes with fitted RNA drift and the number of segments scored with shared phase, where available. Its `path` points to the full data. For a snapshot, use `bc.load_result("results").metadata` to access `drift_posterior` and `shared_phase`. When peer refinement accepts a split, `drift_floors` records the adjusted base scales by chromosome in barcode order. With `--no-snapshot` or `snapshot=False`, the same keys are in `diagnostics.json`. If neither model produced diagnostics, the status is `unavailable` and no extra file is written.

---

## 5. Customising Clonal Profiling & Gene Tables in Python

`bc.infer(..., out="results")` runs `infer_clonal_profile()` and `compose_clone_states()` automatically whenever baseline ploidy is supported (`2N`/`3N` dual, `2N` counts). In Python you can also inspect or customise them directly:

```python
# Inspect auto-computed clonal & composed results
clonal = result.clonal_profile
composed = result.composed_clone_states

# Or re-run clonal HMM explicitly (e.g. pure reference-free even when an external ref was attached)
clonal_rf = bc.infer_clonal_profile(result, reference="none")
clonal_rf.events()

# Re-compose with opt-in clonal-LOH ladder conditioning
composed_loh = bc.compose_clone_states(
    result.call_clone_states(),
    clonal_profile=clonal_rf,
    enforce_clonal_loh=True,
)
composed_loh.save("results/composed_loh")  # Reloadable via bc.load_result(...)

# Look up gene-level CN states across clones
genes = bc.load_resources("/path/to/resources/hg38/config.json").genes
clone_genes = result.call_clone_states().gene_table(genes)
clone_genes.loc[clone_genes.gene_name == "MYC"]
```

Under self-reference (`anchor_subclonal_to_clonal=True`, enabled by default), self-reference fractions are de-biased on non-baseline clonal segments that pass `ancestral_supported` (or have a strict majority of supporting barcodes with dosage closer in log-space to `expected_fold` than to `1.0`), resolving subclonal changes atop clonal backgrounds (such as `2+1 -> 1+1`) whilst keeping unassessed clonal fills strictly gated on `ancestral_supported=True`.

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

In counts-only mode, if you already know your cohort is near-triploid (`3N`), passing `--baseline-ploidy 3` (or `model=bc.TotalCNModel3States(baseline_ploidy=3)`) also enables opt-in `3N` clonal HMM segmentation and composition on a 3-state `2/3/4` ladder (`loss`/`neutral`/`gain`), with caveats reminding readers that absolute ploidy and CN-LOH cannot be verified without allele data. Counts-only mode never auto-infers `3N` when `--baseline-ploidy` is omitted.

---

## 7. Other Flags You May Want to Tune

Most runs work out of the box with defaults. Beyond `--model` and `--baseline-ploidy`, the main flags are:

| Flag                                        | Default                                      | When to change it |
|---------------------------------------------|----------------------------------------------|-------------------|
| `--reference-mode {auto,external,self}`     | `auto`                                       | `auto` checks external-reference dispersion before Stage 1 and falls back to cohort self-reference on severe mismatch. Force `self` for relative subclonal grouping or `external` to retain clonal calls against an external reference. |
| `--depth-outlier-probability`               | `auto` (`0.30` self Stage 1; `0.05` ext/L1)  | Controls the CN-independent depth outlier weight. Setting an explicit value overrides both Stage 1 and Layer 1 (e.g. `0.5` when forcing a mismatched external reference). |
| `--focal-candidates` | 32 for allele discovery, 0 otherwise | Set the multiscale proposal budget for both passes. Zero disables extra proposals. |
| `--no-shared-phase`                         | off (shared phase on)                        | Disable clone-shared phase scoring and placement after tree fitting. Discovery and tree search use prepared phase throughout. |
| `--placement-odds`                          | `10.0`                                       | Raise (e.g. `50`) for stricter single-clone placement (more barcodes placed on clades or abstained); lower cautiously if inspecting borderline small barcodes. |
| `--grouping-structure {tree,flat}`          | `tree`                                       | `tree` models evolutionary branching and enables clade placement; `flat` treats clones as unrelated groups. |
| `--boundary-penalty`                        | `5.0`                                        | Raise (e.g. `8–10`) for fewer, coarser breakpoints; lower slightly if a real focal event is missed. |
| `--centromere-policy {include,mask,split}`  | `include`                                    | `mask` skips centromeric markers while letting events span the centromere; `split` fits p and q arms independently. |
| `--sex {auto,male,female}`                  | `auto`                                       | Controls donor sex karyotype handling for chrX PAR/XCI and chrY. |
| `--no-plots` / `--region-plots` | standard plots on, region plots off | Skip all inference figures or add one PNG/PDF pair per varying region. Choose one. Python equivalents are `plots=False` and `region_plots=True`. |
| `--gene-states` | off | Write `clone_gene_states.tsv` using composed clone calls. |
| `--save-segmentation` / `--no-snapshot`     | off / snapshots on                           | Pass `--save-segmentation` to also write raw Stage-1 breakpoint/event/posterior tables under `segmentation/`; pass `--no-snapshot` to omit `snapshot/`. |
| `--search-threads` / `--likelihood-threads` | `8` / `8`                                    | Match to your allocated CPU cores. |

---

## Next

- [Assigning Unbarcoded Cells](cell-assignment.md) — transfer your established clones to cells in the same sample that lacked a detected lineage barcode.
- [How BarcodeCNV Works](../methods/statistical-model.md) — full mathematical and algorithmic documentation.
