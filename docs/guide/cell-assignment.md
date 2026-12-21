# Assigning Unbarcoded Cells to Clones

Static lineage barcoding often captures only a subset of cells in an scRNA-seq library. Once you have an established clone grouping from barcoded cells, BarcodeCNV can transfer those clone labels to additional **unbarcoded cells from the same donor and assay**.

- The original clone definitions, clone IDs, and barcoded memberships are never altered.
- The assigner scores the established clones. A calibrated policy can abstain when a cell fits them poorly.
- Cells already used to train the assigner are rejected at prediction time so in-sample cells aren't confused with out-of-sample predictions.

---

## 1. Step 1: Collect Per-Cell Evidence (`collect-cells`)

Gather unpooled counts (and optionally BAM alleles) for all cells you want to assign. Lineage labels are not needed.

### Expression-only (fast — no BAM needed)

In Python:

```python
import barcodecnv as bc

expression = bc.from_10x("/path/to/filtered_feature_bc_matrix.h5")
cell_evidence = bc.collect_cell_evidence(expression, out="cell-evidence")
```

Or via CLI:

```sh
barcodecnv collect-cells \
  --evidence counts \
  --matrix /path/to/filtered_feature_bc_matrix.h5 \
  --out cell-evidence
```

*(For Scanpy inputs, replace `--matrix` with `--anndata sample.h5ad --layer counts --library-size-key total_counts`. To restrict to an exact list of cell IDs, pass `--cells target_cells.txt`, one cell ID per line with no header.)*

For mouse, match the assembly of the barcoded training data. Add `--genome mm10` or `--genome mm39` to `collect-cells`. In Python, for example, use `bc.collect_cell_evidence(expression, genome="mm39", out="cell-evidence")`.

### Dual evidence (human hg38 only)

Point `--outs` (or `--matrix` + `--bam`) at the **full BAM** containing the unbarcoded cells, and optionally pass `--phased-vcf` from your donor preprocessing:

```sh
barcodecnv collect-cells \
  --evidence dual \
  --outs /path/to/cellranger/outs \
  --phased-vcf prepared_dual/checkpoints/combined-phasing/phased.vcf.gz \
  --threads 8 \
  --out cell-evidence-dual
```

`collect-cells` writes `cell_evidence.h5`, `cell_qc.tsv`, and `collection.json`, and supports `--resume` if interrupted. Reload saved evidence later with:

```python
from barcodecnv.cells.cell_evidence import PreparedCellEvidence

cell_evidence = PreparedCellEvidence.load("cell-evidence")
```

---

## 2. Step 2: Fit an Assigner and Predict Clones

Load your finished clone grouping with its prepared evidence attached (`prepare_cell_assignment` requires `prepared`) and fit an assigner from the barcoded cells (excluding any group `0` abstained barcodes):

```python
import barcodecnv as bc

prepared = bc.load_prepared("prepared_dual")
grouping = bc.load_result("results", prepared=prepared)

# Defaults: barcode-balanced ridge multinomial logistic regression (`method="logistic"`)
# with `channel="auto"` (uses "joint" when source alleles + phase exist, else "expression")
design = bc.prepare_cell_assignment(grouping)
assigner = design.fit()

# Select only unbarcoded / out-of-sample target cells
source_cells = set(design.observations.cell_ids)
target_cells = [c for c in cell_evidence.cell_ids if c not in source_cells]

# Exploratory maximum-score assignment (accepts every target cell)
assigned = assigner.predict(
    cell_evidence,
    cells=target_cells,
    decision="maximum_score",
    out="cell-assignment",
)

assignments = assigned.table()
scores = assigned.scores_table()
```

### Example `assigned.table()` output

```text
           cell_id  preference  runner_up  group  margin  reason         informative  expression_counts  expression_features
UNBARCODED_G1_01-1           1          3      1    5.57  maximum_score         True              11870                   96
UNBARCODED_G1_02-1           1          3      1    5.99  maximum_score         True              11952                   96
UNBARCODED_G1_03-1           1          2      1    7.66  maximum_score         True              11841                   96
UNBARCODED_G2_01-1           2          3      2    6.19  maximum_score         True              11987                   96
```

- `preference` / `runner_up`: top-scoring and second-best clone IDs.
- `group`: accepted clone assignment (or `0` when selective assignment abstains).
- `margin`: score gap between `preference` and `runner_up`.
- `reason`: why the call was made (e.g. `maximum_score`, `accepted`, `below_threshold`, `ood_expression`, `ood_allele`, `ood_joint`).

---

## 3. Selective Assignment with Held-Out Calibration

Calibrate selective margin thresholds and out-of-distribution (OOD) goodness-of-fit gates using barcode-held-out cross-validation (`design.calibrate()`, or one-shot `grouping.assign_cells(..., calibrate=True)`). Every cell of a held-out lineage barcode is withheld together while clone labels, segments, and phase remain fixed; any clone represented by only a single barcode stays in training across folds.

```python
# One-step calibrated selective assignment:
assigned = grouping.assign_cells(
    cell_evidence,
    cells=target_cells,
    calibrate=True,
    max_error=0.05,
    min_cells=20,
    min_barcodes=2,
    out="cell-assignment-selective",
)
```

Or via the CLI (`barcodecnv assign-cells` automatically discovers `preprocessing/prepared.h5` from a `barcodecnv run` directory, excludes barcoded training cells from targets, and runs calibrated selective assignment by default):

```sh
barcodecnv assign-cells \
  --results results/ \
  --cell-evidence cell-evidence/ \
  --out cell-assignment-selective

# Exploratory maximum-score assignment and optional .h5ad annotation:
barcodecnv assign-cells \
  --results results/inference \
  --prepared prepared_counts/prepared.h5 \
  --cell-evidence cell-evidence/ \
  --decision maximum_score \
  --anndata-in sample.h5ad \
  --anndata-out sample_assigned.h5ad \
  --out cell-assignment-max
```

Or run `design.calibrate()` separately when you want to inspect the calibration policy or reuse it across target cohorts:

```python
calibration = design.calibrate(
    max_error=0.05,
    min_cells=20,
    min_barcodes=2,
    n_folds=10,  # pass n_folds=None for exact leave-one-barcode-out CV
)
assigned = assigner.predict(
    cell_evidence,
    cells=target_cells,
    calibration=calibration,
    out="cell-assignment-selective",
)
```

To inspect out-of-fold predictions directly or sweep multiple `max_error` cutoffs without refitting, call `oof = design.out_of_fold_predictions(n_folds=10)` and pass `oof` to `bc.calibrate_cell_assignment(assigner, oof, ...)`.

The default policy chooses a margin threshold per preferred clone from informative held-out predictions (at most 5% empirical error, at least 20 accepted cells and at least two correctly represented barcodes). A clone without a qualifying threshold cannot receive selective assignments. With `ood_mode="auto"`, calibration also estimates upper 95th-percentile cutoffs for the available expression and allele goodness-of-fit diagnostics when coverage suffices. A target cell needs complete required features, a sufficient margin and a pass on each applicable fit check. Inspect `reason` to distinguish low margin from poor absolute fit.

---

## 4. `CellAssignmentOptions` Choices

For dual clone trees, each regional feature uses its own local haplotype orientation.
The deepest eligible source SNP in the bin anchors the orientation. BarcodeCNV
combines genetic-map and available physical phase information along the intervening
SNPs. It flips confidently opposite SNPs and excludes uncertain ones. Explicit
per-SNP phase takes precedence when supplied. The same variant identities and
orientations apply to training and target cells, regardless of target phasing.

The classifier learns a separate coefficient for each bin. Its sign need not
match the sign in a neighbouring bin. Channel availability does not establish
predictive benefit. Compare expression and joint scores on the same held-out
barcodes when choosing a channel.

| Option            | Choices                                                            | Notes                                                                                                       |
|-------------------|--------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------|
| `method`          | `"logistic"` *(default)*                                           | Barcode-balanced ridge multinomial logistic classifier on 5 Mb regional log-CPM and allele features.        |
| `channel`         | `"auto"` *(default)*, `"expression"`, `"allele"`, `"joint"`        | `"auto"` uses `"joint"` when source alleles + shared phase and compatible target alleles exist, else `"expression"`. |
| `phase_confidence` | `0.9` (default) | Minimum probability of the chosen SNP orientation within a bin. |
| `pooling`         | `"barcode"` *(default)*, `"cell"`                                  | Equal weight per lineage barcode vs weight by cell count within each clone.                                 |
| `prior`           | `"uniform"` *(default)*, `"cell_frequency"`                        | Equal clone priors vs clone proportions among training cells.                                               |
| `discriminant_l2` | `0.01` *(default)*                                                 | L2 regularization strength for the ridge multinomial classifier.                                            |

You can also attach assignments directly onto an `AnnData` object via `assigned.to_anndata(adata)` (returns a copy or writes cleanly into `.obs` without mutating the original unless requested).
