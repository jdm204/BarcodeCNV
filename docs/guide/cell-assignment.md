# Assigning Unbarcoded Cells to Clones

Static lineage barcoding often captures only a subset of cells in an scRNA-seq library. Once you have an established clone grouping from barcoded cells, BarcodeCNV can transfer those clone labels to additional **unbarcoded cells from the same donor and assay**.

- The original clone definitions, clone IDs, and barcoded memberships are never altered.
- Assignment assumes the established clones are exhaustive: it scores each new cell against the known clones rather than discovering new clones.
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

### Dual evidence (expression + BAM alleles)

Point `--outs` (or `--matrix` + `--bam`) at the **full BAM** containing the unbarcoded cells, and optionally pass `--phased-vcf` from your donor preprocessing:

```sh
barcodecnv collect-cells \
  --evidence dual \
  --outs /path/to/cellranger/outs \
  --phased-vcf prepared_dual/checkpoints/phasing/phased.vcf.gz \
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

Load your finished clone grouping and fit an assigner from the barcoded cells (excluding any group `0` abstained barcodes):

```python
import barcodecnv as bc

grouping = bc.load_result("results")

# Expression-only ridge logistic classifier with uniform clone priors (recommended starting point)
options = bc.CellAssignmentOptions(
    method="logistic",
    channel="expression",
    pooling="barcode",
    prior="uniform",
    discriminant_l2=0.01,
)
assigner = grouping.fit_cell_assigner(options=options)

# Select only unbarcoded / out-of-sample target cells
training_cells = set(assigner.training_cells)
target_cells = [c for c in cell_evidence.cell_ids if c not in training_cells]

# Assign every target cell by highest score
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
- `group`: accepted clone assignment (or `0` when using a selective cutoff that rejects low-margin cells).
- `margin`: score gap between `preference` and `runner_up`.
- `reason`: why the call was made (e.g. `maximum_score`, `threshold_passed`, `below_threshold`, `no_information_tie`).

---

## 3. Selective Assignment with Held-Out Calibration

If you prefer to **abstain** on ambiguous cells rather than forcing every cell into a clone, calibrate a margin threshold via held-out cross-validation on the barcoded cells first:

```python
calibration = bc.calibrate_cell_assignment(grouping, options=options)
assigned = assigner.predict(
    cell_evidence,
    cells=target_cells,
    calibration=calibration,
    out="cell-assignment-selective",
)
```

---

## 4. `CellAssignmentOptions` Choices

| Option            | Choices                                                | Notes                                                                                   |
|-------------------|--------------------------------------------------------|-----------------------------------------------------------------------------------------|
| `method`          | `"logistic"`, `"centroid"`, `"predictive"` *(default)* | Ridge multinomial classifier, regional centroid, or NB/beta-binomial predictive scores. |
| `channel`         | `"expression"`, `"allele"`, `"joint"` *(default)*      | Which signals contribute. Expression-only needs no BAM collection on targets.           |
| `pooling`         | `"barcode"` *(default)*, `"cell"`                      | Equal weight per lineage barcode vs weight by cell count within each clone.             |
| `prior`           | `"uniform"` *(default)*, `"cell_frequency"`            | Equal clone priors vs clone proportions among training cells.                           |
| `discriminant_l2` | `0.01` *(default)*                                     | L2 regularization strength for `method="logistic"`.                                     |

You can also attach assignments directly onto an `AnnData` object via `assigned.to_anndata(adata)` (returns a copy or writes cleanly into `.obs` without mutating the original unless requested).
