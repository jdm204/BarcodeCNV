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

### Dual evidence (expression + BAM alleles)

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

# Expression-only ridge logistic classifier with uniform clone priors (recommended starting point)
options = bc.CellAssignmentOptions(
    method="logistic",
    channel="expression",
    pooling="barcode",
    prior="uniform",
    discriminant_l2=0.01,
)
design = bc.prepare_cell_assignment(grouping, options=options)
assigner = design.fit()

# Select only unbarcoded / out-of-sample target cells
source_cells = set(design.observations.cell_ids)
target_cells = [c for c in cell_evidence.cell_ids if c not in source_cells]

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
- `group`: accepted clone assignment (or `0` when selective assignment abstains).
- `margin`: score gap between `preference` and `runner_up`.
- `reason`: why the call was made (e.g. `maximum_score`, `accepted`, `below_threshold`, `ood_expression`, `ood_allele`, `ood_joint`).

---

## 3. Selective Assignment with Held-Out Calibration

Calibrate with the fitted assigner and a table of labelled out-of-fold predictions. The example holds out every cell of one lineage barcode at a time. Clone labels, segments, and phase stay fixed across folds, so this tests cell transfer conditional on the source grouping. A clone represented by only one barcode must stay in training and cannot supply its own held-out validation.

```python
import pandas as pd

labels = pd.DataFrame(
    {"true_group": design.groups, "barcode": design.barcodes},
    index=pd.Index(design.observations.cell_ids, name="cell_id"),
)
labels = labels.loc[labels.true_group > 0]
folds = []
for barcode, held_out in labels.groupby("barcode"):
    training = labels.loc[labels.barcode != barcode]
    if training.true_group.nunique() < len(assigner.clones):
        continue
    fold_model = design.fit(training_cells=training.index.tolist())
    observations = design.observations.subset(held_out.index.tolist())
    scores = fold_model.predict(observations, decision="maximum_score").table()
    folds.append(scores.join(held_out, on="cell_id"))

if not folds:
    raise ValueError(
        "Barcode-held-out calibration needs a clone with multiple barcodes."
    )
held_out_predictions = pd.concat(folds, ignore_index=True)
calibration = bc.calibrate_cell_assignment(assigner, held_out_predictions)
assigned = assigner.predict(
    cell_evidence,
    cells=target_cells,
    calibration=calibration,
    out="cell-assignment-selective",
)
```

The default policy chooses a margin threshold per preferred clone from informative held-out predictions (at most 5% empirical error, at least 20 accepted cells and at least two correctly represented barcodes). A clone without a qualifying threshold cannot receive selective assignments. With `ood_mode="auto"`, calibration also estimates upper 95th-percentile cutoffs for the available expression and allele goodness-of-fit diagnostics when coverage suffices. A target cell needs complete required features, a sufficient margin and a pass on each applicable fit check. Inspect `reason` to distinguish low margin from poor absolute fit.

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
