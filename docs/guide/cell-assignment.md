# Assigning unbarcoded cells to clones

Use raw RNA counts to transfer established clone labels to additional cells from the same donor and assay. The original grouping can come from counts or dual inference. Assignment uses regional expression alone and leaves the grouping unchanged.

## Assign cells from a matrix

Supply the output directory of `barcodecnv run` and the expression matrix for the full sample. The CLI finds the prepared bundle and inference results inside the run directory.

```sh
barcodecnv assign-cells \
  --results results/ \
  --matrix filtered_feature_bc_matrix.h5 \
  --out cell-assignment
```

You can also pass a 10x matrix directory to `--matrix` or a Cell Ranger output directory to `--outs`. Use the same genome assembly and gene identifiers as the training data. Raw matrices may lack assembly metadata.

By default, assignment skips cells used to train the classifier. Cells from barcodes in group `0` remain eligible. To select targets and set their order, pass `--cells targets.txt` with one exact cell ID per line and no header. Explicitly requesting a training cell raises an error.

For a standalone inference directory, supply its matching prepared bundle. To annotate an AnnData file, use the same file as the count source and write the annotated copy to a new path.

```sh
barcodecnv assign-cells \
  --results results/inference \
  --prepared results/preprocessing/prepared.h5 \
  --anndata sample.h5ad --layer counts --library-size-key total_counts \
  --anndata-out sample_assigned.h5ad \
  --out cell-assignment-annotated
```

Omit `--layer counts` if `X` holds raw counts. If you filtered genes, use `--library-size-key` with the same [library-depth convention as preparation](inputs-and-preprocessing.md#chromosomes-and-library-depth). The assignment model removes visible mitochondrial and other nonprimary counts using the training annotation. The annotated copy records clone labels and label sources in `.obs`, scores and relative weights in `.obsm`, and assignment settings in `.uns`.

## Python

```python
import barcodecnv as bc

prepared = bc.load_prepared("results/preprocessing/prepared.h5")
grouping = bc.load_result("results/inference", prepared=prepared)
expression = bc.from_10x("filtered_feature_bc_matrix.h5")
assigned = grouping.assign_cells(expression, calibrate=True, out="cell-assignment")
assignments = assigned.table()
scores = assigned.scores_table()
```

For AnnData, use `bc.from_anndata(adata, layer="counts", library_size_key="total_counts")` and `assigned.to_anndata(adata)`. For another prepared bundle, use `target_prepared.to_expression()` to preserve primary library sizes, assembly and paralog-collapse metadata.

## Interpret the calls

The CLI runs selective calibration by default. In Python, pass `calibrate=True` or supply a fitted calibration policy. Without a policy, selective prediction reports scores and abstains. Use `--decision maximum_score` or `decision="maximum_score"` for an exploratory label on every target, including ties and cells with no informative counts.

Read `assignments.tsv` or reload the full result with `bc.CellAssignmentResult.load("cell-assignment")`.

| Column | Meaning |
|---|---|
| `group` | Accepted clone ID, or `0` for abstention |
| `preference`, `runner_up` | Leading and second-ranked clones when informative |
| `margin` | Score gap between the two leading clones |
| `reason` | Decision or reason for abstention, such as `below_threshold`, `incomplete_features` or `ood_expression` |

Score weights describe relative preference. They are uncalibrated. The classifier can only choose among known clones, so a high score alone cannot establish that a cell belongs to one of them.

## Check performance on held-out barcodes

The classifier learns from expression in selected segments split at 5 Mb boundaries. By default, each clone receives equal weight and each lineage barcode contributes equally within its clone. Use `bc.CellAssignmentOptions` to change pooling, the clone prior, the minimum genes per bin or the ridge penalty.

```python
design = bc.prepare_cell_assignment(grouping)
held_out = design.out_of_fold_predictions(n_folds=10, seed=0)
model = design.fit()
policy = bc.calibrate_cell_assignment(model, held_out, max_error=0.05)
training = set(model.training_cells)
target_cells = [cell for cell in expression.cells if cell not in training]
assigned = model.predict(expression, cells=target_cells, calibration=policy)
```

Here `target_cells` must contain only out-of-sample IDs. All cells of each held-out barcode stay together. Clones represented by a single barcode remain in training. The discovered regions and clone labels stay fixed throughout cross-validation. Use `n_folds=None` or `--n-folds 0` to hold out one barcode at a time.

For each preferred clone, the default policy seeks at most 5% empirical error among accepted held-out cells, with at least 20 accepted cells and two correctly represented barcodes. Clones without a qualifying threshold receive no selective calls. The default fit checks also reject unusual expression profiles using the 95th percentiles of held-out deviance and chi-square diagnostics when enough observations exist. These estimates describe transfer within the source cohort. They do not guarantee performance on unseen clones or other donors.
