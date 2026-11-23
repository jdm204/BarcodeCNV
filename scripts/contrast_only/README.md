# Contrast-only lineage grouping prototype

These benchmark scripts use saved whole-genome joint-cut intervals. The production API and defaults are unchanged. A regional difference separates the barcodes confidently assigned to opposite sides. Shared states contribute no merge score. The grouping step finds the minimum number of colors compatible with those constraints and checks each barcode's feasible placements relative to a clique of mutually distinct anchors. A group of 0 denotes an unresolved assignment. Individual placement choices can be mutually dependent. A time-limited search reports its certification status.

## Reproduce the comparison

From the repository root, using the archived input directories under `benchmarks/results` and the environment with the project dependencies installed, run the following commands. The two seeds repartition the same observed cells. The second fit measures sensitivity to that choice.

```bash
output=benchmarks/results/contrast-only-20261119
for dataset in rbl1-dual rbl1-counts watermelon-dual; do
    .venv/bin/python scripts/contrast_only/run.py "$dataset" --permutations 999 --seed 41001 --out "$output/replicated/$dataset"
    .venv/bin/python scripts/contrast_only/run.py "$dataset" --permutations 999 --seed 41002 --out "$output/second-split/$dataset"
    .venv/bin/python scripts/contrast_only/mixed_control.py "$dataset" "$output/replicated/$dataset"
done
PYTHONPATH=scratch/rethink-fast/src .venv/bin/python scripts/contrast_only/review.py "$output"
.venv/bin/pytest -q scripts/contrast_only/test_prototype.py
```

`report.html` is self-contained. The regional tables identify the tested span, source of evidence, low and high barcodes, barcodes with unresolved sides, and measured effect. `regional-review.tsv` compares the cell splits. `discordant-constraints.tsv` lists direct separations crossing a reviewed within-group pair (or a historical comparator for Watermelon). `comparison.json` includes agreement, ambiguity, runtime and conditional clone-state changes. Local discovery coordinates and upstream barcode-state likelihoods remain fixed.

## Evidence and controls

The fresh screen pools counts from disjoint panels of gene loci within each segment. Overlapping annotated genes belong to the same panel, including their SNPs. Expression is normalized to cell library exposure. Allele evidence uses site-specific cohort baselines and the saved phase orientation. Feature weights cap the contribution of deeply observed genes or sites. The scanner proposes an ordered two-level split and the strongest low and high singleton alternatives. Each cell half proposes a contrast and checks its direction on both feature panels in the other half. A barcode must fall on the proposed side of the held-out midpoint in both directions with a one-sided 90% model-based margin. This is a provisional assignment rule.

The maximum score across every segment, evidence channel and proposal in depth-stratified label permutations sets a 5% genome-wide threshold. Thresholds are conditional on the prepared evidence, fitted phase and saved segmentation. Independently shuffled labels on the same cells supply pseudo-clonal controls. An additional stress test injects a barcode-specific outlier into one feature panel of each channel. The mixed control adds a known singleton expression difference and a separate collective expression or HF difference to resampled cell summaries. It measures both detection and false pair constraints in the presence of a real contrast. These are conditional tests on measured cells and summaries; they do not simulate joint-cut discovery, biological replicates, or clone-specific expression programs spanning many genes.

The archived positive control regroups the accepted local likelihood contrasts of the previous all-segment RBL1 dual run. It retains the original side assignments and skips the global genomic fit. The fresh scanner instead proposes regions and assigns sides from the cell measurements. Baseline and reviewed group memberships enter only after fitting for evaluation and display.
