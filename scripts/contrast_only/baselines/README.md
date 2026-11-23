# Joint-cuts checkpoint before performance work

The controls use joint cuts for discovery and breakpoint refinement. Each grouper receives all joint-cut segments. Historical event filters, expression clusters and reviewed clone labels play no part in selecting those segments. In dual mode the workflow first estimates a shared phase path. The shared-phase stage also produces diagnostics, but the joint-cut search starts independently of the older region proposals.

| Cohort and evidence | Genomic profile | Strict regional contrasts |
| --- | --- | --- |
| RBL1 molecule-aware dual, 17 barcodes | Exactly the reviewed five, all 136 barcode pairs agree | The graph requires six and admits the reviewed B07 split. B04 and B06 each have two possible placements. |
| Watermelon day 7 counts, 121 barcodes | 11 groups | Minimum 2, seven barcodes uniquely placed |
| Watermelon day 7 site-level dual | 10 groups | Minimum 5, five barcodes uniquely placed |
| Watermelon day 7 molecule-aware dual | Exactly the same 10 groups | Minimum 4, five barcodes uniquely placed |

## Rebuild the molecular evidence

Start from the prepared dual input containing the phased SNP axis and the original alignment catalogue. The catalogue comes from BAM preprocessing with `physical_phasing=True`. CellSNP count matrices alone cannot reconstruct it. The benchmark uses the same cell, gene, reference and SNP axes as each cohort's site-level control.

For each cell and corrected UMI, the counting rule resolves distinguishable gene records, removes conflicting alleles, selects one witnessed alignment and gives the molecule one dosage vote at its leftmost eligible SNP. The choice of anchor is allele-blind. Multiple SNPs on that alignment supply relative phase information. The phase calculation conditions the genetic-map switch prior on these links, then passes the adjacent posterior transitions to both shared-phase inference and the copy-state likelihood. This avoids turning one molecule into multiple independent observations of dosage.

```sh
.venv/bin/python scripts/contrast_only/baselines/run_molecule_dual.py rbl1 \
    benchmarks/results/rbl1-preprocessing-replay --through preprocessing
.venv/bin/python scripts/contrast_only/baselines/run_molecule_dual.py watermelon \
    benchmarks/results/watermelon-preprocessing-replay --through preprocessing
```

Omit `--through preprocessing` and supply a fresh output directory to continue through shared phase, calibration, whole-genome joint cuts, barcode calls and genomic-profile grouping. On RBL1 the runner then regenerates strict contrasts and checks the preferred six. The output keeps the input and phase hashes, per-site dosage matrices, physical factors, phase transitions, fitted parameters, segment likelihoods, calls and group memberships. Input paths can be supplied with `--archives` or `--prepared`. Keep the local data archives and gene annotation when removing worktrees.

The original RBL1 whole-genome run took 5 h 51 min. At consolidation we independently rebuilt the complete dosage matrices and phase transitions from the saved read catalogues for both cohorts. RBL1 gave 1,597,089 dosage votes with 98,575 linked molecules. Watermelon gave 145,053 with 8,434 linked molecules. We also verified archived calls and genomic memberships and regenerated strict contrasts. The original cold runs supply the end-to-end timing measurements.

## Verify the checkpoint

From the repository root, with the local cohort inputs and the locked Python environment available, run:

```sh
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 .venv/bin/python \
    scripts/contrast_only/check_dual_baseline.py \
    benchmarks/results/rbl1-molecule-cold-20261121 /tmp/rbl1-control-review
for mode in counts dual molecule; do
    .venv/bin/python scripts/contrast_only/baselines/watermelon_day7/replay.py \
        check "$mode" benchmarks/results
done
```

The command-line runners in this directory are the regression entry points. A bare `api.infer()` uses different grouping defaults. The checkpoint exports the precise genomic engine from Git history into each isolated run. `d25807d` supplies the historical site and counts controls, and `6adcd82` supplies the molecule-aware dual engine. Both are ancestors of the consolidated main commit. This keeps the baseline runnable from a single checkout without restoring the retired multistage pipeline to the public API. The active public package supplies the strict-contrast checks and clone-state borrowing.

The molecule-aware workflow is the preferred baseline for new BAM-backed comparisons. The historical site path remains useful for regression tests and datasets with only site counts. Promoting molecule awareness to the package default requires connecting the single-vote transformation and physical prior to ordinary inference and including both in the cache identity. Turning on catalogue collection by itself gives different semantics.

## Performance and recovery

Measure preprocessing, shared cuts and grouping separately. Compare the exact input identities, cut coordinates, barcode-by-event calls, genomic co-memberships, accepted regional pairs and objective on both cohorts before accepting a speed change. Use the stored control values as the comparison target. Timing comparisons should record thread count, concurrent jobs and cold versus cached work. The first experiment should vary the number of barcodes on a fixed marker grid to distinguish the growth in candidate partitions from the cost of scoring each partition.

Use the main checkpoint as the last known-good revision when bisecting a regression. The consolidation merge preserved the exact earlier source trees and unpublished experiments in its ancestry. The root contrast experiments are recoverable from `87d5842` (its third parent contains the previously untracked files). The fast-worktree notes and allele audit are in `c681447`. The deferred dosage-attenuation stash is separate. These are historical recovery references, with no role in normal runs.

See the [RBL1 control](rbl1_molecule/README.md) and the [Watermelon measurements and review notes](watermelon_day7/README.md).
