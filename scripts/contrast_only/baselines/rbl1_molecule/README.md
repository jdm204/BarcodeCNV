# RBL1 molecule-aware constraints baseline

The archived RBL1 dual run uses the source from 6adcd82 with the physical-phase adapter and molecule-aware counts. Genomic profile consumes all 110 joint-cut segments and returns the reviewed five groups. The omission experiment consumes saved site emissions, regional likelihoods and phase transitions from the same run. It writes a separate constraints graph.

From the repository root, replay the experiment with the local RBL1 archive and GENCODE annotation:

```sh
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/contrast_only/check_gene_omissions.py \
    benchmarks/results/rbl1-molecule-cold-20261121 \
    benchmarks/results/rbl1-constraints-baseline-replay --check-baseline
```

The check verifies the frozen genomic-profile files and all barcode memberships, regenerates constraints from the regional likelihoods, and compares all seven summaries to the saved expectations. It checks selected two-locus omissions against a direct site-level likelihood calculation. A new end-to-end run is needed to validate changes to shared discovery or preprocessing.

For each barcode pair, fix the states proposed by the regional mixture. Challenge each barcode’s preference for its own state over its partner’s state by omitting the strongest annotated locus, then the strongest remaining locus. Overlapping genes form a unit across both channels, and each contiguous intergenic gap forms a unit. Phase transitions remain in place. The weaker side sets the pair score. The directional and 10:1 rules use the same scores. Omission remains experimental.

The reviewed six groups separate B07 from its four G2 peers. Review labels in this directory are for evaluation only.

## Dual grouping baseline

Run both controls from the frozen archive with one command.

```sh
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/contrast_only/check_dual_baseline.py \
    benchmarks/results/rbl1-molecule-cold-20261121 \
    benchmarks/results/rbl1-dual-baseline-replay
```

The replay verifies the archived genomic-profile partition and regenerates the experimental constraints graph. The canonical rule uses the full-data regional state sets. Start with the 309 regional barcode pairs for which each barcode still favors its assigned state by more than 10:1 after two successive locus omissions. For a dosage difference with an adjacent span, require RNA confirmation when either barcode has at most 10:1 allele support. Compare the mean within-barcode log expression change among the higher-copy barcodes with the mean among the lower-copy barcodes. Give each barcode equal weight. Require a positive one-sided 95% locus-jackknife contrast on every available flank. Equal-total-copy contrasts and intervals without adjacent segments retain their omission decision.

Of the 309 candidates, 295 pass on allele support. The other 14 require RNA confirmation and all abstain. The graph requires six groups and admits the reviewed six with zero within-group conflicts. It supports 105 of the 107 reviewed between-group pairs. B04 and B06 can each join either G2 or the B07 subgroup. The other 15 placements are unique. The archived genomic-profile control recovers all five original groups exactly.

The two tracked TSV files beginning with `strict-` pin every candidate decision and the RNA contrasts used in those decisions. The replay also checks the minimum graph coloring and each barcode’s admissible placements. The reviewed labels enter the comparison after inference.
