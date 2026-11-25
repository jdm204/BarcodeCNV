# Conditional barcode placement checkpoint

The constraints-plus-placement API was retired from the active package after pinning this benchmark replay to commit `727b221`. The accepted contrasts, regional evidence archives, and expected barcode memberships (`rbl1.tsv`, `day14.tsv`) remain preserved here as a benchmark for future model changes.

These full-depth molecule-aware dual controls start from accepted contrasts at the joint cuts. The graph first establishes the minimum groups and possible memberships. Only barcodes with a unique graph membership train the profiles, including singleton clones. Compare each pair of allowed groups using the segments where their anchors favor separate genotypes by more than 10:1. Each genotype has equal prior weight in the catalogue of unordered states. A query joins a group when its regional observations favor that group by more than 10:1 against every allowed alternative. All proposals must jointly extend to a valid coloring. The reported margin is the weakest of these comparisons, in natural log units.

| Archive | Groups | Fixed by constraints | Placed by likelihood | Unresolved |
| --- | ---: | ---: | ---: | ---: |
| RBL1 | 6 | 15 | 2 | 0 |
| Watermelon 14low | 5 | 12 | 7 | 3 |

RBL1's B04 and B06 join G2. B07 retains its singleton group. The 14low memberships reproduce the placement experiment; the seven additional assignments have not all had biological review. At one cell per barcode, the RBL1 holdout experiment gave 16 correct placements, nine incorrect placements and 40 abstentions across five resamples of 13 barcodes. This checkpoint measures placement conditional on the discovered groups, cuts, and phase. A strong margin cannot establish that an unseen clone is represented.

Both tables record the independent prototype's expected graph options, placements and log margins. The replay exports `src/barcodecnv` from commit `727b221` into a temporary directory via `git archive` and checks the pinned placement API against both the exact archived regional likelihoods and their reconstruction from the saved boundary result. RBL1's two input matrices differ by more than 0.001 log units in two segments, but they select identical placement panels and reproduce the placement scores within 0.0001. Run these checks from the repository root against the archived fits and contrast tables:

```sh
.venv/bin/python scripts/contrast_only/check_placement_baseline.py rbl1 benchmarks/results/rbl1-molecule-cold-20261121
.venv/bin/python scripts/contrast_only/check_placement_baseline.py day14 benchmarks/results/watermelon-day14low-20261123/dual
```
