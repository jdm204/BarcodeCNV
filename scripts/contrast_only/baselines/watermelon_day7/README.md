# Watermelon day 7 review and regression control

The three controls use 861 cells, 121 lineage barcodes and 25,533 genes. The two dual runs use the same 12,878 SNPs. All three use the same RNA counts, reference fractions and triploid baseline. The historical site-dual control uses saved discovery and a fresh genomic fit. The molecule-aware run rebuilt allele evidence from BAM and reran discovery.

| Evidence | Inferred cuts | Segments | Event hypotheses | Present barcode–event assignments | Genomic groups | Genomic fit time | Strict regions / distinct barcode pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Counts | 58 | 83 | 102 | 328 | 11 | 6 h 39 min | 1 / 9 |
| Site dual | 78 | 103 | 216 | 16 | 10 | 19 h 28 min | 7 / 445 |
| Molecule dual | 63 | 88 | 192 | 19 | 10 | 17 h 9 min | 5 / 318 |

The two dual genomic partitions agree on all 7,260 pairs. The only difference from counts is that W7-029 and W7-060 join G1, changing 66 pair relationships. All three whole-genome objectives initially preferred one group. The genomic grouper's reciprocal local contrasts drove the splits. The independent log-space objective agreed within 1e-6 for every final fit. The strict graphs have minimum sizes 2, 5 and 4 respectively, with 7, 5 and 5 uniquely placed barcodes. The molecule graph separates 318 pairs, but leaves many possible assignments. The two groupers use different contrasts. The molecular genomic partition puts 79 of those 318 strict pairs together.

## Evidence to keep in view

- Review of counts supported four broad sets. Using the original counts labels, these are G1 (33), G2 plus G3 (68), G4 (5) and G6 (7), covering 113 barcodes. The other eight had too little visible evidence to adjudicate. G1 lacks the relative chr12 loss seen in G2/G3. G4 lacks the relative chr22 gain and G6 shows lower chr12p and higher chr14 expression. The chr3 signal used to split G2 from G3 has weak support for those six G3 barcodes. These are review labels for interpretation.
- Call coverage remains poor even when a partition looks convincing. On the four reviewed sets, peer borrowing increased molecule-dual state assignments with support at least 0.90 from 4,085 to 7,427 out of 9,944 barcode–segment combinations. It also reversed 581 previously confident states and left 49 strong leave-one-member-out conflicts. The absolute copy calls and the effects on individual genes still need review. Borrowing produces separate state tables. The original event catalogue retains its original assignments.
- Several discrepancies concern the span presented to the caller. For example, the reviewed G6 chr12p feature is most visible around 10–15 Mb within a molecule-dual segment extending to 42.3 Mb. On chr12q the molecule clone caller assigns 1+1 across all four reviewed sets over 53–101.7 Mb despite the relative expression difference. Pooling peers within an overly broad segment cannot localize these features.
- Molecule-aware preparation reduced site votes from 157,928 to 145,053. Same-read links moved 13 adjacent switch probabilities by more than one percentage point. Of the site-dual cuts, 47 match the molecule-aware cut exactly and 56 match within 1 Mb under one-to-one matching. Thirteen present barcode-state calls persisted across overlapping spans. Three were specific to site dual and six to molecule dual. Equal genomic memberships therefore coexist with real changes to inference.
- Grouping remains expensive. The initial whole-genome search took 1 h 13 min for counts, 11 h 54 min for site dual and 11 h 35 min for molecule dual. The dual runs evaluated roughly four million distinct barcode subsets before the local scan. All modes have 121 barcodes, so the marker count and the work per subset also matter. The three timings were measured under concurrent workloads.

## Replay

`expected.json` records the source revisions, file hashes, semantic call and contrast signatures, original objective and timings. `memberships.tsv` records barcode identity, co-membership and the four visual review sets. Generated data and figures live under `benchmarks/results/watermelon-day7-baseline-20261122`. Each mode has the raw call and evidence review in `review/watermelon-review.zip` and its genomic-profile overview and regional evidence in `genomic/genomic-review.zip`.

```sh
runner=scripts/contrast_only/baselines/watermelon_day7/replay.py
.venv/bin/python "$runner" check molecule benchmarks/results
.venv/bin/python "$runner" constraints molecule benchmarks/results --output /tmp/wm-strict-new
.venv/bin/python "$runner" fit molecule benchmarks/results --output /tmp/wm-fit-new
```

Substitute `counts` or `dual` for their respective controls. Each fit starts in a new directory from the saved shared cuts and likelihoods. The portable worker uses spawned processes for local intervals and checks the final fit against the original log-space objective. The historical site control also used forked workers with saved interval results. A new full fit is expensive. The `check` command instead verifies the completed partitions, local pairs, strict constraints, clone-sharing summaries and calls. It requires the input archives. The `constraints` command recomputes all accepted contrasts.

To reproduce clone sharing, run `runner/clone_sharing.py CONTROL MODE DESIGN OUTPUT` with the local control directory above, the mode, either `reviewed-four` or `fitted`, and a fresh destination. The reviewed-four design conditions only on the 113 reviewed placements.

The parent [checkpoint guide](../README.md) documents preparation and cold inference.
