# Regional copy-state mixture benchmark

The experiment uses the archived barcode × segment × copy-state likelihoods from joint cuts. It holds the intervals, calibration and phase fixed. Absolute copy state and evidence for a difference are separate outputs. The implementation lives outside the production API.

## Statistical model

For a region with S catalogue states, the prior probability of K available states is proportional to 2 raised to −K, for K from 1 through S. Draw a uniformly random subset of that size and Dirichlet(1,…,1) frequencies within it. Each barcode draws a state and contributes its original likelihood for that state. The reported count is the number of states actually occupied by barcodes with non-flat likelihoods. A completely uninformative region reports zero informative barcodes and no separations.

The sampler integrates out the available subset and its frequencies. Two independently initialized chains sample actual state assignments. Grouping uses a barcode pair when each chain estimates at least 0.99 probability of distinct states and the two local observations themselves favor distinct over equal states under uniform catalogue priors. This second condition is neutral for a flat observation. Missing observations abstain. The posterior threshold is an experimental decision rule; it has no automatic genome-wide error guarantee.

The direct fit uses no clone labels. For a second fit, assemble a constraint graph using all other chromosomes and compute compatible minimum-color groupings. Only uniquely placed barcodes in a group of at least two receive a shared template prior at the held-out chromosome. Each member can instead draw its own state with 10% prior probability. The template and private states are drawn from the same regional mixture and integrated in the sampler. The peer comparison refits decisions; a separate persistent variant takes the union of direct and peer constraints. The phase and cut locations still come from the original data in all comparisons.

## Frozen-phase ASE sensitivity

The separate ASE arm uses the existing gene-host mapping and donor-oriented allele-ratio likelihoods in `barcodecnv.gene_ase`. Each barcode and host has a 3% outlier prior within the tested segment. All of that host's assayed SNPs share a latent ratio, integrated on 32 uniform midpoints. The two-by-two phase transfer matrices integrate the host's inlier and outlier alternatives before continuing to the next host. Expression evidence and intergenic alleles retain their original likelihoods. A host that crosses a joint cut is scored separately on each side. RBL1 also has a 64-midpoint sensitivity check. This experiment does not refit phase, recalibrate the outlier prior or rediscover breakpoints.

## Reproduce

From the repository root, with the archived data already under `benchmarks/results`, run the following. The default fits have two chains of 512 retained draws, with a 256-sweep burn-in and thinning by two. The sampling check uses two independently seeded 2,048-draw chains.

```bash
out=benchmarks/results/multistate-20261119
mkdir -p "$out"
export OPENBLAS_NUM_THREADS=1
for cohort in rbl1-dual rbl1-counts watermelon-dual; do
    .venv/bin/python scripts/contrast_only/try_regional_states.py "$cohort" --out "$out/$cohort"
    .venv/bin/python scripts/contrast_only/check_state_sampling.py "$cohort" "$out/$cohort"
done
for cohort in rbl1-dual watermelon-dual; do
    .venv/bin/python scripts/contrast_only/ase_state_sensitivity.py "$cohort" "$out/ase-$cohort"
    .venv/bin/python scripts/contrast_only/try_regional_states.py "$cohort" --out "$out/ase-$cohort" --likelihoods "$out/ase-$cohort/ase-region-evidence.npz"
done
.venv/bin/python scripts/contrast_only/ase_state_sensitivity.py rbl1-dual "$out/ase64-rbl1-dual" --bins 64
.venv/bin/python scripts/contrast_only/try_regional_states.py rbl1-dual --out "$out/ase64-rbl1-dual" --likelihoods "$out/ase64-rbl1-dual/ase-region-evidence.npz"
PYTHONPATH=benchmarks/results/rbl1-genome-include-dual-20261117/source .venv/bin/python scripts/contrast_only/check_state_channels.py "$out/rbl1-dual"
.venv/bin/python scripts/contrast_only/simulate_regional_states.py "$out/simulation.json"
.venv/bin/python scripts/contrast_only/report_regional_states.py "$out"
.venv/bin/pytest -q scripts/contrast_only
```

The self-contained `report.html` lists every RBL1 region with a direct separation after ASE modeling and its barcode-level credible state sets. `benchmark.tsv` and `evaluation.json` compare all cohorts, markers, simulations and sampling diagnostics. Each dataset folder contains the state-count posterior, barcode state marginals, pairwise probabilities, constraints and compatible group assignments. Reviewed labels enter only after fitting. Watermelon has two historical comparators with differing membership; neither is treated as ground truth. The current branch, frozen inputs and saved output axes are important for reproducing the results.

## Withholding the strongest local evidence in RBL1 dual

Run the following after the ASE sensitivity experiment to reproduce the pair-level deletion table and grouping summary.

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/contrast_only/check_block_deletion.py benchmarks/results/block-deletion-20261120/rbl1-dual --gap 250
```

Each annotated gene span contributes its expression and alleles to the same deletion unit. Overlapping spans stay together. Outside these spans, assayed SNPs with a cell in common link the intervening markers if they are within the specified gap. Links can join transitively. A shared cell is a proxy for possible molecular overlap. For each accepted regional pair the benchmark withholds each unit across all barcodes, selects the deletion that most favors equal states in the pair's unpooled likelihoods, and refits the cohort mixture for that deletion. It holds boundaries, phase and calibration fixed. The output records full and refitted probabilities, the span of omitted markers and survival of the original constraint.

The original graph had 103 between-clone and 19 within-clone edges relative to the reviewed RBL1 partition. Withholding the strongest unit left 103 and five, respectively, and lowered the certified minimum number of groups from 12 to seven. The 100, 250 and 500 bp runs all gave these totals. The chr6 interval starting at 32,610,435 lost all six of its constraints and the chr11 interval starting at 85,867,006 retained all 16 B05 contrasts. A focal difference supported by one unit can be retained in an event report even when its removal leaves insufficient evidence to force a clone split.

## Molecular validation of candidate subdivisions

The November 20 RBL1 benchmark starts from 322 surviving pair-by-region proposals in 14 intervals. A second analysis tests singleton subdivisions of the archived unfiltered genomic-profile groups. It reads the five-group baseline from the caller and uses the reviewed six only for assessment. The archived comparison in `benchmarks/results/molecule-confirmation-20261120/reviewed-six` records B07 as a 28-cell terminal branch within G2, together with the existing chr11 ancestry caveat.

The experiment pools counts by cell and overlapping gene region. It counts a cell–UMI once in an interval and resolves its haplotype at a representative SNP. Conflicting or cross-unit molecule assignments abstain. Unassigned sites use the historical 100 kb blocks. Expression uses positive-reference genes and a library-size offset. Allelic scores condition on each assayed site's pooled fraction. Permutations reassign whole cells within library-depth strata. Review labels play no part in those measurements.

The complementary-panel diagnostic asks for a directional contrast in both panels of one channel. The joint omission diagnostic combines RNA and HF using their permutation covariance and repeats the test after every single-unit deletion. The largest p-value, including the full interval test, measures how strongly the contrast survives one bad unit. Local p-values condition on the selected interval. The scan diagnostic applies BH over the 170 frozen intervals and all potential pairs or baseline singleton refinements, assigning untested proposals p=1. Cuts, original phase, and baseline groups still come from this cohort.

To reproduce the tests from the frozen RBL1 results, run from the repository root with `OPENBLAS_NUM_THREADS=2`. The last two scripts import the phase implementation that produced the archived controls. The external-phase script checks its all-barcode replay against the saved probabilities before using its held-out refit.

```sh
out=benchmarks/results/molecule-confirmation-20261120
scripts=scripts/contrast_only
.venv/bin/python "$scripts/molecule_contrast.py" "$out/site-evidence"
.venv/bin/python "$scripts/validate_molecule_splits.py" "$out"
.venv/bin/python "$scripts/validate_joint_omission.py" "$out"
.venv/bin/python "$scripts/refinement_channels.py" "$out"
.venv/bin/python "$scripts/molecule_contrast.py" "$out/unphased" --site-only
.venv/bin/python "$scripts/check_unphased_refinements.py" "$out"
source_tree=benchmarks/results/rbl1-genome-include-dual-20261117/source
PYTHONPATH="$source_tree" .venv/bin/python "$scripts/check_external_phase.py" "$out"
PYTHONPATH="$source_tree" .venv/bin/python "$scripts/check_split_phase.py" "$out"
```

With all-cell phase, chr6 loses its candidate split on deleting its sole active block. Chr10 and chr15 both support a local B07 refinement. The all-cell phase omission graph requires six groups at the nominal 5% threshold, with 15 unique assignments. The scan-adjusted graph requires four. In the cell-half phase check, phase, windowwise direction and relative RNA/HF weights come from the training cells. The directional joint test on all loci gives chr15 p=0.010 and 0.233 in reciprocal validation, versus 0.116 and 0.129 on chr10. After worst-unit deletion the chr15 values become 0.128 and 0.414. Each validation half has 14 B07 cells. The reviewed topology is a benchmark; these diagnostics do not establish an automatic six-group production result.

Pooling all members of the proposed parent clone before fitting phase also preserves the original 28 B07 cells for the validation contrast while hiding their subgroup labels during phase fitting. On chr15 this yields focal/peer HF of 142/288 versus 1,145/2,370, compared with 101/297 versus 1,152/2,430 with the original phase. A windowwise joint test allows an independent polarity for each original phase window. Worst-deletion local p-values under parent-pooled phase are 0.282 for chr15, 0.248 for chr10 and 1 for the chr6 refinements. Pooling can lose genuine phase information specific to the proposed clone. The reciprocal-cell fits provide a separate test that gives private events a chance to learn their orientation from training cells.
