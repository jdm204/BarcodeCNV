# BarcodeCNV Rethink: Architectural Foundation & Improvement Roadmap

This document records the architectural rationale, identified statistical failure modes, and prioritized roadmap for the `rethink` branch.

Reviewed and expanded on 2026-11-17 against cleanup commit `6984a4a`. The shared-boundary architecture is the agreed foundation. The workstreams below contain proposed model changes, not established guarantees or completed validation. Baseline implementation observations refer to that commit; reference-model work was already in progress during review. Numerical RBL1 diagnoses reported by Carbon should be linked to their input artifacts, settings and score decompositions before being treated as independently reproduced findings.

---

## Architectural Decision Summary

We retired the legacy multistage pipeline (binned `discover_subclonal` $\to$ `extend_regions` / `pattern_refinement` $\to$ `metric_mixture` / `event_filters` $\to$ `call_regions` / `group_genomic` / `wgec`) and consolidated `barcodecnv` around the following architecture. Wiring the stages is complete; several statistical properties of the target pipeline remain to be implemented and tested:

1. **Unified Shared-Boundary Segmentation (`fit_shared_boundaries`)** as the sole genomic partition and per-barcode calling engine (`genes` $\cup$ `SNPs` exact marker-gap resolution, one cohort penalty per cut, profiled per-cut sticky reset strengths $r_j \sim \text{Beta}(1, 2)$, continuous haplotype phase across CN cuts, and exact flat-barcode invariance).
2. **Direct Generative Segment Catalogue (`assess_region_states`)**, with the goal of using the generative evidence directly without a heuristic GMM or hard-threshold selection stage. The cleanup still defaults to threshold-based `difference_supported` segment eligibility; this goal is not yet achieved.
3. **Likelihood-Integrated Clone Grouping (`grouping_profile.py`)** marginalizing raw barcode segment likelihoods over shared clone CN states rather than clustering entropy-confounded posterior probabilities.
4. **Conditional Clone & Clonal Calling (`call_clone_states`)** pooling within supported clones on the shared partition while retaining leave-one-barcode-out conflict diagnostics. Individual abstention (`group = 0`) on uninformative barcodes is a required target behaviour; the cleanup grouper currently returns zero only when there is no selected evidence overall.

### Why Key Legacy Ideas Change Form Rather Than Disappearing

* **Centered expression vs. count models:** Binned/smoothed centered-expression discovery lost breakpoint resolution, dropped 1-cell barcodes during cell-half splitting, and missed clonal CNAs. However, the *statistical principle* of cohort centering belongs **inside the count model** via a gene-shared reference error / random-effect decomposition ($q_g$). The objective is to retain subclonal contrast information on mis-referenced and $\rho_g = 0$ genes while limiting repeated accumulation of the same reference error. A shared latent effect changes the cross-barcode factorization and must be handled explicitly.
* **Per-$(g, b)$ depth outlier mixture (`DepthOptions.outlier_probability`):** A modest mixture weight ($\epsilon \approx 0.05\text{–}0.10$) is a starting point for barcode-specific bursty/DE expression. A separate gene-shared component should represent reference mismatch. The all-outlier explanation has a mixture-weight contribution $B\log\epsilon$ across $B$ barcodes; this illustrates a multiplicity problem but is not the complete likelihood ratio against a CNA. A large weight such as $\epsilon=0.90$ can suppress fragmentation while weakening valid subclonal contrasts. The realized effect also depends on the inlier/outlier densities, depth, calibration and state priors; no mixture setting alone guarantees the desired behaviour.

---

## Completed Baseline

- [x] **Phase 0: Retire Legacy Pipeline & Wire Shared Boundaries End-to-End**
  - Removed 35 legacy discovery, extension, heuristic selection, WGEC, and hard-incompatibility grouping modules plus 20 obsolete test files.
  - Wired `api.infer`, `api.run_pipeline`, `cli`, `stage_io`, `stages`, `region_states`, `clone_states`, `clone_summary`, `clone_borrowing`, and `cell_assignment` directly onto `SharedBoundaryResult`.

### Remaining baseline requirements

- [ ] Supply native cohort phase estimation in the ordinary dual workflow. The successful frozen dual runs consumed phase paths from the retired discovery stage; the cleanup's `infer` does not yet produce an equivalent input.
- [ ] Resolve the discrepancy between the intended threshold-free grouping and the current default `region_filter="supported"`, which retains `difference_supported` segments using hard evidence thresholds. Keep reporting categories separate from inference eligibility.
- [ ] Implement and test individual abstention when some barcodes are uninformative but others have usable evidence. A prior-preferred assignment alone must not be reported as data-supported membership.
- [ ] Preserve regional review capabilities: smoothed cohort-relative and external-reference-relative expression, measured alleles/HF with depth, proposed boundaries and their support, barcode ordering and gene-level diagnostics. Preserve the useful behavioural tests from removed modules by porting their scenarios to the new API.
- [ ] Retain frozen source/results and a reproducible comparison harness. The old production paths can remain retired; their scientific benchmarks still matter. API wiring alone does not establish equivalence to the best reviewed results.

---

## Prioritized Fixes & Improvements

### 1. Gene-Shared Reference Error Model + $\rho_g = 0$ Gene Rescue

- [ ] **Decompose gene depth evidence into cohort-total vs. within-cohort relative contrast** (`reference_depth.py`, `depth_controls.py`, `shared_boundaries.py`, `region_states.py`, `data.py`, `bundle.py`, `model.py`)
  - **Problem:** Current `depth_emissions` treats barcodes as conditionally independent given external reference $\rho_g$:
    $$p(Y_{g,b} \mid Z_{g,b}) = (1-\epsilon)\,p_{\text{PLN}}(Y_{g,b} \mid \rho_g L_b \text{fold}(Z_{g,b})e^\mu, \sigma) + \epsilon\,p_{\text{PLN}}(Y_{g,b} \mid \rho_g L_b, \sigma_{\text{out}})$$
    For 3 adjacent genes and $B=17$ barcodes, the all-outlier mixture-weight term at $\epsilon=0.05$ is $3\times17\times\log(0.05)\approx-153$ nats; two cuts have a direct penalty of $-10$ nats at the current default. These terms illustrate a possible imbalance but cannot be compared as a complete Bayes factor: both explanations also have observation likelihoods and state/transition priors. Carbon reports a counts-only RBL1 run with 215 cuts across five chromosomes and 2,770 expressed zero-reference genes; retain those as reported observations pending a linked reproduction. Raising $\epsilon$ can attenuate reference-driven fragmentation while discarding useful dosage contrasts. Zero-reference genes currently lose their count evidence altogether.
  - **Design:** Separate emissions at gene $g$ (or integrate a shared gene-level shift $q_g \sim p(q_g)$ generalizing the former `SharedGeneEvidence`):
    $$\lambda_{g,b}(Z_{g,b}, q_g) = L_b (\rho_g \vee \rho_{\min}) \cdot \text{fold}(Z_{g,b}) \cdot e^{\mu + q_g}$$
    1. **Cohort-total vs. external reference:** Anchor the cohort total using the exposure-weighted CN pattern and a shared reference-error distribution with scale $\tau_{\text{ref}}$, plus a gene-level heavy-tailed outlier component. The desired information about a common shift should **saturate at the uncertainty in the reference**, rather than grow indefinitely with barcode count. It can still increase as sampling noise falls at low coverage. The baseline predictor is $\rho_g L_\bullet e^\mu$; an altered cohort's predictor must account for $\sum_b L_b\operatorname{fold}(Z_{gb})$.
    2. **Within-cohort barcode-relative contrast:** Construct a normalized relative-count model with exposure-weighted fold proportions. Its intended reference-scale invariance and retained precision must be established for the selected noise/outlier model. Rescue **$\rho_g=0$ genes** for subclonal localization and grouping with no absolute reference anchor; setting a positive numerical floor alone does not provide this property.
    3. Retain a small ($\sim 5\%$) per-$(g, b)$ outlier tail strictly for barcode-specific bursty/DE expression.

  - **Required inference contract:** Marginalizing a genuinely shared effect gives
    $$p(\mathbf Y_g\mid\mathbf Z_g)=\int p(q_g)\prod_b p(Y_{gb}\mid Z_{gb},q_g)\,dq_g,$$
    which generally does not factor into independent per-barcode marginal emissions. A fixed `barcode × marker × state` table may represent a conditional approximation, but cannot silently be called the exact integrated model. Define the joint objective and a conditional/variational optimization scheme if exact inference is impractical. Carry the same nuisance assumptions into boundary fitting, grouping and clone calling.
  - **Decomposition caution:** Conditioning independent Poisson counts on their total yields a normalized multinomial contrast model; PLN noise and outlier indicators require their own derivation/integration. Multiplying independent PLN terms whose expectations use the observed cohort total is not automatically an exact total/contrast factorization. The normalizing denominator depends on the joint CN pattern.
  - **Validation:** Use a small exact quadrature/state-enumeration oracle. Test reference rescaling, shared reference errors, barcode-specific outliers, zero-reference genes, unequal exposures, increasing depth/cohort size, and barcodes with genuinely flat likelihoods. Confirm that rescued genes supply relative evidence without inventing absolute clonal support. Test shared errors across adjacent genes as well as isolated genes; independent gene effects do not by themselves cover all regional transcriptional programmes.

#### Review of the first implementation (`5ca9c91`, 2026-11-17)

**Not accepted as complete.** All 573 tests at that commit passed, but the conditional emission approximation fails the main statistical contracts above. Reproducible acceptance checks now live in [tests/test_reference_depth_contract.py](tests/test_reference_depth_contract.py); unresolved contracts are strict expected failures. Run that file with `pytest --runxfail` to expose their numerical failures. Those failures must be resolved, not removed or weakened to obtain a passing suite.

| Check | First implementation | Required interpretation |
| --- | --- | --- |
| Common CN shift at 30 expressed zero-reference genes, 60 barcodes, 80 counts per observation | About **2,076 nats favouring all-CN2 over all-CN3** | Relative likelihood must be unchanged by a common fold rescaling; a baseline prior is separate from observation evidence. |
| Forty reference-backed genes, 120 observed versus 80 baseline counts, reference SD 0.35, NB dispersion 0.05, outliers disabled | All-CN3 versus all-CN2 log LR rises from **56.7 to 3,579.3** as barcode count rises from 2 to 60 | Independent adaptive quadrature of one shared gene effect gives **29.2 to 34.7** nats for the same comparison. The reference uncertainty must remain shared. |
| Two equally exposed barcodes with 160 and 80 counts per gene across 40 correctly referenced genes | Public API called **CN5/CN2**, with both NB and PLN | The clean twofold contrast and the joint NB oracle support **CN4/CN2**. The oracle favours it over CN5/CN2 by 7.80 log-posterior units. |
| Relabel gene IDs without changing observations or coordinates | State-relative emission differences reached **188.8 nats** | Identifiers cannot determine the genomic order used to estimate reference scatter. This implementation bug is now fixed and has passing regression coverage. |

The first two failures arise because the cohort mean is estimated from the observations and priors, then held fixed while each barcode's state is varied. Apportioning the cohort-total term once per gene does not prevent its absolute information re-entering through the contrast terms. In addition, the denominator uses that overall mean as though it were the mean of the other barcodes. Correcting that denominator alone would not repair the missing joint likelihood or the reuse of the same observations.

**Current disposition:** the API, CLI and `fit_shared_boundaries` defaults use the pre-existing independent-reference depth model. The unified shared-boundary architecture remains in place; no retired discovery/refinement path has been restored. The conditional approximation is retained only as an explicit opt-in comparison, emits a warning and records its failed validation status in result metadata. Its historical `DepthOptions.cohort_robust()` name is not evidence of robustness. Default zero-reference count rescue is off until it supplies genuinely relative evidence. Gene identities and exposures remain available for the replacement. Reference-scatter estimation now follows genomic markers, averages co-located genes before differencing, and excludes chromosome joins; calibration fingerprints were versioned to reject cached scores from the previous calculation.

**Next implementation contract:** first implement and validate a joint per-gene likelihood accepting the entire barcode CN pattern, including an explicitly normalized reference-free relative model. Use enumeration and adaptive quadrature on small problems to check score magnitudes, not only the winning state or the sign of a log ratio. Then define how boundary search, depth calibration, regional assessment, grouping and clone calling consume this coupled factor. A conditional or variational approximation needs a specified objective, convergence diagnostics and quantitative checks against the oracle; its barcode messages must not be exported as independent marginal likelihoods. Avoid introducing an extra preliminary segmentation that silently fixes the cohort CN scale. Keep this workstream open until the integrated replacement passes these checks and the real-data comparisons.

#### Joint likelihood foundation (2026-11-18)

- [x] **Numerical joint gene factors:** [joint_reference.py](src/barcodecnv/joint_reference.py) accepts the complete barcode fold pattern and integrates a shared reference effect using adaptive quadrature. It supports NB and PLN noise, a broad gene-shared reference-error component, and barcode-specific contamination. No hidden preliminary HMM or fitted cohort CN scale supplies independent emissions. The reference-error SD is currently supplied, not estimated automatically.
- [x] **Normalized zero-reference evidence:** for a gene total $Y>0$, integrate its common log expression scale $t$ and multiply by $Y$. Conditional on each latent Poisson-mixture draw, $\int p(Y\mid e^t A)\,dt=1/Y$, independently of the summed latent rate $A$. Summing allocations therefore gives one; the result is invariant to a common fold rescaling. $Y=0$ and a single observed barcode carry no relative information. This applies to NB, PLN and the barcode mixture; it does not treat independent plug-in probabilities as a conditional model.
- [x] **Numerical acceptance checks:** [test_joint_reference.py](tests/test_joint_reference.py) checks absolute log likelihoods against independent shared-effect quadrature, the Poisson/multinomial limits, normalization over two- and three-barcode allocations, unequal exposures, CN4/CN2 versus CN5/CN2, gene-ID and barcode permutations, zero-weight barcode invariance, and reference rescaling. With both contamination components, a single gene's all-CN3 versus all-CN2 log LR increases from 0.722 to 0.860 nats as barcode count increases from 2 to 60; it does not grow thirtyfold. The old approximation's strict expected failures remain in place until the public integrated path is replaced.
- [ ] **Coupled inference and scaling:** use these joint factors in boundary fitting, depth calibration, regional comparisons, grouping and clone calls. Whole-genome performance, convergence and approximation error remain unverified. The current numerical implementation is a correctness foundation, not a whole-genome production algorithm or completion of workstream 1.

The barcode-outlier distribution is centred on the exposure-weighted cohort fold and is independent of the barcode's *relative* dosage conditional on that cohort scale. This is an explicit change from the old outlier anchored at the fixed external reference: all-common CN scaling can still be absorbed by the shared reference effect, including in the outlier component. The joint implementation requires explicit gene identities and binary observation masks; fractional power-likelihood weights are rejected because they would invalidate the normalized conditional model. The scientific contracts above, rather than a target clone count, govern the eventual inference approximation.

---

### 2. Empirical-Bayes Segment State Sharing ($q_s \sim \text{Dirichlet}(\kappa \pi)$)

- [ ] **Profile segment-level redraw distributions alongside $r_j$** (`count_boundary_transitions.py`, `boundary_phase.py`, `shared_boundaries.py`, `boundary_evidence.py`)
  - **Problem:** At every cut $j$, barcodes redraw from the global state prior $\pi$ through $(1-r_j)I+r_j\pi$. Repeated rare-state costs can suppress modest evidence shared by many carriers. Carbon's illustrative RBL1 U01 calculation uses seven G4 barcodes with $+2.2$ nats each and prior masses $\pi_{\mathrm{CN2}}=0.80$, $\pi_{\mathrm{CN3}}=0.04$. This is a plausible mechanism to investigate, not sufficient by itself to prove that the full fitted objective must choose $\hat r_j=0$: retain the surrounding paths, exit transitions and all prior terms in the comparison.
  - **Design:** Give each segment $s$ (or cut redraw) a Dirichlet-regularized state distribution $q_s \sim \text{Dirichlet}(\kappa \pi)$ profiled jointly with $r_j$ inside `_coordinate_fit`:
    - The aim is efficient conditional updates without assuming clone labels in advance. Establish the conditional objective and gradient cost, including the number of optimizer iterations, before claiming an $O(BK)$ complete update.
    - A segment distribution can reduce repeated rare-state shrinkage by pooling carrier evidence while retaining no-change paths. The exact cost depends on the chosen prior and inference method; it is not generally a single fixed rare-state charge.
  - **Dirichlet MAP correction:** If any $\kappa\pi_k<1$, the Dirichlet log density has a negative coefficient on $\log q_s(k)$ and diverges towards parts of the simplex boundary. The proposed profiled objective is not generally concave or well posed. For $\pi_k=0.04$, this occurs whenever $\kappa<25$. Either integrate the prior appropriately or use a specified concave regularizer, e.g. $\kappa\sum_k\pi_k\log q_s(k)$ (equivalent to a `Dirichlet(1 + κπ)` MAP penalty, whose mode is $\pi$). These are different models, not interchangeable numerical implementations.
  - **Coverage and complexity:** Consider the initial-state distribution too: changing cut redraws alone cannot improve a whole-domain event with no internal cut. Reassess complexity control when each added segment introduces a fitted distribution. Clarify how this sharing differs from the root model in section 3, and test their separate and combined effects before stacking both layers.

---

### 3. Hierarchical / Ancestral-Root Clone Prior in Grouping

- [ ] **Replace independent per-clone diploid priors with a latent cohort-root prior** (`grouping_profile.py`, `clone_grouping.py`, `clone_states.py`)
  - **Problem:** `grouping_profile.py` currently scores each clone $C_m$ independently under $\pi$: $\sum_m\log\sum_k\pi_k\prod_{b\in C_m}L_{b,s}(k)$. Splitting a lineage charges another rare-state prior on every confidently shared altered segment. Carbon reports a decomposition of $-71.6$ nats across shared regions versus $+62.4$ nats of chr1+chr2 separation for RBL1 G3/G4; preserve a reproducible decomposition of the complete objective. This is an important candidate cause of merging, not an established sole cause: the earlier work also demonstrated a reciprocal-span validation failure. Pairwise cannot-link constraints are not inherently transitive, although incorrect or accumulating constraints can still over-split.
  - **Design:** Introduce a latent cohort ancestral/root genotype $Z_{0,s} \sim \pi$ with sparse per-clone divergence $T_\eta(k \mid k_0) = (1 - \eta)\mathbf{1}[k = k_0] + \eta \pi_k$ ($\eta \approx 0.02\text{–}0.05$):
    $$\mathcal{L}(\{C_m\}) = \sum_{s=1}^S \log \sum_{k_0=1}^K \pi_{k_0} \prod_{m=1}^M \left( \sum_{k=1}^K T_\eta(k \mid k_0) \prod_{b \in C_m} L_{b,s}(k) \right) + \log p(\{C_m\})$$
    - **Exact in $O(SMK)$ for a fixed partition and fixed segment likelihood factors:** the inner sum is $(1-\eta)L_m(k_0)+\eta\sum_k\pi_k L_m(k)$. This statement does not make partition search, shared-reference marginalization or uncertainty propagation exact. The score couples clones through the root, so the existing additive per-cluster objective/cache contract must change.
    - The rare-state root prior is paid once per segment, substantially reducing one merging pressure. A confidently unchanged extra clone still contributes approximately $\log(1-\eta+\eta\pi_k)$ per segment. At $\eta=0.03$, $\pi_k=0.04$, that is about $-0.0292$ nats per segment, or $-29.2$ over 1,000 repeated segments. **Test sensitivity to arbitrary subdivision of an unchanged region**; genomic continuity or event-level modelling may still be needed. The model does not guarantee that every true focal difference wins against all shared evidence.
    - Define clonal alteration as all observed clones sharing an altered state, and subclonal alteration as disagreement among observed clones. If reporting $\Pr(\forall m, Z_{m,s}=k_0\ne\text{baseline}\mid D)$, label it specifically as a shared altered *root* state; it does not include all cases where every clone agrees on another altered state. A latent cohort template is not automatically an identified historical ancestor.
  - **Validation:** Compare merged/split likelihood, state-prior and partition-prior contributions separately. Test one convincing distinguishing event alongside increasing numbers of shared events, redundant segment subdivisions, sparse clones and unequal barcode counts. Recover reviewed distinctions without specifying a target group count; investigate convincing departures rather than forcing five groups.

---

### 4. Gene-Grouped ASE Contamination in Dual Allele Emissions

- [ ] **Group intragenic SNPs with a gene-level ASE outlier mixture** (`model.py`, `joint.py`, `data.py`, `bundle.py`)
  - **Problem:** `allele_terms` treats multiple heterozygous SNPs inside a gene as conditionally independent beta-binomial observations. A shared ASE mechanism can therefore compound into apparent LOH/imbalance evidence. Carbon reports `TMEM106B` with 331 reads and `MGMT` with 122 reads in the reviewed RBL1 regions; those observations motivate ASE controls but do not establish their biological cause or prove each CNA false.
  - **Design:** Map SNPs to host genes and mix each gene's joint allelic likelihood with a **gene-level ASE outlier component** (initial candidate weight $\epsilon_{\text{ASE}}\approx0.02\text{–}0.05$, with a CN-independent allelic ratio such as $p_g\sim\operatorname{Beta}(1,1)$ shared across its SNPs). Specify whether ASE occurrence and direction are shared across barcodes, barcode-specific, or hierarchical. Retain within-gene phase uncertainty and define handling for overlapping genes, unassigned SNPs and reads/UMIs contributing to multiple SNP counts.
  - **Influence correction:** This mixture can reduce the leverage of a gene but does **not** impose a universal $-\log\epsilon_{\text{ASE}}$ log-BF ceiling. For a common ASE likelihood $Q$, the mixture likelihood ratio is bounded by $1+(1-\epsilon)L_1/(\epsilon Q)$, which still depends on the CN likelihood $L_1$ relative to $Q$. In a simple binomial limit with 200 of 300 reads on one allele, hypotheses $p=1/2$ and $p=2/3$, $Q=1/301$ from a uniform-Beta mixture and $\epsilon=0.05$, the log BF is about **5.64**, exceeding $-\log(0.05)\approx3.00$.
  - **Validation:** Stress-test one-gene ASE across read depths, SNP counts and barcode patterns, and confirm sensitivity to true multi-gene LOH and gains. Preserve the single-gene influence diagnostics until the replacement demonstrates the intended robustness; removing their old implementation does not establish that the underlying failure mode is solved.

---

### 5. mRNA Dosage Attenuation ($\beta$), Diploid-Anchored Reference Re-Fitting, and 4N Ploidy

- [ ] **5a. Calibrate global mRNA dosage attenuation $\beta \in (0, 1]$** (`model.py`, `calibration.py`, `fitting.py`, `workspaces.py`)
  - **Problem:** `CNVModel.depth_folds` assumes linear dosage scaling (`1.50x` for `2+1`, `0.50x` for `1+0` at 2N). Carbon reports `1.18x` expression in RBL1 U01 despite a proposed `2+1` state. Attenuation is one possible explanation, alongside reference mismatch, cell mixtures and other expression effects; this example alone does not identify the cause.
  - **Design:** Explore $\text{fold}_{\text{eff}}(Z)=1+\beta(\text{CN}/\text{ploidy}-1)$ with a regularized $\beta\in(0,1]$, fitted alongside $(\mu,\alpha)$.
  - **Identifiability:** Implement the shared-reference model first, then assess whether attenuation adds held-out predictive value. $\beta$, reference effects, offset and CN states can be confounded. Alleles constrain ratios, not unique absolute copy numbers: `2+1` and `4+2` have the same ideal HF. Neither dual mode nor a prior near $[0.5,1]$ guarantees identification. Specify how zero-copy states and background RNA are treated.
- [ ] **5b. Iterative reference mixture re-fitting on balanced baseline segments** (`reference.py`, `api.py`)
  - **Problem:** `fit_reference` fits normal panel mixture weights across all genes prior to CNA calling; heavy tumor aneuploidy distorts fitted cell-type weights and bleeds into $\rho_g$.
  - **Design:** Support a 1-step outer IRLS / EM update that re-estimates normal panel weights restricted to allelicly balanced (`1+1`) / high-confidence baseline segments, then updates $\rho_g$.
  - **Safeguards:** Allelic balance alone is not a baseline anchor: `2+2` is balanced too. Use supported baseline states under an explicit ploidy assumption, track changes in the objective/reference weights, and assess circular selection with held-out genes or regions. Call the update EM only if it corresponds to a specified common objective; one iteration does not ensure convergence.
- [ ] **5c. Support `baseline_ploidy = 4` (whole-genome-doubled tumors)** (`model.py`, `total_cn.py`, `ploidy.py`)
  - **Problem:** `estimate_ploidy` already scores `4N` soft votes, but `HaplotypeCNModel` and `TotalCNModel` reject `baseline_ploidy=4`. At 4N, `2+2` is balanced baseline, `3+1` is an imbalanced four-copy state, and `2+1` is a three-copy loss with ideal 2:1 HF.
  - **Design:** Extend total-CN and haplotype state catalogues and baseline priors to `baseline_ploidy = 4`.
  - **Scope:** Supporting a supplied 4N baseline is distinct from identifying whole-genome doubling from normalized RNA counts. Cover state priors, folds, gain/loss/LOH labels, plotting, serialization and gene output in the extension.

---

### 6. Standalone Donor-Wide Phase EM + Fast Boundary Search & Uncertainty Propagation

- [ ] **6a. Self-contained donor-wide phase switch EM** (`joint.py`, `phase_paths.py`, `shared_boundaries.py`)
  - **Problem:** `fit_shared_boundaries` previously relied on `phase_paths` transferred from legacy `discover_subclonal` or else integrated phase independently per barcode (losing orientation power on sparse 1–5 cell carriers, e.g. missing 3/7 G4 carriers on RBL1 U01).
  - **Design:** Because the cohort derives from **one donor genome**, estimate a shared switch process ($S_\ell\in\{0,1\}$) and produce `PhasePathPosterior` natively in the shared-boundary workflow. One or two outer iterations are an initial performance experiment, not a convergence guarantee.
  - **Requirements:** Allow different clones to gain/lose opposite homologs; pooling signed imbalance as if all carriers favour the same homolog can erase real evidence. Preserve phase uncertainty and distinguish population phase information from RNA evidence. Specify a joint or conditional objective so reused reads and transferred phase evidence are not silently counted twice. Test known switches, mirrored gains, weak carriers and phase-uncertain regions against enumeration and the saved-phase baseline. This is a prerequisite for a self-contained replacement of the successful dual path.
- [ ] **6b. Change-point focal `add_pair` proposals + warm-started relocation** (`shared_boundaries.py`, `count_boundary_transitions.py`, `boundary_phase.py`)
  - **Problem:** `_BoundarySearch.neighbors` currently proposes `add_pair` on 32 evenly spaced rank indices (risking missed 10–20-gene focal CNAs between grid ranks while spending evaluations on flat diploid pairs) and refits all reset strengths from scratch on every local relocation candidate.
  - **Design:**
    - Generate `add_pair` proposals from fast multi-scale change statistics on cohort and barcode-relative evidence, retaining a coarse rank-grid fallback. Proposals must include allele-only changes and use appropriate depth/noise weighting; validate focal events between coarse grid ranks.
    - Reuse fitted strengths and cached forward/backward messages for cheap local screening, then fully optimize promising candidates. **A $10\text{–}20\times$ speedup is a target to test, not a measured result.**
  - **Search correctness:** Holding some strengths fixed gives a lower score than the fully profiled optimum. A low screening score cannot safely exclude a candidate whose refitted score would win. Use valid upper bounds for safe pruning, or explicitly treat the cheap pass as proposal ordering followed by a comprehensive original-neighborhood check before declaring convergence. The original paired-birth neighborhood is itself bounded, so that check is not global optimality. Warm starts and changed proposal order can alter local optima: compare final objectives, cuts, fit convergence and profiles against the frozen two-start reference. Revalidate pruning bounds after changing the likelihood or state-sharing model.
  - **Measured motivation:** In `benchmarks/results/runtime-audit-20261117`, transition fitting consumed about 95% of the measured scoring components across 44 sampled nontrivial Watermelon chr2 candidates. Buffer reuse saved only 5–7% on two fixed partitions. RBL1 chr12 evaluated 313,569 exact configurations, taking 1,894 seconds in search out of 1,909 seconds total. These are bounded/domain-specific measurements, not whole-genome speedup estimates. Compare end-to-end wall time, CPU time, memory and evaluation counts under the same thread budget, including native phase and calibration costs.
- [ ] **6c. Propagate boundary relocation uncertainty into segment likelihoods** (`shared_boundary_result.py`, `region_states.py`)
  - **Problem:** Downstream `state_evidence` and `group_clones` condition on point MAP cut indices even when `profiles` show a flat likelihood plateau across sparse gene/SNP gaps.
  - **Design:** Retain coherent alternative partitions and propagate their uncertainty into edge states and affected-gene output. The existing profiles remain conditional diagnostics until a justified weighting scheme is implemented.
  - **Correction to the softmax shortcut:** Current profiles refit strengths while fixing other cut positions; $\operatorname{softmax}(-\Delta\text{score})$ is not automatically a posterior over complete partitions. Endpoint positions are correlated and must remain ordered. A likelihood mixture uses `logsumexp(log_weight + log_likelihood)`, not an average of log-likelihoods. Weights learned from the same observations cannot be reused as independent prior weights when rescoring those observations for grouping. Distinguish averaging conditional state posteriors for reporting from marginalizing the joint likelihood for inference, and specify the location prior/measure across unequal observation gaps.

---

### 7. Separate Subclonal vs. Clonal Evidence Reporting

- [ ] **Distinguish subclonal heterogeneity BFs from reference-backed clonal BFs** (`region_states.py`, `shared_boundary_result.py`, `clone_states.py`)
  - **Design:** With $q_g$-integrated count emissions and the ancestral-root clone model:
    - Report **subclonal heterogeneity BF** from within-cohort contrast + allelic divergence (robust to $\rho_g$ error and using $\rho_g = 0$ genes).
    - Report **clonal alteration BF** requiring multi-gene inlier consistency against $\rho_g$ (after accounting for $\tau_{\text{ref}}^2$ and $\epsilon_{\text{gene}}$) and/or phased allelic imbalance (`2+0`, `2+1`, `1+0`), explicitly flagging counts-only clonal calls in high-mismatch regimes.
  - **Interpretation:** Define the competing hypotheses and priors for each reported statistic. Penalized profile scores or conditional approximations should be labelled accordingly rather than presented as exact Bayes factors. Clonal means shared across the assessed cohort; it does not establish absence of an unobserved clone. Report assignment uncertainty separately from boundary localization, and distinguish inferred transitions from censored assessment edges.

---

## Recommended Implementation Sequence

The section numbers identify workstreams, not a requirement to introduce every new latent variable at once.

1. **Preserve the comparison baseline and review tools.** Port useful behavioural tests, complete individual abstention/eligibility contracts, and make native shared phase available in the public dual workflow. Keep frozen runs reproducible without restoring the retired production pipeline.
2. **Establish the shared-reference and ASE likelihoods.** Write small exact reference calculations first, then document and validate any approximations needed for realistic cohorts. Keep subclonal versus clonal evidence distinct in diagnostics from this stage onward.
3. **Replace the grouping prior.** Test the cohort-root model, including sensitivity to region subdivision and many shared events. Assess segment-frequency sharing separately and then in combination; add it based on demonstrated benefit with a well-posed prior.
4. **Optimize boundary search against the frozen objective.** The search prototype can be developed independently of the model work, but must be revalidated with the final likelihood. Measure full runs before changing the default strategy. Keep an exact small-problem oracle and a reproducible exhaustive-neighborhood reference for regression checks.
5. **Add separately validated extensions.** Attenuation, reference refitting and partition uncertainty need their own identifiability/calibration checks. Supplied 4N support is a contained catalogue/API extension. These should not obscure whether the core replacement is already an improvement.

## Validation Required Before Merging `rethink`

- [ ] **Objective correctness:** Enumeration/quadrature checks on small problems, explicitly covering shared gene effects, phase, state-sharing priors and clone partitions. Document which results are exact, profiled or approximate and ensure caches/pruning use the correct objective.
- [ ] **Reference robustness:** Shared and regional reference mismatches, zero-reference gene rescue, barcode-specific expression outliers, exposure imbalance and increasing cohort size. Relative evidence should have its intended invariances; clonal evidence should remain limited by reference uncertainty.
- [ ] **Allelic robustness:** One-gene ASE across depth/SNP-count extremes, true multi-gene LOH/gains, uncertain phase and opposite-homolog events. Include the rejected G2-splitting patterns as review cases without blacklisting their genes.
- [ ] **Geometry and grouping:** Shifted gains, private events, whole-arm/chromosome events, centromere-spanning events, sparse endpoint observations, redundant segment subdivision, and one convincing difference amid many shared events. Test genuinely uninformative barcodes separately from observed zero counts, which can be informative.
- [ ] **End-to-end evidence:** RBL1 counts and dual plus Watermelon, using frozen inputs and recorded settings. Compare boundaries, states, affected genes and reviewed distinctions—not only the number of groups. Preferred labels are for evaluation after fitting; any changed grouping needs convincing evidence rather than tuning to recover five groups.
- [ ] **Runtime and reproducibility:** Same hardware/thread budgets, end-to-end wall/CPU time, peak memory, convergence, evaluation counts and checkpoint/reload equivalence. Include the cost of native phase and calibration. A faster inner kernel alone does not satisfy this requirement.
- [ ] **User-facing completeness:** Regional signal review, full-annotation gene output, explicit uncertainty/assessment limits, CLI/API consistency and serialization. Removing old functions/tests must not silently remove required scientific checks or review capabilities.

Merge after these checks support the unified system as an improvement. Additional knobs or a matching group count are not sufficient evidence by themselves.
