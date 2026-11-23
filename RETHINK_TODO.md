# BarcodeCNV Rethink: Architectural Foundation & Improvement Roadmap

This document records the architectural rationale, identified statistical failure modes, and prioritized roadmap for the `rethink` branch.

---

## Fast baseline priorities, November 19

Development on `rethink-fast` starts at `6984a4a`, immediately after consolidation around shared cuts. The slower coupled experiments and their validation remain on `rethink`. The current RBL1 and Watermelon comparisons use the positive-reference genes available to the original counts likelihood. Zero-reference rescue is deferred. The archived pre-cleanup RBL1 dual run recovered the reviewed five with this input policy, event-filter selection and the genomic-profile grouper. The cleaned-up API removed that grouper. On the same saved dual calls, its default clone-profile grouping returned six groups with 26 of 136 barcode-pair assignments different from review. Its counts-only default returned two groups. The cleaned-up defaults do not qualify as the before-change control.

Before each change, establish the exact grouping, runtime and calls of a working control. Compare the candidate using the same inputs, calibration, phase source, hardware/thread budget and barcode identities. Record changes in group membership, breakpoints, event carriers, dosage and haplotype calls, and affected genes alongside elapsed and CPU time. Identify which reviewed calls, or which measurable user-facing outcome, improved. Investigate unexpected changes in the controls before committing. The historical RBL1 dual control has five groups, 136 breakpoints and 194 events. The counts-only control has four groups, with G3 and G4 merged, 41 breakpoints and 46 events. The later three-group Watermelon joint-cuts run differs from the historical three on 3,440 of 7,260 barcode pairs. Treat that run as a comparison pending a verified Watermelon baseline. Frozen settings, fitted memberships, call tables and timings are under `benchmarks/results/baseline-gates-20261119` in the main workspace.

1. Report the effect of uncertain breakpoints on whole-gene assignments using the conditional location profiles the fast engine already computes. The new `fully_contained_across_profile` column tests whether the entire gene fits inside the segment across the supported positions of either adjacent cut, with other cuts held fixed. The ordinary containment column continues to describe the selected partition. On the archived RBL1 counts 16p output, 1,452 gene–segment records were fully contained at the selected positions and 1,393 remained so across the profiles. SHISA9 and ERCC4 are examples where a point call hides ambiguity. Across the full archived RBL1 counts and Watermelon dual results, the annotation pass took 0.39 and 2.07 seconds respectively after loading the annotation and fitted results. It flagged 1,566 and 4,008 previously fully contained gene–segment records as sensitive to cut placement. These conditional support sets do not measure joint partition probabilities.
2. Evaluate counts-only relocation before changing any calls. [The comparison](benchmarks/compare_fast_edges.py) scores the allocation of each expressed, reference-backed gene’s counts across barcodes, allowing gene-to-gene variation. It tests the two dosage patterns from the fast fit and checks proposals against the original location profile. On RBL1, scoring 41 existing edges took 0.15 seconds after loading. Two proposed locations passed the original profile. The 16p shift from 12.73 to 13.93 Mb matches the previous dual gap and is supported by allele observations held out of counts. On chr6, the original 63.58–63.71 Mb gap contains the dual breakpoint, while the proposed 69.01–69.77 Mb gap is several megabases away. The unguarded chr20 proposal also contradicted the previous dual result. Agreement on 16p alone is insufficient to promote this diagnostic.
3. Of the remaining inference changes, evaluate gene-level allelic outliers on the reviewed G2 examples against multi-gene CNA controls. SNPs from one transcript can share allelic expression bias. Evidence for distinguishing G2 should survive scrutiny at gene level. Include whole-pipeline timing, barcode memberships and the supported 16p and chr20 events in the comparison before changing defaults.

## Architectural Decision Summary

We retired the legacy multistage pipeline (binned `discover_subclonal` $\to$ `extend_regions` / `pattern_refinement` $\to$ `metric_mixture` / `event_filters` $\to$ `call_regions` / `group_genomic` / `wgec`) and consolidated `barcodecnv` around a single generative pipeline:

1. **Unified Shared-Boundary Segmentation (`fit_shared_boundaries`)** as the sole genomic partition and per-barcode calling engine (`genes` $\cup$ `SNPs` exact marker-gap resolution, one cohort penalty per cut, profiled per-cut sticky reset strengths $r_j \sim \text{Beta}(1, 2)$, continuous haplotype phase across CN cuts, and exact flat-barcode invariance).
2. **Direct Generative Segment Catalogue (`assess_region_states`)** with no heuristic GMM or hard-threshold event-selection stage.
3. **Likelihood-Integrated Clone Grouping (`grouping_profile.py`)** marginalizing raw barcode segment likelihoods over shared clone CN states rather than clustering entropy-confounded posterior probabilities.
4. **Conditional Clone & Clonal Calling (`call_clone_states`)** pooling within validated clones on the shared partition while retaining leave-one-barcode-out conflict diagnostics and abstaining (`group = 0`) on uninformative barcodes.

### Why Key Legacy Ideas Change Form Rather Than Disappearing

* **Centered expression vs. count models:** Binned/smoothed centered-expression discovery lost breakpoint resolution, dropped 1-cell barcodes during cell-half splitting, and missed clonal CNAs. However, the *statistical principle* of cohort centering is essential and belongs **inside the count emission likelihood** via a gene-shared reference error / random-effect decomposition ($q_g$), preserving subclonal fold precision on mis-referenced and $\rho_g = 0$ genes while bounding reference-error accumulation across barcodes.
* **Per-$(g, b)$ depth outlier mixture (`DepthOptions.outlier_probability`):** Keep at modest levels ($\epsilon \approx 0.05\text{–}0.10$) for bursty or differentially expressed genes in single barcodes, **not** as a defense against external reference mismatch. Because an i.i.d. $(g, b)$ outlier penalty scales as $B \log \epsilon$ across $B$ barcodes, $\epsilon = 0.05$ causes severe false clonal fragmentation on mis-referenced genes while $\epsilon = 0.90$ pushes mis-referenced genes into the CN-independent outlier slab across all barcodes and destroys valid subclonal dosage ratios.

---

## Completed Baseline

- [x] **Phase 0: Retire Legacy Pipeline & Wire Shared Boundaries End-to-End**
  - Removed 35 legacy discovery, extension, heuristic selection, WGEC, and hard-incompatibility grouping modules plus 20 obsolete test files.
  - Wired `api.infer`, `api.run_pipeline`, `cli`, `stage_io`, `stages`, `region_states`, `clone_states`, `clone_summary`, `clone_borrowing`, and `cell_assignment` directly onto `SharedBoundaryResult`.

---

## Prioritized Fixes & Improvements

### 1. Gene-Shared Reference Error Model + $\rho_g = 0$ Gene Rescue
- [ ] **Decompose gene depth evidence into cohort-total vs. within-cohort relative contrast** (`model.py`, `depth.py`, `depth_controls.py`, `boundary_evidence.py`, `calibration.py`)
  - **Problem:** Current `depth_emissions` treats barcodes as conditionally independent given external reference $\rho_g$:
    $$p(Y_{g,b} \mid Z_{g,b}) = (1-\epsilon)\,p_{\text{PLN}}(Y_{g,b} \mid \rho_g L_b \text{fold}(Z_{g,b})e^\mu, \sigma) + \epsilon\,p_{\text{PLN}}(Y_{g,b} \mid \rho_g L_b, \sigma_{\text{out}})$$
    Explaining 3 adjacent mis-referenced genes as diploid across $B = 17$ barcodes at $\epsilon = 0.05$ costs $3 \times 17 \times \log(0.05) = -153$ nats vs. $-10$ nats for two fake cohort cuts (producing 215 cuts across 5 chromosomes in counts-only RBL1). Raising $\epsilon \to 0.90$ stops fragmentation only by pushing mis-referenced genes into the CN-independent outlier tail across all barcodes, erasing subclonal fold ratios and still breaking as $B$ grows ($B \log \epsilon$). Meanwhile, $\rho_g = 0$ drops thousands of expressed genes (2,770 in RBL1) completely.
  - **Design:** Separate emissions at gene $g$ (or integrate a shared gene-level shift $q_g \sim p(q_g)$ generalizing the former `SharedGeneEvidence`):
    $$\lambda_{g,b}(Z_{g,b}, q_g) = L_b (\rho_g \vee \rho_{\min}) \cdot \text{fold}(Z_{g,b}) \cdot e^{\mu + q_g}$$
    1. **Cohort-total vs. external reference** ($Y_{g,\bullet}$ vs. $\rho_g L_\bullet e^\mu$): carries at most **one gene's worth of Fisher information** bounded by reference error variance $\tau_{\text{ref}}^2$ + a *gene-level* heavy-tailed outlier prior ($\epsilon_{\text{gene}} \approx 0.05\text{–}0.10$), **never scaling with $B$**.
    2. **Within-cohort barcode-relative contrast** ($Y_{g,b}$ vs. $L_b \cdot f_{g,b} / \bar{f}_g$): **invariant to $\rho_g$**, retains full PLN precision on mis-referenced genes, and rescues **$\rho_g = 0$ genes** for subclonal boundary localization and clone grouping (with zero clonal reference weight when $\rho_g = 0$).
    3. Retain a small ($\sim 5\%$) per-$(g, b)$ outlier tail strictly for barcode-specific bursty/DE expression.

---

### 2. Empirical-Bayes Segment State Sharing ($q_s \sim \text{Dirichlet}(\kappa \pi)$)
- [ ] **Profile segment-level redraw distributions alongside $r_j$** (`count_boundary_transitions.py`, `boundary_phase.py`, `shared_boundaries.py`, `boundary_evidence.py`)
  - **Problem:** At every cut $j$, changing barcodes currently redraw independently from the global baseline prior $\pi$ ($(1 - r_j)I + r_j \pi$, where $\pi_{\text{CN2}} = 0.80$ and $\pi_{\text{CN3}} = 0.04$). When $m$ carriers share one subclonal event (e.g., 7 G4 barcodes on RBL1 chr1 U01 with $+2.2$ nats each = $+15.4$ nats total) or 30 sparse barcodes share a clonal CNA, each carrier independently pays $\log(r_j \cdot 0.04 / 0.80) < -3.0$ nats, causing $\hat{r}_j$ to collapse to `0.0`.
  - **Design:** Give each segment $s$ (or cut redraw) a Dirichlet-regularized state distribution $q_s \sim \text{Dirichlet}(\kappa \pi)$ profiled jointly with $r_j$ inside `_coordinate_fit`:
    - Concave $K$-state update per segment, preserving $O(B \cdot K)$ complexity without assuming clone labels in advance.
    - Entering a shared altered state at segment $s$ pays the rare-state prior cost **once** as $q_s(k)$ lifts above $\pi_k$, enabling multi-carrier subclonal and sparse-barcode clonal events to pool presence and breakpoint evidence while non-carriers stay unchanged via $(1 - r_j)I$.

---

### 3. Hierarchical / Ancestral-Root Clone Prior in Grouping
- [ ] **Replace independent per-clone diploid priors with a latent cohort-root prior** (`grouping_profile.py`, `clone_grouping.py`, `clone_states.py`)
  - **Problem:** `grouping_profile.py` currently scores each clone $C_m$ independently under $\pi$: $\sum_m \log \sum_k \pi_k \prod_{b \in C_m} L_{b,s}(k)$. Splitting a tumor lineage into sister subclones double-counts $\log \pi(Z_s) \approx -3.9$ nats on **every shared ancestral CNA across the genome** (e.g., $-71.6$ nats across shared chromosomes overpowering $+62.4$ nats of true chr1+chr2 separation between RBL1 G3 and G4). That prior defect was the sole reason the retired `grouping_genomic` needed hard pairwise `incompatible` constraint graphs (which in turn suffered from transitive over-splitting).
  - **Design:** Introduce a latent cohort ancestral/root genotype $Z_{0,s} \sim \pi$ with sparse per-clone divergence $T_\eta(k \mid k_0) = (1 - \eta)\mathbf{1}[k = k_0] + \eta \pi_k$ ($\eta \approx 0.02\text{–}0.05$):
    $$\mathcal{L}(\{C_m\}) = \sum_{s=1}^S \log \sum_{k_0=1}^K \pi_{k_0} \prod_{m=1}^M \left( \sum_{k=1}^K T_\eta(k \mid k_0) \prod_{b \in C_m} L_{b,s}(k) \right) + \log p(\{C_m\})$$
    - **Exact in $O(S \cdot M \cdot K)$** (and extensible to Felsenstein pruning over small bifurcating clone trees for nested evolution).
    - Shared ancestral CNAs are paid for **once** at the root ($\log(1 - \eta) \approx -0.03$ nats instead of $-3.9$ nats per shared segment), letting true focal/arm subclonal divergences split cleanly under a single coherent marginal likelihood with zero hard cannot-link heuristics.
    - Directly yields posterior **clonal vs. subclonal** event probabilities: $\Pr(\forall m,\, Z_{m,s} = k_0 \neq \text{baseline} \mid D)$ vs. $\Pr(\exists m \neq m',\, Z_{m,s} \neq Z_{m',s} \mid D)$.

---

### 4. Gene-Grouped ASE Contamination in Dual Allele Emissions
- [ ] **Group intragenic SNPs with a gene-level ASE outlier mixture** (`model.py`, `joint.py`, `data.py`, `bundle.py`)
  - **Problem:** `allele_terms` treats multiple heterozygous SNPs inside the same expressed gene as independent beta-binomial observations. Cis-regulatory monoallelic expression, imprinting, or promoter methylation in a single high-coverage gene (`TMEM106B` with 331 reads on chr7; `MGMT` with 122 reads on chr10 in RBL1) compounds across intragenic SNPs into $+10$ to $+20$ nats of spurious LOH/imbalance evidence, driving false dual boundaries and false subclonal splits.
  - **Design:** Map SNPs to host genes (intragenic recombination over a gene body is $\approx 0$) and mix each gene's joint allelic likelihood with a **gene-level ASE outlier component** (weight $\epsilon_{\text{ASE}} \approx 0.02\text{–}0.05$, with CN-independent gene allelic ratio $p_g \sim \text{Beta}(1, 1)$ shared across SNPs of gene $g$).
    - Caps the maximum log-likelihood leverage of any **single** gene's allelic skew at $-\log \epsilon_{\text{ASE}} \approx 3\text{–}4$ nats without manual gene blacklists or post-hoc top-3-gene deletion filters, while true multi-gene LOH / `2+1` segments accumulate evidence across genes unimpeded.

---

### 5. mRNA Dosage Attenuation ($\beta$), Diploid-Anchored Reference Re-Fitting, and 4N Ploidy
- [ ] **5a. Calibrate global mRNA dosage attenuation $\beta \in (0, 1]$** (`model.py`, `calibration.py`, `fitting.py`, `workspaces.py`)
  - **Problem:** `CNVModel.depth_folds` hardcodes linear DNA-to-mRNA scaling (`1.50x` for `2+1`, `0.50x` for `1+0`), whereas transcriptional buffering and ambient RNA compress observed scRNA-seq fold changes (e.g., `1.18x` on RBL1 U01 `2+1`, closer to `1.00` than `1.50`).
  - **Design:** Parameterize $\text{fold}_{\text{eff}}(Z) = 1 + \beta(\text{CN}/\text{ploidy} - 1)$ with a weakly informative prior near $\beta \in [0.5, 1.0]$ and fit $\beta$ alongside $(\mu, \alpha)$ in `fit_offset_and_noise` (strongly identified in dual mode where allelic imbalance pins `2+1` and `1+0` segments, and regularized in counts-only mode).
- [ ] **5b. Iterative reference mixture re-fitting on balanced baseline segments** (`reference.py`, `api.py`)
  - **Problem:** `fit_reference` fits normal panel mixture weights across all genes prior to CNA calling; heavy tumor aneuploidy distorts fitted cell-type weights and bleeds into $\rho_g$.
  - **Design:** Support a 1-step outer IRLS / EM update that re-estimates normal panel weights restricted to allelicly balanced (`1+1`) / high-confidence baseline segments, then updates $\rho_g$.
- [ ] **5c. Support `baseline_ploidy = 4` (whole-genome-doubled tumors)** (`model.py`, `total_cn.py`, `ploidy.py`)
  - **Problem:** `estimate_ploidy` already scores `4N` soft votes (`2+2` balanced baseline, `3+1` / `2+1` 3-copy loss with 2:1 HF), but `HaplotypeCNModel` and `TotalCNModel` reject `baseline_ploidy = 4`.
  - **Design:** Extend total-CN and haplotype state catalogues and baseline priors to `baseline_ploidy = 4`.

---

### 6. Standalone Donor-Wide Phase EM + Fast Boundary Search & Uncertainty Propagation
- [ ] **6a. Self-contained donor-wide phase switch EM** (`joint.py`, `phase_paths.py`, `shared_boundaries.py`)
  - **Problem:** `fit_shared_boundaries` previously relied on `phase_paths` transferred from legacy `discover_subclonal` or else integrated phase independently per barcode (losing orientation power on sparse 1–5 cell carriers, e.g. missing 3/7 G4 carriers on RBL1 U01).
  - **Design:** Because all barcodes derive from **one donor genome**, add a fast 1–2 outer-iteration donor Beagle-switch HMM/EM pass ($S_\ell \in \{0, 1\}$) that pools allelic imbalance across carriers on imbalanced segments to produce `PhasePathPosterior` natively inside the shared-boundary workflow.
- [ ] **6b. Change-point focal `add_pair` proposals + warm-started relocation** (`shared_boundaries.py`, `count_boundary_transitions.py`, `boundary_phase.py`)
  - **Problem:** `_BoundarySearch.neighbors` currently proposes `add_pair` on 32 evenly spaced rank indices (risking missed 10–20-gene focal CNAs between grid ranks while spending evaluations on flat diploid pairs) and refits all reset strengths from scratch on every local relocation candidate.
  - **Design:**
    - Generate `add_pair` proposals from fast multi-scale 1D CUSUM / wild-binary-segmentation peaks on precomputed cohort + barcode-centered emissions (keeping a coarse rank grid fallback).
    - Warm-start flanking $r_{-j}$ during `add` / `relocate` (solving only the 1–2 local bisections for screening, running full coordinate polish on top candidates) for a $10\text{–}20\times$ dual-mode speedup.
- [ ] **6c. Propagate boundary relocation uncertainty into segment likelihoods** (`shared_boundary_result.py`, `region_states.py`)
  - **Problem:** Downstream `state_evidence` and `group_clones` condition on point MAP cut indices even when `profiles` show a flat likelihood plateau across sparse gene/SNP gaps.
  - **Design:** Weight segment state log-likelihoods across each cut's `profiles` support window ($\text{softmax}(-\Delta \text{score})$) so boundary location ambiguity naturally widens segment uncertainty at edges.

---

### 7. Separate Subclonal vs. Clonal Evidence Reporting
- [ ] **Distinguish subclonal heterogeneity BFs from reference-backed clonal BFs** (`region_states.py`, `shared_boundary_result.py`, `clone_states.py`)
  - **Design:** With $q_g$-integrated count emissions and the ancestral-root clone model:
    - Report **subclonal heterogeneity BF** from within-cohort contrast + allelic divergence (robust to $\rho_g$ error and using $\rho_g = 0$ genes).
    - Report **clonal alteration BF** requiring multi-gene inlier consistency against $\rho_g$ (after accounting for $\tau_{\text{ref}}^2$ and $\epsilon_{\text{gene}}$) and/or phased allelic imbalance (`2+0`, `2+1`, `1+0`), explicitly flagging counts-only clonal calls in high-mismatch regimes.
