# Statistical Model and Inference

For a prose introduction to the biology, equations and notation on this page, see [How BarcodeCNV reads copy number from RNA](model-walkthrough.md).

BarcodeCNV combines explicit probabilistic observation models with **staged inference** across three modular stages (cutting feedback between stages so a potentially misspecified clone tree cannot pull genomic breakpoints around):

1. **Observation models** for pseudobulked gene expression counts and molecule-collapsed, physically phased haplotype allele counts.
2. **Cohort-shared boundary inference** (`call_boundaries`, built on `fit_shared_boundaries` and `fit_decoupled_dual_boundaries`), which estimates a common nuclear segment partition across all barcodes by penalised marginal likelihood under an exchangeable-barcode (star) approximation.
3. **Two-layer clone-tree grouping** (`subclonal_mixture`), which marginalises gene-level and segment-level biological nuisances (Layer 1) before fitting an unrooted reversible **Felsenstein-1981 (F81) variational-Bayes clone tree** and performing leave-one-out **leaf/clade placement** conditional on the selected breakpoints and partition (Layer 2).

---

## 1. Observation Models

Let $b \in \{1, \dots, B\}$ index lineage barcodes, $g$ index annotated genes, and $\ell$ index heterozygous phased SNP loci. Pooling all cells belonging to barcode $b$ preserves exact single-gene and single-locus sufficient statistics: gene count $y_{bg} = \sum_{i \in b} y_{ig}$, UMI exposure after subtracting measured mitochondrial and other nonprimary counts $L_b = \sum_{i \in b} L_i$, and phased allele counts $(h_{b\ell,1}, h_{b\ell,2})$.

### 1.1 Copy-number state catalogues

A model defines a discrete set of states $s \in \{1, \dots, S\}$ with baseline ploidy $P_0 \in \{2, 3, 4\}$, stationary prior $\pi(s)$ putting weight `baseline_probability = 0.80` on the ploidy-matched baseline state (`1+1` at `2N`, split `0.40`/`0.40` across `2+1` and `1+2` at `3N`, `2+2` at `4N`) and dosage fold $f_s = \max(c_s, 0.1) / P_0$:

- **Counts-only (`TotalCNModel3States`, `TotalCNModel6States`):** the remaining prior mass is shared equally among alternative total copy numbers. `TotalCNModel3States` (default) uses $\{P_0 - 1, P_0, P_0 + 1\}$; `TotalCNModel6States` uses $\{0, 1, 2, 3, 4, 5\}$ at all baselines.
- **Dual (`HaplotypeCNModel1`, `HaplotypeCNModelLarge`):** unordered major+minor haplotype pair $(c_{s,1}, c_{s,2})$ expanded into oriented states $(h_1, h_2)$ and $(h_2, h_1)$ when $c_{s,1} \neq c_{s,2}$, with total copy number $c_s = c_{s,1} + c_{s,2}$ and expected haplotype-1 allele fraction

    $$
    p_s = \frac{c_{s,1} + \varepsilon_{\text{seq}}}{c_{s,1} + c_{s,2} + 2\varepsilon_{\text{seq}}}.
    $$

    - `HaplotypeCNModel1` divides the remaining prior mass equally among alternative unordered configurations. Each asymmetric configuration splits its mass equally between orientations. The default catalogues are listed below with the baseline first.

        | Ploidy | Unordered / oriented | Unordered configurations |
        | --- | --- | --- |
        | 2N | 6 / 10 | 1+1, 1+0, 2+0, 2+1, 5+1, 0+0 |
        | 3N | 9 / 15 | 2+1, 1+1, 2+0, 1+0, 3+0, 2+2, 3+1, 5+1, 0+0 |
        | 4N | 8 / 13 | 2+2, 2+1, 1+1, 4+0, 3+1, 3+2, 5+1, 0+0 |

    - `HaplotypeCNModelLarge` contains all 16 unordered / 28 oriented states with total CN from 0 through 6. It divides alternative mass equally among total copy numbers having alternative configurations, then among those configurations within each total, then among their orientations.
    - At `4N`, copy-neutral allelic imbalance (`3+1`, $f_s = 1.0$) forms a fifth broad class (`cnimbalance`), separate from `4+0` CN-LOH and `2+2` baseline.

### 1.2 Expression depth emission (PLN with outlier mixture)

Given reference gene fraction $r_g$, baseline exposure $E_{bg} = L_b r_g$, shared log offset $\mu$, and inlier log-normal variance $\sigma^2 = \log(1 + \alpha)$, the default **Poisson–lognormal (PLN)** inlier emission integrates latent log-expression noise $\eta \sim \mathcal{N}(0, \sigma^2)$:

$$p_{\text{PLN}}(y_{bg} \mid s, \mu, \alpha) = \int_{-\infty}^{\infty} \operatorname{Poisson}\!\left(y_{bg} \,\middle|\, E_{bg} f_s e^{\mu + \eta}\right) \mathcal{N}(\eta \mid 0, \sigma^2)\,d\eta.$$

Notice that $E_{bg} f_s e^\mu$ is the **latent median** (not arithmetic mean; no automatic $-\sigma^2/2$ shift is applied). To protect against CN-independent transcriptional bursts or poorly matched individual genes, every gene emission is mixed with a broad CN-independent outlier component $p_{\text{out}}(y_{bg} \mid E_{bg})$ centred at the unshifted reference exposure with weight $\pi_{\text{out}}$ (under default `auto`, $\pi_{\text{out}} = 0.30$ for Stage-1 self-reference boundary discovery and $\pi_{\text{out}} = 0.05$ for external references and Layer-1 segment scoring; configurable via `--depth-outlier-probability`):

$$p(y_{bg} \mid s) = (1 - \pi_{\text{out}})\, p_{\text{PLN}}(y_{bg} \mid s, \mu, \alpha) + \pi_{\text{out}}\, p_{\text{out}}(y_{bg} \mid E_{bg}).$$

A Negative Binomial family (`--depth-family nb`) is also supported with the same outlier mixture.

**Numerical integration:** The PLN integral is evaluated in Numba (`core/numerics/quadrature.py`) by mode-centring around the Laplace mode $\hat{\eta}$, transforming $(-\infty, \infty) \to (0, 1)$ via $z = (1 - t)/t$, and applying adaptive 7/15-point Gauss–Kronrod bisection (up to 128 subintervals, relative tolerance $10^{-9}$) with SciPy QUADPACK fallback for any non-converged entry.

### 1.3 Molecule-aware allele counting and physical phase conditioning

For BAM inputs, the native counter records site counts and physical read patterns in one scan. The default human catalogue selects SNPs by population minor allele frequency (at least 1%). The [pooled genotype filters](../guide/inputs-and-preprocessing.md#pooled-genotypes-and-phasing) act on this donor's RNA observations.

Let $R$, $A$ and $O$ be the pooled REF, ALT and other UMI counts at a site, with $D=R+A$. By default, a site is eligible when $D>0$ and $O/(D+O) \le 0.01$. BarcodeCNV calls a heterozygote when $0.10 \le A/D \le 0.90$. Sites with $D\ge 10$ and $A\in\{0,D\}$ enter Beagle as homozygous anchors. All other sites are omitted from the phasing input. Beagle runs with imputation and EM parameter estimation disabled by default. A supplied phased VCF bypasses pooled genotype selection and Beagle.

Molecule counting uses the eligible heterozygotes and physical read patterns (`prep/read_patterns.py`, `prep/molecule_counting.py`, `core/numerics/physical_phase.py`). It separates dosage evidence from information about relative phase.

1. **One dosage vote per RNA molecule:** Within each `(chromosome, cell, UMI, gene)` molecule, any SNP with conflicting base calls across alignments of that molecule is discarded; the remaining alignment covering the most non-conflicting eligible heterozygous SNPs is selected (tie-broken by leftmost locus index, never by allele identity). That molecule contributes **at most one dosage vote** at its leftmost covered SNP, eliminating same-read double counting.
2. **Physical phase conditioning:** Molecules spanning $\ge 2$ eligible SNPs yield copy-state-independent relative parity counts (cis vs trans) with sequencing error probability $\varepsilon_{\text{phys}} = 0.01$. Within each physically linked block of SNPs, these parity factors condition the genetic-map phase-switch prior via exact binary variable elimination, yielding per-step $2 \times 2$ physical phase transition matrices stored in `snps/physical_phase_transitions`.

For boundary calling, clip the state haplotype fraction to $p'_s=\operatorname{clip}(p_s,10^{-6},1-10^{-6})$ (no phased `allele_logit_bias` offset is fitted, because haplotype-1/2 polarity is arbitrary across phase blocks). The two phase orientations use $p_{s,0}=p'_s$ and $p_{s,1}=1-p'_s$. With total depth $n=h_{b\ell,1}+h_{b\ell,2}$ and concentration $\kappa$, the locus contributes the weighted log score

$$\ell_{b\ell}(s,\phi)=q_\ell\log\operatorname{BetaBinom}\!\left(h_{b\ell,1}\mid n,\kappa p_{s,\phi},\kappa(1-p_{s,\phi})\right).$$

Here $q_\ell$ is the heterozygosity weight (`het`): zero removes this locus’s allele evidence and one gives the full beta-binomial score. The gene-island ASE mixture in §3.1 enters later during segment scoring.

### 1.4 Prepared phase and clone-shared phase

The decoupled discovery passes, fixed-cut joint scoring and F81 tree search use the prepared phase process. This includes genetic distance and any measured physical links. These stages integrate phase separately for each barcode. After tree selection, dual tree runs with `shared_phase=True` (the default) integrate a common phase trajectory for each segment, as described below.

### 1.5 Paralog-aware preprocessing (`prep/paralogs.py`)

Before Stage-1 boundary discovery, human GRCh38 bundles (`genome="hg38"`) apply two deterministic paralog safeguards (enabled by default in `PreprocessingOptions`, using bundled Ensembl GRCh38 tables in `src/barcodecnv/data/`):

1. **Tandem-paralog and co-regulated cluster collapsing:** Same-chromosome paralog pairs meeting `paralog_min_perc_id = 25%` and `paralog_max_gap_bp = 1_000_000` bp (`1 Mb`), together with curated co-regulated multi-gene clusters (`HIST1`, `HIST2`, `HLA` class I/II, `IGH`/`IGK`/`IGL`, `TRA`/`TRD`/`TRB`, `KLK`, `VCX`, `MALAT1`/`NEAT1`, bundled in `human_coregulated_clusters_hg38.tsv.gz`), are merged into connected components. Raw UMI counts and reference fractions across each component are summed onto the central member's genomic coordinate while leaving intervening non-paralog genes untouched; `with_reference()` replays the recorded cluster map automatically when external references are swapped later. Collapsing co-regulated tandem arrays into one locus prevents cell-state co-expression across a gene family from mimicking a multi-gene focal CNA.
2. **High-identity paralog and immune-locus SNP masking:** In dual bundles, heterozygous SNPs within `±5_000` bp (`paralog_snp_pad_bp`) of cis or trans paralogs with `≥ 90%` sequence identity (`paralog_snp_min_perc_id`), together with hyper-polymorphic/V(D)J-rearranging immune loci — whole-locus envelopes (`±5_000` bp) for the six dense clusters (`HLA_CLASS_II`, `IGH`, `IGK`, `IGL`, `TRA_TRD`, `TRB`) and per-gene spans (`±5_000` bp) for dispersed `HLA_CLASS_I` (preserving intervening non-HLA MHC housekeeping genes such as `TUBB`/`DDR1`/`VARS2`) — are excluded so cross-mapped paralog reads and somatic V(D)J/HLA hyper-variability do not fabricate allelic imbalance. Non-immune co-regulated clusters (`HIST1`, `HIST2`, `KLK`, `VCX`, `MALAT1_NEAT1`) retain their germline SNPs. When BAM physical read patterns are present, excluded SNPs are filtered before molecule anchoring and physical phase-link construction (`prep/molecule_counting.py`) so molecules spanning an excluded SNP and a retained flanking SNP re-anchor onto the retained site and condition consecutive retained flanking loci directly (preserving exact flanking physical phase transitions across the masked interval without using excluded base calls); for evidence without read patterns, masked `h1`/`h2` counts are zeroed while preserving integer dtypes. Pre-collapse spans of collapsed siblings (`removed_gene_spans`) are preserved so ID-only masks are order-invariant across counts-to-dual upgrades, and merged excluded intervals (`snp_mask_spans`) are persisted in `provenance["paralogs"]` so `infer_clonal_profile()` (callable-homozygosity LOH screening) excludes masked `measured_alleles` sites while keeping the raw catalogue intact for audit. The declared genome selects the resources. Content-addressed channel policies validate reuse and resume.

For mouse GRCm38 (`mm10`) and GRCm39 (`mm39`), only the expression step applies. Both builds use `mouse_tandem_paralogs.tsv.gz` and `mouse_coregulated_clusters.tsv.gz` with gene coordinates from the selected annotation. The mouse clusters include H2 class I and class II genes. Mouse runs use counts only.

---

## 2. Cohort-Shared Boundary Inference

`calling/shared_boundaries.py` partitions each nuclear genomic domain (chromosome or arm, depending on `--centromere-policy`; mitochondrial contigs `chrMT`/`chrM`/`MT`/`M` are excluded by default, and `chrY` is excluded for `XX`/`X0` donors) into a shared set of segments $\mathcal{C} = \{c_1, \dots, c_M\}$ across all $B$ barcodes.

### 2.1 Penalized marginal likelihood objective

Conditional on cut positions $\mathcal{C}$ and per-cut state-reset probabilities $\rho_m \in [0, 1]$, Stage 1 treats barcodes as exchangeable (a star approximation) evolving independently across cuts via a sticky Markov transition at cut $m$:

$$T_m(s \to s') = (1 - \rho_m)\,\mathbb{I}[s = s'] + \rho_m\,\pi(s'),$$

where $\pi(s')$ is the model's stationary state prior. Within each segment, CN state is constant while haplotype phase can still switch along the genetic/physical phase chain (`calling/boundary_evidence.py`, `core/numerics/joint_forward.py`). Summing exact forward marginal log-likelihoods across all barcodes gives the penalized marginal likelihood objective:

$$\mathcal{L}(\mathcal{C}, \boldsymbol{\rho}) = \sum_{b=1}^{B} \log p(\mathbf{Y}_b \mid \mathcal{C}, \boldsymbol{\rho}) - \lambda |\mathcal{C}| + \sum_{m=1}^{|\mathcal{C}|} \log \frac{\operatorname{Beta}(\rho_m \mid a_\rho, b_\rho)}{\operatorname{Beta}(\rho^* \mid a_\rho, b_\rho)},$$

where $\lambda$ is `boundary_penalty` (default `5.0`) and $(a_\rho, b_\rho) = (1, 2)$ by default (`learn_reset_probabilities=True`). With $(a_\rho, b_\rho) = (1, 2)$, the boundary mode lies at $\rho^* = 0$, so the normalised Beta penalty reduces to $\log(1 - \rho_m)$ and shrinks point-estimated reset probabilities $\rho_m$ towards zero. At $\rho_m=0$ all barcodes keep their states; at $\rho_m=1$ each redraws from $\pi$ and may draw its previous state again.

### 2.2 Deterministic search moves

Starting from no cuts, `_BoundarySearch` iteratively evaluates:
- **Single-cut births** across every measured gap,
- **Paired births** across candidate grid pairs (on wide unsplit counts intervals `CountsBoundaryEvidence`, the grid automatically refines to `min(2 * pair_candidates, max(pair_candidates, span // 20))` so ~20-marker spacing is preserved on gene-dense chromosomes without slowing narrow blocks or allele passes; plus multi-scale focal proposals via `focal_candidates` (default 32 in allele-only discovery and 0 otherwise, explicit 0 disables them) and single-marker bracketing pairs on stall),
- **Cut deletions**, and
- **Cut relocations** across adjacent gaps.

Candidate fits run in parallel across `search_threads` and are committed in deterministic proposal order. After convergence, the fitter computes per-cut relocation log-likelihood profiles (`profiles.tsv`), exact barcode $\times$ marker $\times$ state posteriors (`posterior.npz`), and segment state log-likelihoods (`region_evidence/likelihoods.npz`).

### 2.3 Decoupled dual Stage-1 breakpoint discovery

In dual mode (`fit_decoupled_dual_boundaries`), Stage 1 separates breakpoint discovery into two fast channel-specific passes before evaluating the joint dual model:

1. **Step 1a (RNA dosage cuts):** calibrates depth parameters and discovers dosage breakpoints with `TotalCNModel3States`, inheriting `depth_family`, `correlation_length_bp`, `baseline_probability`, and `baseline_ploidy` from the requested dual model.
2. **Step 1b (haplotype allele cuts with gene-island guard):** discovers allelic-imbalance and CN-LOH breakpoints with the dual model on allele counts alone using the prepared phase transitions, including physical links. Each flanking SNP within 25 kb joins its nearest gene island (ties go left). Remaining intergenic SNPs form clusters within each gap, splitting at distances above 25 kb. These clusters participate in omission checks just like genes. Overlapping genes retain individual memberships for omission, including original genes collapsed during RNA preprocessing. Overlapping gene spans form indivisible search units (`allele_gene_units=True`) so cuts cannot bisect a gene, and iterative worst-first leave-one-gene-out (LOGO) pruning (`prune_single_gene_allele_cuts=True`) removes any allele cut whose penalised gain disappears (`logo_removal_gain <= 0`) when omitting a single dominant flanking gene via a phase-preserving pure-phase bridge.
3. **Step 1c (cross-channel merge and joint evaluation):** takes the union of RNA and allele interior breakpoints, matching RNA and allele cuts one-to-one within `500 kb` (maximum cardinality, minimum total distance, so corroborating one end of a narrow `< 500 kb` RNA focal event never erases its opposite boundary) and evaluating midpoints across SNP deserts wider than `5 Mb` between consecutive eligible allele blocks (at least 10 markers each by default). The penalised marginal likelihood must favour splitting over keeping a single state across the gap, summing over all candidate states. With the gene guard active, the gain must also stay positive after each dominant flanking gene is omitted in turn. Without gene annotations, the full-data gain still applies. The joint dual model is then evaluated on the fixed merged partition (with `allele_logit_bias = 0.0`, recording `search = "merged fixed cuts (no joint relocation/deletion)"` and `converged = False` in `search.tsv`). Separating RNA and allele search prevents RNA-vs-allele boundary oscillation on clonal imbalanced arms under self-references whilst keeping full joint RNA + allele evidence on every resulting segment.

---

## 3. Two-Layer Clone-Tree Grouping (`subclonal_mixture`)

Clone grouping (`grouping/segment_evidence.py`, `grouping/subclonal_mixture.py`, `grouping/clone_tree.py`) operates across **all nuclear segments** directly — there is no hard pre-filtering of segments before grouping.

### 3.1 Layer 1: Nuisance-marginalised segment log-likelihoods

For each barcode $b$, nuclear segment $r$, model state $s$, and cohort-shared segment reference-offset quadrature node $\mu_q$ ($q = 1, \dots, Q_\mu$), Layer 1 constructs the marginalised segment log-likelihood tensor

$$\ell_{q,b,r,s} = \log p(\text{RNA}_{b,r} \mid s, \mu_q) + \log p(\text{Alleles}_{b,r} \mid s).$$

**Gene-specific excess variance.** After global calibration, boundary discovery and grouping use the same estimate of excess RNA variance across barcodes. Within each chromosome and barcode we estimate a local log fold change using the median of up to seven eligible neighbouring genes on each side, excluding the target. Eligible genes have expected count at least 0.5. We use log ratios with 0.5 added to each count and expectation, interpolate over gene ranks and leave the expectation unchanged if fewer than five anchors are available. We then scale each gene's adjusted expectations across barcodes to its observed total, giving means $m_{bg}$ for variance estimation only.

With $w_{bg}=1/[(1+m_{bg})^2(1+\alpha)]$, we estimate

$$
v_g=\max\left(0,
\frac{\sum_b w_{bg}[(Y_{bg}-m_{bg})^2-m_{bg}-\alpha m_{bg}^2]}
{2+\sum_b w_{bg}(1+\alpha)m_{bg}^2}\right).
$$

The denominator adds two units of shrinkage towards zero. We cap $\log(1+v_g)$ at 9. The inlier relative variance becomes $(1+\alpha)(1+v_g)-1$. For table reuse we round the change in log standard deviation to steps of 0.15, using standard deviation $\sqrt{\log(1+\alpha)+\log(1+v_g)}$. The Poisson-lognormal location shifts by minus half the increment in log-rate variance to preserve the mean. NB2 uses the updated dispersion at fixed mean. This adjustment applies to barcode centering as well. Outlier and allele emissions retain their own models. A single barcode, unlabelled observations or a pure Poisson model ($\alpha=0$) use no adjustment. A focal CNA confined to unusually variable genes can lose support, and coordinated transcriptional changes can still mimic dosage.

Four biological nuisances are integrated out explicitly using positive-weight quadrature:

1. **Gene-level CN-independent allelic imbalance (ASE outliers, dual mode):**
   Grouping uses explicit annotation when supplied, then a verified source annotation if available, then embedded spans including restored paralogs. Discovery always uses embedded spans including restored paralogs. A full annotation can therefore separate SNPs at additional unexpressed genes. Adjacent heterozygous SNPs overlapping the same merged gene span are grouped into **gene islands** (`_bundle_gene_islands`), and nearby flanking SNPs within `gene_island_pad_bp` (default `25_000` bp) are attached to their nearest gene island without merging distinct neighbouring genes (`allele_intervals`). Remaining SNPs form clusters within each gap using the same distance threshold. Each island $u$ independently enters a CN-independent ASE outlier state with probability $p_{\text{ASE}}$ (default `0.05`), under which the island's haplotype fraction is integrated over $\operatorname{Beta}(0.5, 0.5)$ via $p = \sin^2\theta$ Gauss–Legendre quadrature. Because haplotype phase can switch both within and between islands, exact $2 \times 2$ log-semiring transfer matrices (`_unit_transfer` in Numba) propagate phase across every island in $O(L_r)$ time.
2. **Per-barcode nuclear RNA centering:**
   With `center_barcodes=True`, nuclear segments whose cohort-mean expected count exceeds 20 are retained (`estimate_barcode_nuclear_offsets` in Numba). If at least five qualify, each barcode–segment's log-likelihood profile over $\delta \in [-1.2, 1.2]$ (step `0.05`) is evaluated under the Stage-2 fixed-outlier RNA emission model (`accumulate_rna_xi_grid`, holding the contamination component fixed at unshifted expected counts). For barcode–segments with at least 20 expected UMIs, the sub-grid parabolic mode $\hat\delta_{b,r}$ is extracted, given effective expressed-gene weight $w_{b,r} = \sum_{g \in (b,r)} w_g \frac{E_{b,g}}{1 + E_{b,g}}$, and centered by the segment's $w_{b,r}$-weighted median across barcodes. Weaker segments ($< 20$ expected UMIs in that barcode) are shifted by their cohort-median segment offset and pooled into a single residual log-likelihood curve (weighted by their summed $w_{b,r}$) whenever their combined expected count is at least 20. Each barcode's $w_{b,r}$-weighted median residual across its strong segments and pooled weak residual (centered on the cohort median) scales gene expected counts by $\exp(\hat c_b)$. With fewer than five eligible segments, the offsets are zero.
3. **Per-barcode heavy-tailed regional RNA drift:**
   For each barcode, learn a distribution over drift scales using RNA on **other chromosomes**. The six candidate scales are 0.06, 0.10, 0.15, 0.20, 0.30 and 0.45 by default, scaled proportionally to `rna_drift_sd`. Each uses a Student-$t$ density ($\nu=3$, $|\delta|\le1$) reweighted on the same 81 transformed Gauss–Legendre nodes. We integrate drift separately for each barcode and segment.

   On each training segment, estimate a distribution over the shared reference offset using the other barcodes at baseline dosage and the narrowest scale. Integrate over 135 equally spaced offsets across the configured bound (default ±2), with the truncated normal prior and half weight at each endpoint. For the held-out barcode, average the likelihood over baseline, loss of one copy and gain of one copy with probabilities 0.8, 0.1 and 0.1. This lets actual copy changes compete with excess dispersion. Multiply training likelihoods across the other chromosomes and normalize with equal prior mass per scale. Save the resulting mixture weights for reuse during rescoring.

   At prediction time, broad segments can average out local variation. Count each distinct RNA marker with positive expected expression and positive weight once across all barcodes. With $n_r$ retained markers, base scale $s_0$ and persistent scale $s_\infty=(0.035/0.060)s_0$, use

   $$
   a_r^2=s_\infty^2+(s_0^2-s_\infty^2)\frac{150}{\max(150,n_r)}.
   $$

   This empirical rule keeps the base scale through 150 markers. Replace each component scale $s$ by $\sqrt{s^2-s_0^2+a_r^2}$, retaining its fitted mixture weight. A clipped interval uses its own marker count. Adjacent segments still have independent drift draws, so a redundant boundary can change the evidence.

   Set `SegmentNuisanceOptions(adaptive_rna_drift=False)` for fixed drift. Haploid regions are excluded from training because their loss corresponds to zero copies. A barcode needs informative RNA from at least two other chromosomes to estimate a barcode-wide scale. With less information it uses the baseline component alone. Fits with fewer than three chromosomes, Gaussian drift models and fits with unbounded or disabled reference offsets retain fixed drift. A shared expression programme can still resemble a CNA, especially in counts-only data. The script `scripts/replicated_skew.py` tests this failure mode on both tails of a tonsil expression principal component.
4. **Bounded cohort-shared segment reference offset:**
   Each segment carries a cohort-shared log reference bias $\mu_{\text{ref},r} \sim \mathcal{N}(0, \sigma_{\text{ref}}^2)$ truncated to $|\mu_{\text{ref},r}| \le 2.0$ ($\sigma_{\text{ref}} = 0.20$), integrated on a segment-adapted quadrature grid $\{(\mu_{q,r}, w_{q,r})\}_{q=1}^{Q_\mu}$ shared across barcodes and competing states. With the default bounded spline model the flat mixture uses 11 retained offsets for initialization. The F81 search evaluates RNA once per distinct dosage and segment on a uniform pilot grid with at least 101 points and spacing at most 0.01 log units (401 points by default). It combines tree and data profiles to concentrate Gauss–Legendre nodes near plausible offsets while retaining coverage across the full domain. Quadrature weights use the analytic truncated Gaussian normalizer because nodes concentrated around a narrow likelihood peak can integrate the prior alone poorly. The pilot assumes a 0.02 edge reset probability only for node placement. Scoring fits the branch rates.

   Barcode sweeps and topology updates use 31 nodes. Split and merge comparisons and selection between starts use a common 51-node grid covering the competing profiles. Final scoring and barcode placement use 51 nodes adapted to the winning tree. Within a variational rate fit, a node can skip message passing when its posterior mass upper bound falls below $e^{-30}$. The bound is updated each iteration so the node can return. Post-grouping `call_clone_states()` and `compose_clone_states()` stream the uncompressed fine grid when prepared evidence is available.

### 3.2 Layer 2: Unrooted F81 variational-Bayes clone tree

Given a partition of barcodes into $K$ clones with pooled per-clone segment log-likelihoods

$$L_{q,r,c,s} = \sum_{b \in \text{clone } c} \ell_{q,b,r,s},$$

the default `structure="tree"` model places clones on an unrooted tree $T = (V, E)$ containing:
- $K$ observed clone nodes $0, \dots, K-1$ (allowed to sit either at leaves or as living internal ancestors when a daughter buds off an extant clone), and
- optional unobserved ancestral (Steiner) nodes $K, \dots, N-1$ of degree $\ge 3$.

Along each undirected edge $e = (u, v)$, segments independently inherit their parent state with probability $1 - \varepsilon_e$ or reset to a draw from the stationary state prior $\pi$ with probability $\varepsilon_e \sim \operatorname{Beta}(\alpha_e, \beta_e)$ (default $\alpha_e = 0.50, \beta_e = 50.0$):

$$P_e(s \to s') = (1 - \varepsilon_e)\,\mathbb{I}[s = s'] + \varepsilon_e\,\pi(s').$$

Because this Felsenstein-1981 kernel satisfies detailed balance $\pi(s) P_e(s \to s') = \pi(s') P_e(s' \to s)$, the marginal likelihood and variational ELBO are **strictly invariant to root choice** (Felsenstein's pulley principle). Reversibility is a deliberate root-invariant approximation (it does not enforce LOH irreversibility).

**Exact $O(Q R E S)$ belief propagation & CAVI:**
Augmenting each edge–segment transition with a latent binary reset indicator $r_{e,r} \sim \operatorname{Bernoulli}(\varepsilon_e)$ renders the Beta–Bernoulli updates conjugate. Mean-field coordinate ascent variational inference alternates between:
1. Exact upward–downward F81 message passing in Numba (`f81_bp_step`), yielding segment marginal log-likelihoods, clonal vs subclonal segment posteriors conditional on the cut set and partition, and expected edge reset counts $\hat{m}_e = \sum_r \mathbb{P}(r_{e,r} = 1)$, and
2. Conjugate Beta updates $q(\varepsilon_e) = \operatorname{Beta}(\alpha_e + \hat{m}_e,\; \beta_e + R - \hat{m}_e)$ using digamma expectations $\mathbb{E}[\log \varepsilon_e]$ and $\mathbb{E}[\log(1 - \varepsilon_e)]$.

Topology search (`optimize_topology`) and partition search (`fit_f81_clone_tree`) explore single-barcode moves, two-way clone splits seeded by single-segment likelihood contrasts at a common reference offset, pairwise merges, subtree prune-and-regraft (SPR), and Steiner node insertion/collapse, scored by the variational ELBO plus a Chinese-Restaurant-Process-like partition prior (`concentration = 0.2`, `size_prior_weight = 1.0`, contributing $\log \gamma$ per clone plus $\sum_c \log \Gamma(n_c)$). Setting `structure="flat"` replaces the tree with an exchangeable clonal-vs-subclonal mixture across clones.

After comparing starts, the tree search runs one additional split scan with either fixed or adaptive reference quadrature. For each observed parent, estimate its MAP offset and state per segment. For every contiguous span within a chromosome and each possible common alternative state, rank barcodes by their summed log-likelihood improvement. At each daughter size, the highest scoring subset is the corresponding prefix. Include the partition prior change, keep the best positive subset per span and test up to ten distinct subsets per parent. The full genome-wide score compares each candidate against the incumbent on a common offset grid with refitted branch rates. If one improves the score, restart ordinary search from the best split and compare the incumbent, split and refined trees on a single final grid. No segment boundaries or copy states are constrained by the proposed span.

The adaptive search then revisits single-segment splits with a restricted barcode sweep. For each parent with at least four barcodes, it ranks up to ten distinct proposals by the full score difference on paired grids. Even if all proposals lose, the best can seed one trial sweep. Only barcodes originally in that parent may move, using the ordinary reassignment, budding and singleton removal rules. Each resulting tree competes with the same incumbent on a common 51-node grid with refitted rates. The search accepts at most one improvement. If it accepts a proposal, it runs one topology optimisation at fixed membership. The new topology must beat the accepted tree on a common 51-node grid with refitted rates.

An adaptive pass tests whether a different attachment makes a regional split worthwhile. For each eligible parent, the search regenerates the single-segment proposals on the current tree. For each proposal, it inserts an unobserved ancestor on each original edge incident to the parent in turn and attaches the proposed daughter to that ancestor. This allows the two groups to share an ancestor even when attaching one directly to the other would lose score. All attachments of a given split reuse the same pooled likelihoods. The search accepts at most one additional split, using the largest improvement over the incumbent on paired grids with refitted branch rates. A one-group tree has no incident edge and skips this pass.

**Focal refinement with clone peers.** After ploidy selection, adaptive trees with fitted RNA drift can test one more regional split. For each parent with at least four barcodes, let $X_{br}$ and $E_{br}$ be summed observed and expected expression over retained genes before barcode centring. For each target chromosome, use only segments on other chromosomes. Predict each member from its peers in the parent using

$$
U_{br}=E_{br}\frac{0.5+\sum_{i\ne b}X_{ir}}{0.5+\sum_{i\ne b}E_{ir}},
\qquad M_{br}=U_{br}\frac{0.5+\sum_r X_{br}}{0.5+\sum_r U_{br}}.
$$

Pool the absolute log residuals $|\log((X_{br}+0.5)/(M_{br}+0.5))|$ with $M_{br}\ge50$ and $X_{br}>0$. Multiply their median by $1.4826$ and an empirical safety factor of $1.25$. Bound this target $a$ below by 0.020 and above by the configured base scale $s_0$. Missing estimates leave the segment scale unchanged. Use the smaller of $a$ and $a_r$ once in the predictive scale formula above. Only parents with a reduction on at least one chromosome generate proposals, with at least two barcodes on each side. Direct daughters and hidden-ancestor attachments compete against the incumbent under the same frozen scales. The largest positive improvement wins. Rejection retains the original fit. An accepted change carries its calibration into downstream scoring.

This is an empirical refinement. The provisional grouping uses the whole genome, so holding out a chromosome during scale estimation does not provide independent validation of a split. Mixed cell types can still produce expression-driven subdivisions.

In eligible dual fits, shared-phase refinement then compares local rearrangements and contractions.

When `baseline_ploidy_grid` is omitted, Layer 1 evaluates segments directly at the model's native `baseline_ploidy` ($2\text{N}$, $3\text{N}$, or $4\text{N}$) without double-shifting depth folds.

### 3.3 Clone-shared orientation on the fitted tree

An imbalanced state has two possible orientations. Split its stationary mass equally between the two and let the F81 copy mechanism preserve the orientation. The sum over signs recovers the original unordered prior. Within a segment each barcode inherits its clone's oriented state. A single phase chain $H$ maps those orientations onto the measured haplotypes. For each evidence unit, let $I$ denote the inherited state likelihood, $O$ the product of barcode-specific ASE likelihoods and $M$ a local regulatory likelihood. With ordinary ASE probability $e$ and regulatory probability $p$, the unit contributes

$$ (1-e)(1-p) I + e O + (1-e)p M. $$

The last two terms are independent of clone membership and share a single outlier flag in the phase calculation.

The local regulatory likelihood averages two possible patterns with equal prior weight per unit, $M=(M_{\rm pair}+M_{\rm symmetric})/2$. This splits the existing probability $p$ between the patterns. A local phase path is shared across barcodes in both cases.

* In $M_{\rm pair}$, draw two oriented allele profiles independently from the catalogue prior. Each barcode draws one of the two profiles using a common mixing proportion with a uniform prior. This allows two different degrees of skew.
* In $M_{\rm symmetric}$, draw one unequal-copy pair from the catalogue prior conditional on imbalance, pooling both orientations. Each barcode can be balanced or favour either haplotype at that same skew magnitude. Integrate the three proportions with a $\mathrm{Dirichlet}(1,1,1)$ prior. Equivalently, the balanced proportion has a $\mathrm{Beta}(1,2)$ prior and the two directions divide the remainder uniformly. If the catalogue lacks either balance or a positive-mass unequal pair, only $M_{\rm pair}$ is used.

Both likelihoods use the same phase paths. For $n$ informative barcodes in a unit, each proportion integral uses $\min(\lceil(n+2)/2\rceil,\lceil3\sqrt{n+1}\rceil)$ Gauss–Legendre nodes. The first order integrates the degree-$n+1$ polynomial exactly up to rounding. The second limits cost for larger units. The symmetric model uses the product of two such rules.

The implementation sums local phase paths through five informative loci and uses 96 importance samples for longer units. The sampler allocates equal draws to the phase prior, two shared imbalance profiles and a proposal that allows opposite barcode orientations. For the last proposal, the barcode with the largest sum of absolute phase log-likelihood differences seeds a Viterbi path. Each barcode then selects its own best oriented state on that path. These states guide sampling only. Importance weights use all four proposals, and the target integrates over regulatory patterns, profiles and proportions.

By default $p=0.05$ on shared-phase dual trees. After initial fitting, adaptive trees consider contracting one edge between observed groups, or both edges of two leaves joined at a degree-three hidden vertex. The contraction preserves the other incident branches. For the current partition and each candidate contraction, we score the starting topology and distinct trees reachable by a local branch move. A detached branch can attach to an adjacent node or to a new fork on an incident edge. When detaching from a hidden junction it can also move through an adjacent observed node to its next neighbour. We suppress redundant hidden nodes and identify equivalent arrangements by their edge splits. We refit the ordinary variational rates and include the partition prior for each tree. Conditional on those rates we replace the additive allele contribution by a shared-phase marginal, using the same phase and outlier trajectories for all candidates. A guide configuration contributes an exact trajectory integral to a contracted tree when the joined groups have the same oriented state. Its state prior is recomputed on that tree.

For each sampled segment, contraction scoring uses 128 final draws. It retains up to 64 distinct configurations with the highest integrated mass on the current tree across initialisation and both pilot rounds. These supplement the final pilot’s baseline, copy and exploratory configurations. Equivalent configurations under a simultaneous phase reversal contribute only once.

The shared-phase offset grid covers both the ordinary likelihood peaks and those predicted by compatible guide configurations on each tree. All candidates use the same grid within a segment. The shared-phase score selects the best topology for each partition. If a contraction improves on the best unmerged topology, we apply the best contraction and repeat. Otherwise we retain the best unmerged topology and stop. This bounds the number of rounds by the initial number of observed groups. The comparison maximises over the local candidates and does not integrate over topology uncertainty. Placement and post-placement state scoring use the mixture on the resulting tree. [Options and scope](../guide/running-and-outputs.md)

For an oriented vector of observed states $x$ and a trajectory $h$ containing phase and ASE indicators, the weight factors into the phase and ASE measure, the inlier allele likelihood, and an RNA-weighted tree prior. Conditional on $x$, a binary HMM integrates the trajectory. Conditional on $h$, F81 pruning sums over all states and ancestral nodes at each reference offset. The implementation sums trajectories directly for up to four informative markers, and sums states directly for a single clone. Otherwise, conditional HMM draws use guides from RNA and independent allele configurations, followed by two 256-draw pilot rounds. Placement and post-placement state scoring use 512 separate final draws. Importance weights use the actual stratified mixture proportions and account for simultaneous sign reversal. The sampled contribution of each guide is replaced by its exact integral, including for barcode moves. Other states remain in the F81 sum. The approximation has Monte Carlo error even with a deterministic seed. The `exact` column refers to this integration conditional on the fitted tree and numerical grids.

For edge $e$ let $p_e$ be its fitted reset probability, $C_e$ the event that the copy mechanism was used, and $Z$ the marginal evidence. Since copying and resetting to an identical state are distinct, the per-segment contrast is

$$J_e(Y)=\log Z(Y;p_e)-\log Z(Y;0)
=\log(1-p_e)-\log P(C_e\mid Y;p_e).$$

The two edge diagnostics are $J_e(Y_{RNA},Y_{AF})$ and $J_e(Y_{RNA},Y_{AF})-J_e(Y_{RNA})$. Both evaluations hold the other edges, offset grid and priors fixed. Sum over all included segments for the edge totals. These contrasts are conditional on tree selection and have no calibrated decision threshold. The separate `allele_log_bf` diagnostic and optional edge contraction retain their existing definition.

### 3.4 Conditional leave-one-out leaf and clade placement

Sparse barcodes may lack enough reads to resolve sister clones while still strongly supporting a deeper ancestral branch. Conditional on the selected breakpoints, partition, and tree topology, every barcode $b$ is evaluated **leave-one-out from its clone pool** (removing $b$'s likelihoods from its fitted clone) against every clone $c$ without a clone-size prior (`tree_clade_placement`):

For clone-shared phase, compare the integrated evidence after inserting the barcode at each destination. The common deleted-barcode denominator cancels. A tree traversal propagates the deletion through conditional transitions, and the phase corrections recompute the affected units for each distinct destination state.

Write $s_c$ for the leave-one-out predictive log score of clone $c$, $c_* = \arg\max_c s_c$, $s_* = s_{c_*}$, and $t = \log(\text{placement\_odds})$ (default $\log 10$). For any non-empty proper subset of clones $A \subset \{1, \dots, K\}$, define its total predictive log-odds under a uniform prior over clones, its size-adjusted log Bayes factor, and its unified placement margin:

$$\Delta_{\text{mass}}(b, A) = \operatorname{logsumexp}_{c \in A} s_c - \operatorname{logsumexp}_{c \notin A} s_c, \qquad \Delta_{\text{BF}}(b, A) = \Delta_{\text{mass}}(b, A) - \log\frac{|A|}{|A^c|}, \qquad \Delta(b, A) = \min(\Delta_{\text{mass}}(b, A), \Delta_{\text{BF}}(b, A)).$$

1. **Single clone ($|A| = 1$).** For a single clone $A = \{c_*\}$, $\Delta_{\text{BF}} = \Delta_{\text{mass}} + \log(K - 1) \ge \Delta_{\text{mass}}$, so $\Delta(b, \{c_*\}) = \Delta_{\text{mass}}(b, \{c_*\}) = s_* - \operatorname{logsumexp}_{c \neq c_*} s_c$. If $K = 1$ or $\Delta(b, \{c_*\}) \ge t$, assign the barcode to $c_*$. Using the same $\min(\Delta_{\text{mass}}, \Delta_{\text{BF}})$ standard for leaves and clades guarantees that single-clone placement never accepts weaker odds against the combined alternatives than a clade containing that leaf.
2. **Clade ($2 \le |A| \le K - 1$).** Otherwise form the pairwise credible set $C_b = \{c : s_* - s_c \le t\}$ (containing at least $\{c_*\}$), search all proper tree bipartition sides $A \supseteq C_b$ satisfying $\Delta(b, A) \ge t$, and report `status="clade"` with the smallest qualifying clade $A$ (breaking ties by larger $\Delta(b, A)$); requiring both $\Delta_{\text{mass}}$ and $\Delta_{\text{BF}}$ prevents either accumulated outside mass or oversized $(K-1)$ clades from bypassing abstention.
3. **Abstention.** If no containing bipartition side qualifies, report `status="abstained"`. Both clade placement and abstention leave the barcode without a single-clone assignment (`group=0` in `groups.tsv`; abstained rows record `clade` $= C_b$ and the fallback margin of the smallest containing bipartition side). In `groups.tsv`, `log_margin` records the pairwise gap $s_* - s_{(2)}$ whilst `clade_log_margin` records the unified $\Delta(b, A)$ margin.

In dual mode, every edge in `result.tree_edges_table()` is also annotated with split-level allelic corroboration (`n_diff_segments`, `n_supported_segments`, `n_rna_only_segments`, `n_opposed_segments`, `allele_log_bf`, and `allele_support`), computed by contrasting the pooled allele-only log-likelihoods of the two bipartition sides under their differing MAP states against a shared state across all separating nuclear segments. Each differing nuclear segment is scored individually (`allele_supported` for $\Delta_{\text{AF}} \ge 2.0$, `allele_opposed` for $\Delta_{\text{AF}} \le -2.0$, `rna_only` in between) and aggregated across the edge under a strictly monotone rule: an edge is `allele_supported` when total `allele_log_bf` $\ge 2.0$ or when at least two segments are supported and supported segments outnumber opposed segments (`n_supported_segments >= 2` and `n_supported_segments > n_opposed_segments`); it is `allele_opposed` when total `allele_log_bf` $\le -2.0$ and `n_supported_segments == 0`; and `rna_only` otherwise (or `counts_only` in counts mode). For cohorts with strong transcriptional heterogeneity, an opt-in helper `result.collapse_unsupported_edges(min_allele_log_bf=2.0)` (or `drop_statuses=("allele_opposed",)`) iteratively contracts unsupported edges (absorbing Steiner nodes when contracted into a single observed clone, or merging observed clones when separated by a contracted edge) and re-evaluates F81 branch parameters, leave-one-out placements, and diagnostics on the contracted tree.

---

## 4. Clone-Level Consensus Calling (`call_clone_states`)

Given an established grouping, `grouping/clone_states.py` uses the fitted shared-phase tree on included dual autosomes with final assignments and otherwise pools member likelihoods inside each clone (testing between-barcode member conflicts inside a clone via leave-one-out conditional score threshold `conflict_bf = 10` on `log_bf_independent_vs_shared`) and maps intervals onto overlapping GENCODE gene spans (`gene_table()`, `annotated_table()`). In dual mode, every assessed clone–segment row also reports `independent_phase_allele_log_bf` (the pooled allele-only log-likelihood ratio between the called state and the ploidy baseline across that clone's member barcodes) and `independent_phase_allele_support` (`allele_supported` when `independent_phase_allele_log_bf` $\ge 2.0$ nats **and** the leave-one-island-out minimum allele log-BF across active evidence units remains strictly positive, $> 10^{-6}$, preventing a single cis-ASE or monoallelically expressed gene island from driving allele support; `allele_opposed` for $\le -2.0$ nats; `rna_only` otherwise; `balanced_state` when the called state has the same expected allele balance as baseline such as `2+2`; `baseline`, `haploid_region`, `unassessed`, or `counts_only`).

For region $r$, let $p_{grs}$ be the final marginal posterior probability of reported state $s$ for clone $g$ with assigned barcodes. On haploid regions we first sum probabilities over catalogue entries with the same physical copy number. The event that every clone has state $s$ is contained in each individual clone's event. Summing over mutually exclusive shared states gives

$$
P(\text{at least two clone states differ}\mid Y)
\;\ge\; L_r = 1 - \sum_s \min_g p_{grs}.
$$

This lower bound requires no assumption of independence between clones. It is zero for fewer than two assigned clones. Eligible grouping regions with $L_r \ge 0.5$ qualify for the subclonal table and subclonal composition. The fitted tree's `segment_subclonal_probability` measures edge resets, including redraws of the same state, and remains a fit diagnostic.

With cohort self-reference, `call_clone_states()` suppresses other regions by default (`state = None`, `conditional_support = NaN`). The clonal HMM may supply a supported background during composition. An external reference or `allow_self_ref_clonal=True` permits assessment of common states without changing the subclonal criterion. The separate `cohort_table()` likelihood comparison suppresses absolute common-state statistics under self-reference.


---

## 5. HF Ploidy Soft Voting (`estimate_ploidy`)

During dual preprocessing (`prep/ploidy.py`), genome-wide phased SNPs are binned into 100 Mb windows, phase-aligned across barcodes, and cell-bootstrapped (128 replicates per barcode). Window haplotype-frequency modes are compared against expected allele-ratio manifolds for diploid (`2N`), triploid (`3N`), and tetraploid (`4N`) baselines to produce soft genomic votes (`2N`, `3N`, `4N`, `abstain`). These votes are explicitly reported as an **advisory diagnostic**, not calibrated ploidy probabilities, and never silently override `--baseline-ploidy`.

---

## 6. Exploratory Clonal HMM and Composition (`calling/clonal_hmm.py`)

`infer_clonal_profile()` models the fraction of tumour cells detecting each gene to propose candidate clonal copy-number segments without requiring a matched external normal expression reference (whilst optionally shrinking an attached or supplied external reference when informative). The biological basis for cross-cell gene detection as a dosage signal follows [Stamoulis et al. (*Nature Communications*, 2019)](https://doi.org/10.1038/s41467-019-12273-8), who showed in human trisomies that dosage increases for low-to-average expressed genes manifest primarily through a larger fraction of cells expressing each gene; [Sievers et al. (*Nature Communications*, 2026)](https://doi.org/10.1038/s41467-026-74318-z) previously used per-cell 200-gene moving averages of binary detection calibrated against normal reference cells. By contrast, BarcodeCNV aggregates detection **across tumour cells per gene**, calibrates detection to mean UMI abundance via a dataset-fitted Negative Binomial model, and uses the tumour's own autosomal gene distribution as an internal baseline:

1. **NB-inverted detection emission (reference-free):**
   Fits a global Negative Binomial dispersion $\hat{r}$ linking active-gene detection fraction $p_g = P(X_{gc} > 0)$ to mean UMI counts across autosomal active genes ($p_g \ge p_{\min}$, where `min_cell_fraction=None` automatically adapts to per-cell UMI depth and cohort size as $\operatorname{clip}(\max(100 / N_{\text{cells}},\, 0.10 \cdot L_{\text{med}} / 10\,000),\, 0.03,\, 0.10)$ — matching a constant $10\text{ CPM}$ ($10^{-5}$) expression tier so shallow large cohorts retain the same biological expression tier without introducing small-cohort binomial noise), inverts $p_g = 1 - (1 + \lambda_g / \hat{r})^{-\hat{r}}$ to the burst-insensitive log capture rate $u_g = \ln(\hat{r}((1 - p_g)^{-1/\hat{r}} - 1))$, and scores copy-number fold $f_s = c_s / P_0$ via the left-truncated Normal log-density above $u_{\min}$. The baseline maximum-likelihood fit constrains $(u_{\min}-\mu_0)/\sigma_0\in[-2,2]$ and $\sigma_0\in[0.2,4]$. When a bound is active, the caller relaxes it and flags segments in which any assessed gene changes state (`bound_sensitive`); in counts-only `reference_free` mode, a non-baseline segment is downgraded back to `neutral` when the relaxed fit decodes every assessed gene as `neutral` or gives strictly greater mean per-gene relaxed posterior support to `neutral` than to the original state (reporting that per-gene mean across the original interval and retaining ties symmetrically; `n_bound_sensitive_downgraded`), whilst primary `neutral` segments are never promoted to CNAs. Whole-genome doubling ($2\text{N}$ vs $4\text{N}$) remains unidentifiable without an external reference; in dual mode, forward log-evidence selects between `2N` and `3N` baselines automatically. In counts-only mode, `baseline_ploidy=None` always defaults to `2N` (`loss=1`, `neutral=2`, `gain=3`, plus `amp=6` when `shrunk_external` is active) and never auto-infers `3N`; passing explicit `baseline_ploidy=3.0` (e.g. `--baseline-ploidy 3`) opts into a `3N` ladder (`loss=2`, `neutral=3`, `gain=4`, plus `amp=9` when `shrunk_external` is active) with segment-level caveats flagging that absolute ploidy and CN-LOH remain unverified without allele evidence (and flagging housekeeping-rich `chr22` under reference-free counts-only inference).
2. **Callable-homozygosity LOH and phased gene-unit alleles (dual mode):**
   Retained heterozygous SNPs and pre-filter catalogue sites from `PreparedDualEvidence.measured_alleles` (pooled depth $\ge 15$) are mapped to active genes via an exact sorted interval lookup with prefix-maximum end bounds (`_map_positions_to_genes`), handling unsorted and nested gene spans deterministically. Each active gene with $c_g > 0$ callable sites contributes a capped Bernoulli emission $P(\ge 1\text{ het} \mid c_{\text{eff}}) = 1 - (1 - q)^{\min(c_g, 4)}$ contrasting baseline heterozygosity $q_{\text{het}}$ against $q_{\text{loh}}$; genes with zero callable sites emit strictly `0.0`, and density-based LOH is disabled when `measured_alleles` is absent so missing SNP coverage never fabricates LOH. Retained representative SNPs add phased Beta-Binomial emissions with a `Beta(0.5, 0.5)` ASE-outlier floor. When BAM-derived `physical_phase_transitions` are present, `_build_gene_phase_transitions()` composes exact $2 \times 2$ Chapman–Kolmogorov transition products between consecutive allele-bearing active genes (preserving cis/trans physical phase links, falling back to genetic distance where absent, and resetting 50/50 across centromeres) across both HMM decoding and the regional reference-offset Bayes-factor check (`metadata["physical_phase_used"]`). Adjacent decoded segments share a single ordered interior TSS-midpoint breakpoint so segment spans are strictly non-overlapping while preserving intergenic and centromeric gaps.
3. **Empirical-Bayes shrunk external reference and regional offset test:**
   When an external reference is available (including one preserved prior to an automatic `reference_mode="auto"` `self_fallback`, whilst explicit `reference_mode="self"` remains `reference_free`), a heavy-tailed $\text{Student-}t_4$ regression $u_g \sim \beta_0 + \beta_1 \ln r_g^{\text{ext}}$ ($\beta_1 \in [0, 1]$, effective residual-scale floor `min_ref_residual_scale = 0.25`) shrinks informative references and falls back smoothly to `reference_free` on noise. In counts-only `shrunk_external` mode, the HMM uses a 4-state ladder including high-level amplification (`amp`, `3.0×` fold) with default `switch_penalty = 7.0` (`20.0` in dual mode). Every non-baseline shrunk-reference segment is compared against a shared regional reference-offset null hypothesis $\delta_{\text{ref}} \sim \mathcal{N}(0, 0.5^2)$ via the exact selection-conditioned chain rule $p(a_u \mid a_u \ge u_{\min}, \Delta_k)\, p(u_{\text{pred}} \mid a_u, \Delta_k + \delta_{\text{ref}})$, reverting panel-only offsets back to baseline and exposing `obs_dosage_ref_free`, `ref_free_state`, `log_bf_cna_vs_ref_offset`, and `ref_dependent_call`.
4. **Per-barcode ancestral corroboration:**
   Every clonal segment (baseline and altered) is scored independently per barcode across all states using the matching NB-detection, phased-allele, and callable-site likelihoods. A universal shared state $k$ is compared against a shared-background-with-exceptions alternative where a fraction $f \sim \operatorname{Beta}(1, 1)$ of barcodes draw an alternative state $j \neq k$ (conditioned on $\ge 1$ exception, integrated by Gauss–Legendre quadrature). Cohorts with a single barcode or segments with $< 2$ informative barcodes are marked `corroboration_status = "unassessed"` (`ancestral_supported = False`).
5. **Explicit composition (`compose_clone_states`):**
   Constructs an exact 0-based half-open partition of clone-state intervals against `clonal_profile.segments` (retaining uncovered gaps as `unassessed` and re-scoring clone posteriors per piece when a varying region straddles a clonal breakpoint). Under cohort self-reference (`anchor_subclonal_to_clonal=True`), self-reference fractions are de-biased by dividing by `expected_fold` on genes inside non-baseline clonal HMM segments that either pass ancestral corroboration (`ancestral_supported=True`) or retain a strict majority of supporting informative barcodes (`n_barcodes_supporting > n_barcodes_conflicting` and `2 * n_barcodes_supporting > n_barcodes_informative`, `bound_sensitive=False`) with cohort `obs_dosage` strictly closer in log-space to `expected_fold` than to `1.0` — restoring absolute diploid baselines on subclonal events occurring atop a clonal alteration (e.g. `2+1 -> 1+1`) without touching near-diploid minority-subclonal regions. Composition inherits the grouping's baseline ploidy (`2N`/`3N` for both dual and opt-in counts-only) and validates that any supplied `clonal_profile` matches both the grouping's evidence kind and baseline ploidy, raising `ValueError` on unsupported ploidies (e.g. `4N`) or mismatches. Unassessed clone rows are still filled (`call_source = "clonal_hmm"`) only when `ancestral_supported` is `True`; rejected pooled candidates remain `unassessed` whilst preserving `clonal_background` and `clonal_support`. Clonal-LOH ladder conditioning is opt-in (`enforce_clonal_loh=False`), preserves `raw_loh_mass` and `loh_conflict`, vetoes forcing whenever `raw_loh_mass < 1e-3` or corroboration/allelic status fails, and propagates uncertainty in the clonal LOH posterior when applied.

---

## Next

- [Depth Calibration and Reference Fitting](calibration-and-reference.md) — joint $(\mu, \alpha)$ optimization, reference mixture models, and automatic self-reference fallback.
- [Architecture and File Formats](architecture-and-formats.md) — subpackage layout, Numba kernels, HDF5 `barcodecnv-bundle-v1`, and `stage.json` schemas.
