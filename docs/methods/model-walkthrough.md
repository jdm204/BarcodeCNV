# How BarcodeCNV reads copy number from RNA

Imagine following a family of tumour cells through several divisions. One daughter acquires an extra copy of a chromosome arm. Her descendants inherit it. The number of DNA copies in that region is its **copy number** (CN), and the gain is a **copy-number alteration** (CNA). In a DNA assay we could look for the extra DNA itself. In single-cell RNA sequencing we see its possible consequences. Several neighbouring genes may contribute more RNA, and the two inherited copies of the chromosome may contribute unequal numbers of transcripts. Either observation has other explanations. A cell can turn on a programme of genes, and a gene can preferentially express one of its two copies. What makes a DNA change plausible is agreement across genes, across types of measurement and across related cells.

A lineage-tracing experiment adds one observed fact about relatedness. Cells inherit a short sequence called a **lineage barcode**. We can pool these cells before asking which parts of their genomes look alike. Different barcodes can carry the same alteration, for example if it already existed in several cells at labelling. Conversely, an alteration arising after labelling can occur in only part of a barcode family. BarcodeCNV uses the barcode family as its smallest unit for copy-number discovery. A mixed family can therefore give an intermediate or poorly fitting signal. A **clone** in the output is an inferred group of barcodes sharing a copy-number profile at the resolution of the assay.

We will follow two alterations in a near-diploid example. One chromosome arm has a third copy in several families. On another arm, a subset of these families retains two copies, both derived from the same homolog. The first event can affect RNA quantity and allelic balance. The second can be almost invisible in RNA quantity. Later we will consider a third possibility, an alteration present in every family, which changes what it means to measure a gain against the cohort itself.

The method makes two different partitions. First it divides the **genome** into intervals whose copy number could be constant. Then it divides the **barcodes** into groups whose profiles could be shared. A barcode can agree with another on the first arm and disagree on the second. Only after comparing the intervals together can the model decide whether the families belong to the same clone. The [notation map](#a-notation-map-for-reading-the-methods) at the end lets you look up a symbol when you return to the technical reference.

## 1. From a cell to a barcode observation

An RNA molecule can produce many sequencing reads. A unique molecular identifier (UMI) lets the assay count distinct captured molecules. The cell identifier tells us which cell's library supplied a molecule. The lineage barcode tells us which cells to pool. Consider one donor at a time so that all families share the same inherited genetic background. Human GRCh38 supports expression and allele evidence together, called **dual** mode. The expression-only **counts** model also supports mouse mm10 and mm39.

Start with one measured number. Write $y_{ig}$ for the UMI count of gene $g$ in cell $i$. The subscripts answer “which cell?” and “which gene?” Write $L_i$ for the cell's total gene-expression UMIs across the whole assay. If two cells with the same lineage barcode have 3 and 7 UMIs for a gene and 4,000 and 6,000 UMIs overall, their pooled values are 10 and 10,000. For a barcode $b$ the general calculation is

$$
y_{bg}=\sum_{i\in b}y_{ig}, \qquad L_b=\sum_{i\in b} L_i .
$$

The summation sign means add the entries for the cells belonging to $b$. This sum of raw counts is a **pseudobulk**. $L_b$ is its **exposure**. A barcode sequenced twice as deeply has twice the opportunity to supply a molecule even if its genome is identical. If the matrix has been restricted to selected genes, the original whole-assay totals still belong in $L_i$. Otherwise the exposure changes simply because someone chose different columns to retain.

A second kind of observation is possible at a single-nucleotide polymorphism (SNP). If one inherited chromosome has an A and the other a G, the donor is **heterozygous** there. A transcript carrying that position can distinguish the two chromosome copies, or **homologs**. Phasing tells us which variants along a chromosome travel together on the same inherited copy, a **haplotype**. Call the site $\ell$ (lowercase ell) and the two labels H1 and H2. Then $h_{b\ell,1}$ and $h_{b\ell,2}$ are the pooled molecule counts assigned to the two haplotypes. Their sum $n$ is the allele-informative depth at that site. Most captured molecules need never overlap a heterozygous SNP. $n$ and $L_b$ measure very different opportunities.

The code keeps individual genes and allele sites after pooling. Ten affected genes with modest changes contain different information from one highly expressed gene with the same total excess. It also retains cell-level data for questions that need it later, especially the fraction of cells detecting each gene. [Inputs and preprocessing](../guide/inputs-and-preprocessing.md)

## 2. What would one extra copy predict?

A **state** is a proposed DNA configuration at a genomic position. Let $s$ index one of the $S$ permitted states. Let $P_0$ be the usual number of chromosome copies in this analysis, called the baseline ploidy. In our example $P_0=2$. The shorthand 2N means diploid, 3N triploid and 4N tetraploid. Write $c_{s,1}$ and $c_{s,2}$ for the copies of the two homologs in state $s$, and $c_s=c_{s,1}+c_{s,2}$ for their total. The usual diploid state has one copy of each homolog, written `1+1`. If the first homolog is duplicated we have `2+1`. If the second is lost and the first duplicated we have `2+0`, called **copy-neutral loss of heterozygosity** (CN-LOH). An originally heterozygous DNA site now has just one allele even though total copy number is two.

For an autosomal gene the predicted **dosage fold** is $f_s=\max(c_s,0.1)/P_0$. “Fold” is a ratio to baseline. An extra copy gives $3/2=1.5$ at diploid baseline and $4/3$ at triploid baseline. The small floor allows residual RNA at a complete deletion. At a diploid baseline it gives that state a fold of 0.05. The allele prediction has its own small background $\varepsilon_{\rm seq}$, called `allele_background` in the code, 0.1 by default. Adding it to each homolog gives the expected H1 fraction

$$
p_s=\frac{c_{s,1}+\varepsilon_{\rm seq}}{c_s+2\varepsilon_{\rm seq}} .
$$

| Diploid example, in the orientation shown | Dosage fold | DNA share on H1 | Model RNA share on H1 |
| --- | ---: | ---: | ---: |
| Baseline, one of each | 1 | $1/2$ | $1.1/2.2=0.50$ |
| Gain, two of H1 and one of H2 | 1.5 | $2/3$ | $2.1/3.2\approx0.66$ |
| Copy-neutral LOH, two of H1 | 1 | $1$ | $2.1/2.2\approx0.95$ |
| Loss, only one H1 survives | 0.5 | $1$ | $1.1/1.2\approx0.92$ |

The last two rows explain why DNA content and allele fractions complement each other. Both strongly favour H1. Expression depth can distinguish losing a copy from retaining two. Conversely, the first and third rows predict the same dosage. Counts alone have no contrast between them. Balanced gains present another ambiguity. Both `2+2` and `1+1` are expected to yield half H1.

The **state catalogue** specifies which explanations the model can entertain. Counts mode defaults to the three totals $P_0-1,P_0,P_0+1$. Its six-state option allows totals 0 through 5. The default diploid dual catalogue allows `1+1`, `1+0`, `2+0`, `2+1`, `5+1` and `0+0`. There are six reported configurations but ten oriented states because each asymmetric configuration can favour either homolog. The small catalogue changes with $P_0$. At triploidy the baseline is `2+1`. At tetraploidy it is `2+2`, and a `3+1` configuration is copy-neutral imbalance with both homologs still present. The large dual catalogue includes all 16 unordered pairs with totals through 6, or 28 oriented states. A confident choice always depends on the available alternatives.

Before seeing observations the model assigns probabilities $\pi(s)$ to the states. The default places 0.80 on the baseline configuration. At triploidy this is 0.40 on each orientation. The small catalogues distribute the rest equally among alternative totals (counts) or configurations (dual), splitting each configuration's mass between its orientations where necessary. The large catalogue first distributes alternative mass across eligible totals, then across alternative configurations within a total, then across orientations. The same $\pi$ will reappear whenever the model needs a fresh draw of a state. [Catalogue tables](statistical-model.md#11-copy-number-state-catalogues) · [State definitions and allele predictions in the source](https://github.com/jdm204/BarcodeCNV/blob/main/src/barcodecnv/calling/model.py)

## 3. What counts as ordinary expression?

A gene expressed in one cell in a thousand and a gene expressed in almost every cell should have different expectations at exactly the same copy number. Let $r_g$ denote the gene's fraction of all expression in a reference. The baseline exposure for that gene in barcode $b$ is $E_{bg}=L_b r_g$. In our 10,000-UMI family, $r_g=0.001$ gives $E_{bg}=10$. A diploid baseline and a three-copy gain then predict rates of 10 and 15 before calibration. Counts fluctuate around both predictions. Repeating the comparison for neighbouring genes is what gives a modest fold change a chance to emerge.

A matched normal sample supplies one possible $r_g$. An untreated tumour sample supplies a different scientific baseline. A gain in both treated and untreated samples may disappear in that comparison. With no external reference, BarcodeCNV constructs a **barcode-balanced self-reference**. For each active barcode it computes a regularised fraction $(y_{bg}+a)/(L_b+aG)$, where $G$ is the number of genes and the default pseudocount $a$ is 0.05. It averages the fractions equally over barcodes, sets cohort-unobserved genes to zero and preserves whole-assay scale. A family with a thousand cells gets one vote, just like a family with ten. A genotype represented by many different barcodes can still influence the reference strongly.

Suppose our gained arm produces exactly 1.5 times normal RNA in four equally weighted families and normal RNA in six. Ignoring whole-library compositional effects and the pseudocount for this illustration, the reference on the arm is $0.4(1.5)+0.6(1)=1.2$ times normal. The families now appear at $1.5/1.2=1.25$ and $1/1.2\approx0.83$ times reference. Their relative contrast survives. If *all* families carry the gain, dividing by their own average gives one in every family. This is the identifiability problem behind the separate clonal caller in section 9. [Self-reference implementation](https://github.com/jdm204/BarcodeCNV/blob/main/src/barcodecnv/prep/reference.py)

### Learning a reference from a panel

A panel supplies several normal profiles, perhaps from related cell types. Imagine first mixing two profiles with weights 0.7 and 0.3. The predicted fraction for each gene is 0.7 times its first fraction plus 0.3 times its second. In matrix notation $M_{gj}$ is gene $g$'s fraction in panel profile $j$, $w_j$ is that profile's weight, and $(Mw)_g=\sum_j M_{gj}w_j$. The weights are nonnegative and sum to one. This is what the reference means by a *convex mixture*. A **softmax** obtains such weights from unrestricted numbers $z_j$ by setting $w_j=e^{z_j}/\sum_k e^{z_k}$ (exponentiate each value, then divide by their sum). Fitting uses the pooled expression of the selected cells. These weights describe expression similarity to the panel.

The default panel method, named `pln`, fits log *fractions*. Write $y_g$ here for the observed pooled fraction of gene $g$, and $\mu_{\rm panel}$ for a fitted log-scale shift. The residual compared with zero is

$$
d_g=\log\!\left(e^{-\mu_{\rm panel}}(Mw)_g+\epsilon\right)
       -\log(y_g+\epsilon),\qquad \epsilon=2\times10^{-6}.
$$

The tiny floor keeps a measured zero in the fit. The calibration reference calls this residual $r_g(z,\mu)$, whereas $r_g$ without arguments elsewhere means a reference fraction. The fit allows 95% narrow Normal residuals (variance 0.25) and 5% broad ones (variance 6.25). Genes whose observed fraction or maximum panel fraction clears the expression threshold enter, including observed zeros. The fitted weights apply to the full panel. Genes absent from it have no reference measurement. At shallow pooled depth, many measured zeros arise by sampling, so the fit reports fitting-gene UMI depth alongside error. Its floored mean squared log error has no categorical mismatch cutoff.

The `global` alternative selects expressed overlapping genes, normalises predictions and observations over this fitting set, and minimises their mean squared log difference. In the reference's notation $G_{\rm fit}$ is that set, $|G_{\rm fit}|$ is its size, and $\mathcal J$ is the average squared difference. The denominator $\mathbf 1^\top(Mw)$ simply adds the mixture entries for those genes. Adam is the numerical optimiser. `regional_consensus` fits local mixtures with local scale adjustments in two staggered layouts of 200-gene windows, then takes a smoothed geometric median of the weight vectors. An entire gained arm can shift the expression scale in its windows without deciding the mixture for the whole genome. These two methods report provisional mismatch bands at mean squared log errors of 1 and 2. In a panel fit, an MSLE of 1 means a root mean squared log discrepancy of 1, a factor of $e\approx2.72$ on the original scale. The automatic fallback during inference uses a separate comparison of count dispersions. [Panel fitting and its diagnostics](calibration-and-reference.md)

## 4. How strongly does one observation favour a state?

Imagine observing 14 molecules for the gene with predicted rates 10 and 15. How much should this change our mind? A **likelihood** asks how probable this observation would be if we supplied a particular state. Write that as $p(y\mid s)$, read “probability of the count $y$ given state $s$.” The vertical bar fixes the quantity to its right. To infer the state, Bayes' rule multiplies each likelihood by its prior $\pi(s)$ and divides by the sum over candidate states. The resulting $p(s\mid y)$ is a **posterior**. Even a likelihood ratio of two in favour of a gain may leave baseline the most probable state if baseline was much more plausible before seeing this gene.

Throughout the methods, $\log$ means the natural logarithm. Independent likelihood factors multiply, so their log likelihoods add. A difference of $\log 10\approx2.30$ in log likelihood corresponds to a tenfold likelihood ratio. A unit of natural-log evidence is a **nat**. When an explanation has several possible hidden settings, we can weight each likelihood by the probability of its setting and add. This is **marginalising** the hidden setting. A ratio of such marginal likelihoods for two hypotheses is a **Bayes factor** (BF). On the log scale, adding the underlying likelihoods is written $\operatorname{logsumexp}(x_1,\dots,x_n)=\log(\sum_j e^{x_j})$. Averaging log likelihoods directly would answer a different question.

### The expression emission

An **emission** describes what we observe under a hidden state. The simplest example is a Poisson count. A rate of 10 means we would capture 10 molecules on average over many repetitions. For our gene, first pretend the only uncertainty comes from sampling molecules. The Poisson likelihood ratio for a gain versus baseline at a count of 14 is $e^{-(15-10)}(15/10)^{14}\approx1.97$. The count is closer to 15, yet it only roughly doubles the odds of a gain. If the two hypotheses started at odds of one gain to four baselines, the updated odds would still be about one to two. Real data have further sources of variation.

A Poisson count with rate $m$ has mean and variance both equal to $m$. RNA expression often varies more than that. A gene can be transiently activated or suppressed while its copy number stays fixed. BarcodeCNV gives its underlying rate room to vary on a multiplicative scale. Let $\mu$ be the fitted global log offset. The central rate is $m=E_{bg} f_s e^\mu$. Let $\eta$ be a gene-observation fluctuation with Normal distribution of mean zero and variance $\sigma^2$. Conditional on $\eta$, the Poisson rate becomes $m e^\eta$. Averaging over $\eta$ gives the **Poisson–lognormal** (PLN) emission,

$$
p_{\rm PLN}(y_{bg}\mid s,\mu,\alpha)=
\int_{-\infty}^{\infty}
 {\rm Poisson}(y_{bg}\mid E_{bg}f_s e^{\mu+\eta})\,
 \mathcal N(\eta\mid 0,\sigma^2)\,d\eta,\qquad
 \sigma^2=\log(1+\alpha).
$$

The integral adds the conditional probabilities for every possible fluctuation, weighting each by its Normal density. $\alpha$ is how the software records dispersion. Because $e^\eta$ has median one, $m$ is the **median latent rate**. Its arithmetic mean is $m e^{\sigma^2/2}$. In the optional negative-binomial (NB) family $m$ is the count mean and the variance is $m+\alpha m^2$. These are two ways of allowing extra variation. The default count emission is a different calculation from the panel method that also carries the name `pln`.

A strongly induced gene can still be implausible under every DNA state. Each gene gets a second explanation, a broad, copy-number-independent PLN centred at the reference exposure (log-scale standard deviation 3). If $\pi_{\rm out}$ is its probability, the emission is

$$
(1-\pi_{\rm out})\,p_{\rm in}(y_{bg}\mid s)
  +\pi_{\rm out}\,p_{\rm out}(y_{bg}\mid E_{bg}).
$$

The mixing weights apply to probabilities before taking logarithms. A gene well explained by the second term has little leverage on the ratio between states. The outlier stays fixed as the inlier's state, offset and dispersion change. Under automatic settings $\pi_{\rm out}$ is 0.30 for self-reference boundary discovery and 0.05 for external-reference discovery and subsequent segment scoring. The implementation concentrates evaluations near the mode of the integrand. It first tries a fast trapezoidal sum, then adaptive Gauss–Kronrod integration where needed, with a SciPy fallback for unconverged entries. Quadrature means replacing a continuous weighted average by a finite sum accurate to a numerical tolerance. In the reference, $\hat\eta$ is the most likely fluctuation given the count for the proposed state. The substitution $z=(1-t)/t$ maps an unbounded distance $z$ from that peak to a finite integration interval $0<t<1$. Both letters are temporary numerical coordinates. [Expression model](statistical-model.md#12-expression-depth-emission-pln-with-outlier-mixture) · [Depth contamination implementation](https://github.com/jdm204/BarcodeCNV/blob/main/src/barcodecnv/calling/depth_controls.py)

### Calibrating the global scale and noise

Calibration must estimate $\mu$ and $\alpha$ before the altered regions are known. Treat the hidden copy number as a chain along the genome. Nearby markers tend to keep a state, and the model increasingly allows a new draw from $\pi$ with genomic distance. For distance $d$ the persistence is $\exp(-d/D)$, with default correlation length $D=30$ Mb. The **forward algorithm** carries a likelihood subtotal for each possible current state, extending every subtotal to the next marker and adding compatible possibilities. It sums over paths without enumerating them. A hidden Markov model (HMM) combines precisely such transitions between hidden states with emissions at the measured markers.

For each proposed $(\mu,\alpha)$, calibration sums the barcode log likelihoods after this path integration. With an external reference it searches a coarse grid of offsets and dispersions, then refines candidates from different offsets. The default search spans $-2\le\mu\le2$ and $0.02\le\sigma\le2$, retaining a noise seed at each of five initial offsets. A shifted baseline and a different copy state can explain similar counts, so refining just one coarse winner could miss a better solution. The hat in $(\hat\mu,\hat\alpha)$ means the fitted values. The default self-reference calibration fixes $\mu=0$, estimates noise, and uses at least $\alpha=0.05$ in discovery because fitting the reference to the same cells shrinks apparent variation. A general dual HMM can integrate copy number and phase together during calibration. The ordinary dual inference entry point calibrates on its RNA-only three-state pass and carries those depth parameters into the joint evaluation.

There is also a preliminary use of dispersion. With an external reference in automatic mode, the software compares external and self-reference noise estimates before boundary search. It switches to self-reference if $\alpha_{\rm ext}>0.25$ **and** $\alpha_{\rm ext}/\max(\alpha_{\rm self},0.02)\ge5$. Both the absolute and relative inflation matter. Downstream state probabilities condition on the selected reference and fitted calibration. The same rate can arise from doubling the fold $f_s$ and subtracting $\log 2$ from $\mu$. This ambiguity is why calibration alone cannot establish absolute ploidy. [Calibration and reference resolution](calibration-and-reference.md) · [Dual inference path](https://github.com/jdm204/BarcodeCNV/blob/main/src/barcodecnv/calling/breakpoint_merge.py)

## 5. Which chromosome did the RNA come from?

Return to the arm with two copies of one homolog. Suppose ten informative molecules yield nine H1 and one H2. Under independent draws at a fixed fraction of one half, such an imbalance in a specified direction is unusual. But nine molecules from a single gene could reflect **allele-specific expression** (ASE). A highly expressed transcript overlapping three SNPs could also appear to supply three times as much evidence as it really does. The allele model first establishes what counts as one observation, then deals with biological and phasing uncertainty.

When evidence comes from a BAM file of aligned reads, alignments with the same chromosome, cell, UMI and gene identify a molecule. Conflicting calls of the same SNP within a molecule are discarded. Among its alignments the software chooses the one covering the most eligible, nonconflicting sites, breaking ties by position. It records one dosage vote at the leftmost covered eligible site. The other bases can still answer a second question. If the same molecule contains an A at one site and a T at another, those alleles physically occurred on the same transcript. Such **cis** or **trans** parity evidence says whether local phase labels agree or need reversing. Its error model has $\varepsilon_{\rm phys}=0.01$. The code combines those relationships with the genetic-map switch prior inside linked blocks by summing over hidden binary orientations. The resulting two-by-two transitions describe the conditional probability of each next orientation given the current one. Pre-counted phased tables supply counts directly and can lack these physical links. [Molecule counting](https://github.com/jdm204/BarcodeCNV/blob/main/src/barcodecnv/prep/molecule_counting.py)

Now let $\phi$ be the orientation, either 0 or 1. Flipping it exchanges H1 and H2. The state predicts $p_{s,0}=p'_s$ or $p_{s,1}=1-p'_s$, with $p'_s$ equal to $p_s$ clipped just inside zero and one for numerical stability. A **binomial** draw counts successes in $n$ trials at a fixed probability. The **beta-binomial** allows the success probability itself to vary between observations. Draw it from a Beta distribution with parameters $\kappa p_{s,\phi}$ and $\kappa(1-p_{s,\phi})$, then make the binomial draw. The Beta mean is $p_{s,\phi}$ and $\kappa$ is the concentration, 20 by default for boundary calling. Larger concentration ties the observation more tightly to the expected fraction. Small $n$ naturally carries little information. The model fits no global H1 preference because the choice of H1 is arbitrary across phase blocks.

If $q_\ell$ is the weight for the site being heterozygous, the log contribution is

$$
\ell_{b\ell}(s,\phi)=q_\ell\log{\rm BetaBinom}
 \big(h_{b\ell,1}\mid n,\kappa p_{s,\phi},\kappa(1-p_{s,\phi})\big).
$$

Here the $\ell$ on the left names a log likelihood and the $\ell$ in its subscript identifies a locus. $q_\ell=1$ gives full weight and $q_\ell=0$ removes the contribution. If a region has no informative allele molecules, its allele log likelihood is constant across states. That absence of evidence cannot establish balance.

### Sharing phase across families

The initial phased variants come with a genetic map and, in BAM preprocessing, population-based Beagle phasing. The statistical label can switch between adjacent SNPs even when the underlying altered chromosome is continuous. Summing raw H1 counts across such a switch can make a genuinely imbalanced region look balanced. In the absence of physical links, the map makes switches more plausible across larger genetic distances. For distance $d$ in centimorgans and switch-rate parameter $a$, the model uses $(1-e^{-2ad})/2$, approaching one half when relative orientation becomes unknown.

Discovery and tree fitting use the prepared transitions. On the fitted tree, several families in the same clone can inform which homolog was gained or lost. The model averages over possible phase switches along the segment. If a gain is inherited along an edge, its homolog orientation is inherited too. An independent change can affect either homolog.

A single gene can look imbalanced because of allele-specific expression. In the fitted-tree shared-phase calculation, each evidence unit has one outlier indicator shared across barcodes. The outlier model allows each barcode to have its own allele fraction. It also allows barcodes to share a local regulatory pattern independently of clone membership. For example, at one gene some barcodes may be balanced while others favour opposite haplotypes. At another, two sets of barcodes may favour the same haplotype to different degrees. The model averages these explanations separately for each unit. A consistent signal across several genes carries more weight because the regulatory explanation must arise separately in each unit. The [fixed-tree calculation](statistical-model.md#33-clone-shared-orientation-on-the-fitted-tree) also uses the other barcodes to compare candidate placements for a sparse barcode.

### Where apparently independent markers share a cause

Closely related genes can share regulation or cross-map reads. In preprocessing, eligible neighbouring paralogs and curated co-regulated gene clusters are collapsed by summing counts and reference fractions at a representative coordinate. This prevents an activated gene family contributing many apparent independent signs of a focal gain. Dual preprocessing also masks SNPs near high-identity paralogs and in selected immune loci where mapping or rearrangement complicates the allele interpretation. When molecule patterns are available the mask precedes anchoring, so a molecule can still vote at a retained site. The same excluded intervals are respected in callable-site LOH checks. [Preprocessing safeguards](../guide/inputs-and-preprocessing.md#automatic-tandem-paralog-collapsing-and-paralog-snp-masking)

Sex chromosomes have their own biological baseline. In human non-pseudoautosomal X sequence, inactivation can make one homolog dominate RNA even when two DNA copies are present. The dual model masks this allele signal. Pseudoautosomal regions (PAR), which the X and Y share, are handled separately. The software uses Y markers and XIST expression to resolve a working sex-chromosome karyotype. It excludes Y in XX or X0 settings. At a 2N autosomal baseline, appropriate XY or X0 regions are interpreted relative to a single physical copy. For example, intact non-PAR X in an XY donor has baseline fold one and physical CN one. In XY self-referencing, Y-arm-intact families can supply the appropriate Y reference even when many other families have lost the arm. [Sex-chromosome handling](https://github.com/jdm204/BarcodeCNV/blob/main/src/barcodecnv/prep/sex_chromosomes.py)

### A ploidy hint from allele fractions

Before calling boundaries one can ask whether one half, one third or one quarter recurs as a characteristic haplotype frequency (HF). Dual preprocessing aligns local phase, bootstraps cells within barcode to estimate uncertainty (128 resamples by default), and packages the evidence into 100 Mb voting bins. A bootstrap resamples cells with replacement, retaining the fact that many allele molecules came from the same cell. The peak model allows mirrored fractions on either homolog and an uninformative component. It combines local votes weighted by assessed genomic span. Near-complete LOH alone provides little leverage on the baseline, and balanced diploid and balanced tetraploid regions both give one half. The balanced peak votes for 2N by convention. A reported 60% vote for 3N means a share of assessed span voting for that pattern. The user-selected $P_0$ still sets the ordinary model's catalogue. [Ploidy voting](https://github.com/jdm204/BarcodeCNV/blob/main/src/barcodecnv/prep/ploidy.py)

## 6. Where might a copy-number change begin or end?

A gain inherited by several barcode families should begin at roughly the same genomic position in each. If every family had to find its own breakpoint, the sparsest families might miss it or place it several genes away. BarcodeCNV searches for a common set of possible boundaries. Each family is free to stay in its old state at any one of them. Along our gained arm, four families may use the left boundary of the gain while the other six continue in baseline. The inferred *partition of the genome* is shared. The states occupying its pieces can differ.

Within a nuclear genomic domain, write $\mathcal C$ for the set of interior cuts and $|\mathcal C|$ for their number. The endpoints of the domain are already fixed. Let $m$ index a cut and $\rho_m$ be its **reset probability**. When a family reaches cut $m$, its state persists with probability $1-\rho_m$. With probability $\rho_m$ it redraws from $\pi$. If $s$ is the old state and $s'$ the new one, this gives the transition

$$
T_m(s\to s')=(1-\rho_m)\,\mathbb I[s=s']+\rho_m\,\pi(s').
$$

The indicator $\mathbb I[s=s']$ equals one for equal states and zero otherwise. Even a redraw can choose the previous state. For instance, if $\rho_m=0.2$ and the baseline has mass 0.8, a baseline family remains there with probability $0.8+0.2(0.8)=0.96$. A fitted reset probability therefore has a different meaning from the observed fraction of families carrying an event.

Collect all observations of family $b$ in $\mathbf Y_b$ and all reset probabilities in the vector $\boldsymbol\rho$. For given cuts and resets, a forward calculation adds over compatible state paths for each family. CN stays fixed between cuts. Phase can change among the SNPs inside a segment. There are $B$ families, which discovery treats as conditionally independent and interchangeable before it has estimated a clone tree. Their log likelihoods add. Allowing more cuts improves flexibility, so the objective charges a penalty $\lambda$ once per **cohort** cut, and also includes a prior on each reset strength. Its full form is

$$
\mathcal L(\mathcal C,\boldsymbol\rho)=
 \sum_{b=1}^B \log p(\mathbf Y_b\mid\mathcal C,\boldsymbol\rho)
 -\lambda|\mathcal C|
 +\sum_{m=1}^{|\mathcal C|}
 \log\frac{{\rm Beta}(\rho_m\mid a_\rho,b_\rho)}
               {{\rm Beta}(\rho^*\mid a_\rho,b_\rho)} .
$$

Here Beta is a density over a number between zero and one, and $\rho^*$ is its mode. Dividing by the density at the mode makes the best prior contribution zero. The default Beta$(1,2)$ gives $\log(1-\rho_m)$ and favours modest reset strengths. The default $\lambda$ is 5 nats. A cut must improve the collective fit enough to pay for its extra freedom. Maximising this score selects the partition. Probabilities for individual events are computed after that selection.

The search starts without interior cuts and tries adding, removing and moving them. It can propose two cuts together. A narrow gain needs both a beginning and an end, and either cut alone can be unattractive. Multi-scale focal proposals and marker-bracketing pairs give short events additional opportunities. Long unmeasured gaps can separate domains, mitochondrial contigs are excluded, and the centromere policy can include, mask or split at centromeres. Convergence of this search means that the tested moves cease to improve the score. Once cuts are fixed, forward and backward passes give marker-state probabilities conditional on the chosen solution. A relocation profile asks how much score is lost by moving one boundary with its neighbours fixed. A broad, flat profile means that several nearby gaps explain the data almost equally well.

**Dual discovery uses two searches.** RNA first proposes dosage cuts with the three-state total-CN model. Allele counts then propose cuts with the haplotype model. On the allele pass, overlapping gene spans are indivisible. The search and both flanking-gene checks use each gene’s original coordinates, including those saved when its expression row was merged into a neighbouring gene. The merged RNA row remains at its representative coordinate. A leave-one-gene-out (LOGO) check removes a proposed cut if omitting a dominant flanking gene erases its positive penalised gain. Omitting that gene's observations still allows phase to propagate across it. The two lists of cuts are matched one-to-one within 500 kb and merged, so one allele cut cannot swallow both sides of a narrow RNA event. Across SNP deserts wider than 5 Mb, the model tests eligible flanking blocks for a change by averaging over possible states. Even when no individual state is certain, a cut can survive if the split has positive penalised gain both on the full data and after each applicable flanking-gene omission. The joint RNA-plus-allele model scores the resulting fixed geometry. Its final search record says `converged=False` because this pass performs a fixed-cut evaluation. This is distinct from a calibration failure.

This is where our copy-neutral LOH arm can first enter a dual result. Its allele-only improvement may buy the two boundaries even if the depth likelihoods for `1+1` and `2+0` agree throughout. Optional Stage-1 reports describe candidate events, per-barcode carrier probabilities and how regional scores compare a single shared state with two-state or independent alternatives. A segment marked unresolved here still enters grouping. Holding the boundaries fixed from this point prevents a convenient clone tree from moving a breakpoint to strengthen its own case. [Shared-boundary methods](statistical-model.md#2-cohort-shared-boundary-inference) · [Boundary search implementation](https://github.com/jdm204/BarcodeCNV/blob/main/src/barcodecnv/calling/shared_boundaries.py)

## 7. How much does a whole segment say about one family?

Having chosen genomic pieces, we can ask whether the same *family* repeatedly resembles particular other families across pieces. First we need an honest score for a single barcode on a single segment. Adding every gene and site as if each independently measured DNA copy number would reward a regional transcriptional programme or an exceptionally active allele many times over. The grouping code therefore rebuilds regional evidence. This is **Layer 1** of grouping, downstream of **Stage 1** boundary discovery.

Call the segment $r$, with $R$ segments in total. Four effects operate at different scales.

**One gene can favour one allele.** Overlapping gene spans form an *island* $u$. Flanking SNPs within 25 kb are attached to the nearest island without joining distinct neighbouring genes. One island has a default $p_{\rm ASE}=0.05$ chance of having its own CN-independent allelic imbalance. In this component its allele fraction is averaged over a Beta$(0.5,0.5)$ distribution, which allows strong expression from either homolog. The whole island shares that explanation. Ten SNPs in the same monoallelic gene can therefore be explained with a single outlier decision. Across several independently imbalanced islands, the CNA explanation becomes more competitive. In the numerical calculation $p=\sin^2\theta$ is a change of integration variable that handles the Beta density near its endpoints. Each island passes on a two-by-two table of scores for entering and leaving it in either orientation. Matrix products sum over the hidden orientations where islands meet. In the **log semiring** these operations become addition along a path and logsumexp across paths.

**One barcode can shift its overall nuclear RNA signal.** Some families put more of their whole-assay library into nuclear genes. An estimated log offset $\hat c_b$ multiplies their gene exposures by $e^{\hat c_b}$. The code first evaluates, for each adequately covered barcode–segment, a likelihood curve over candidate log shifts from $-1.2$ to $1.2$. Its peak $\hat\delta_{b,r}$ is compared with the segment's weighted median peak across barcodes. For gene weight $w_g$, the weight used to combine genes into a segment weight is $w_{b,r}=\sum_{g\in r}w_g E_{bg}/(1+E_{bg})$. A gene with little expected coverage contributes little, and a very abundant gene's contribution saturates. Weak segments can contribute a pooled residual curve once together they have at least 20 expected UMIs. A weighted median across the strong segments and pooled weak contribution, centred across the cohort, yields the family correction. It is zero when fewer than five cohort segments qualify. This step **estimates** a centring correction. [Barcode centring and segment evidence](https://github.com/jdm204/BarcodeCNV/blob/main/src/barcodecnv/grouping/segment_evidence.py)

**One barcode can drift on one segment.** Even after centring, a family might upregulate a regional group of genes. The local log shift $\delta_{b,r}$ is allowed a truncated Student-$t$ distribution with $\nu=3$ degrees of freedom, a mixture of scales starting at 0.060 and $|\delta_{b,r}|\le1$. For each barcode, the other chromosomes determine how much weight to give broader scales. Compared with a narrow Gaussian, its heavy tails give an occasional substantial deviation a plausible explanation. This shift is integrated separately for each barcode–segment. In the methods' change of variable $\delta=c\tan\theta$, $c=\sigma_{\rm drift}\sqrt\nu$ is just an integration scale. Repeated support from different families still accumulates. A heritable expression programme shared by several families can therefore resemble a CNA in counts-only data even with this protection.

**A reference can be wrong on one segment for everybody.** Suppose the normal reference overestimates expression on this arm. Every barcode should be allowed the *same* correction. The segment offset $\mu_{{\rm ref},r}$ has a zero-centred Normal prior with $\sigma_{\rm ref}=0.20$, truncated to $|\mu_{{\rm ref},r}|\le2.0$ (matching Stage 1). This differs from both the assay-wide fitted $\mu$ and each family's local drift. For ordinary positive-copy states the inlier's log rate collects the terms

$$
 \log E_{bg}+\hat c_b+\hat\mu+\log f_s+\delta_{b,r}+\mu_{{\rm ref},r}.
$$

This equation identifies which observations can learn each correction. A change in $\mu_{{\rm ref},r}$ moves all families on the arm together. It cannot remove the difference between our four gained and six baseline families. The implementation exempts the complete-deletion ambient floor from voting on this shared offset.

The computer represents possible shared offsets by quadrature **nodes**. Node $q$ in segment $r$ has value $\mu_{q,r}$ and positive prior weight $w_{q,r}$. There are $Q_\mu$ nodes. First compute the following table at each node, keeping the shared offset open while integrating family-specific drift and island-specific imbalance:

$$
\ell_{q,b,r,s}=
\log p({\rm RNA}_{b,r}\mid s,\mu_{q,r})
+\log p({\rm Alleles}_{b,r}\mid s).
$$

Read its four subscripts from left to right as “try this shared correction, for this family, on this piece of genome, under this state.” In counts mode the allele term contributes zero. In dual grouping $s$ here indexes reported configurations after averaging homolog orientations. This four-dimensional table is the *tensor* in the methods. The two channels contribute additive evidence under the model. Their shared RNA origin and possible biological biases matter when interpreting that evidence.

For two barcodes proposed to share state $s$, the contribution at offset $q$ is proportional to $\exp(\ell_{q,1,r,s}+\ell_{q,2,r,s})$. Multiply this by $w_{q,r}$ and sum over $q$. If we integrated each barcode separately and multiplied afterwards, one family could use the highest offset and another the lowest for the *same reference*. That would erase part of the very contrast we want to measure. The best correction can depend on which families we group together. Two competing trees can therefore put most of their probability near different offsets.

The default flat mixture uses 11 offsets to initialise the search. The tree search uses a fine pilot grid to locate likely offsets, then concentrates 31 integration nodes around them for barcode moves and topology updates. When comparing splits, merges or different starts, it gives both candidates the same 51 nodes covering their combined peaks. This reduces the risk that one candidate wins simply because a node landed closer to its peak. Final tree scoring and placement use 51 nodes adapted to the selected tree. With prepared evidence attached, clone and composed-state scoring can use the full fine grid. [Layer 1 equations and quadrature](statistical-model.md#31-layer-1-nuisance-marginalised-segment-log-likelihoods)

## 8. Which families share a copy-number history?

Suppose two families show the same gain, but only one shows the second arm's LOH. A model of unrelated clones has to explain the shared gain in each. A tree can explain it once on the branch they share and allow a further change on one side of their split. The remaining families may carry neither alteration. To discover this structure we have to infer both which barcodes belong together and which groups are neighbours.

Let $K$ be the number of candidate clones and $c$ one clone. For a proposed partition, the pooled log evidence at a fixed offset is

$$
 L_{q,r,c,s}=\sum_{b\in {\rm clone}\ c}\ell_{q,b,r,s}.
$$

This capital $L$ has four subscripts and denotes a log likelihood. The earlier $L_b$ with one subscript is a library size. Pooling at a fixed $q$ lets low-coverage families support a common state without making their collective evidence any more certain than the shared reference permits.

### The tree probability model

Write the tree as $T=(V,E)$, with $V$ its set of nodes and $E$ its set of edges. The $K$ observed clones can occupy tips or internal nodes. A clone carrying the first gain could survive alongside a daughter clone carrying both events. The tree can also have unobserved internal branching points, called **Steiner nodes**, joining at least three branches. No barcode is assigned to such a hypothetical ancestor.

Consider a segment crossing edge $e=(u,v)$ between nodes $u$ and $v$. It can retain its state or reset to a fresh draw from $\pi$. Let $\varepsilon_e$ be the reset probability for that edge. The **Felsenstein 1981** (F81) kernel is

$$
 P_e(s\to s')=(1-\varepsilon_e)\mathbb I[s=s']+\varepsilon_e\pi(s').
$$

This should look familiar. Section 6 used a reset while walking *along one chromosome in a barcode*. Here we stand on *one genomic segment* and walk between two related clones. For different states, $\pi(s)P_e(s\to s')=\varepsilon_e\pi(s)\pi(s')$, which is symmetric in $s$ and $s'$. Equality also holds for identical states. This property, **detailed balance**, means we can choose any node as a computational root and get the same tree evidence. The edges report genetic affinities. Direction, elapsed time and irreversible loss of a homolog would require further assumptions.

Across segments, resets are modelled as independent given the edge probability. Its default prior is $\varepsilon_e\sim{\rm Beta}(\alpha_e,\beta_e)$ with $\alpha_e=0.5$ and $\beta_e=50$. Its mean is about 0.01, expressing a preference for inheritance on most segments. Long stretches split into many called segments provide more opportunities for a reset than a region represented by one segment. Branch lengths and expected event counts therefore depend on the selected segmentation.

### What gets summed, what gets fitted

If the edge probabilities were given, we could add up every compatible assignment of states to the nodes. **Belief propagation** does this efficiently. A tip sends its neighbour a table saying how well the tip's observations fit each possible state at that neighbour. An internal node combines the incoming tables and its own observations, if any, before sending a message onwards. An outward pass then recovers quantities for every edge. The F81 structure makes a message cheap because all redraws use the same $\pi$. For $Q$ shared-offset nodes, $R$ segments, $|E|$ edges and $S$ states the work scales as $O(QR|E|S)$. The $O$ describes growth in computation as any of these counts increases.

The edge probabilities are unknown. For each edge $e$ and segment $r$, introduce a hidden yes/no variable $r_{e,r}$ for whether a reset occurred. The notation $r_{e,r}\sim{\rm Bernoulli}(\varepsilon_e)$ says a one occurs with probability $\varepsilon_e$. If the resets were revealed, one would simply add their number to the first Beta parameter and the number of non-resets to the second. With uncertain resets the fit instead uses the expected count $\hat m_e=\sum_r P(r_{e,r}=1)$. Half-supported resets on two segments contribute one expected reset. The update is

$$
 q(\varepsilon_e)={\rm Beta}
   (\alpha_e+\hat m_e,\ \beta_e+R-\hat m_e).
$$

Here $q(\varepsilon_e)$ denotes an **approximating probability distribution**. It has no relation to quadrature node $q$. The algorithm alternates state messages using the expected log reset and persistence probabilities with updates of these Beta distributions. The *digamma* function evaluates the Beta expectations of $\log\varepsilon_e$ and $\log(1-\varepsilon_e)$. For example, with $R=20$ segments and $\hat m_e=1.5$, the updated Beta parameters are $0.5+1.5=2$ and $50+18.5=68.5$. The mean reset probability is $2/(2+68.5)\approx0.028$. Retaining the Beta form after the update is called **conjugacy**. The alternating procedure is coordinate-ascent variational inference (CAVI). It improves an *evidence lower bound* (ELBO), a tractable score bounded above by the log marginal likelihood for the fixed structure. The state messages at a specified set of edge weights sum states exactly. Factorising uncertainty about edge rates and latent states is the variational approximation.

One subtle output follows from this construction. The tree's `segment_subclonal_probability` is computed as one minus the fitted probability of **no edge reset anywhere on the segment**. A reset can draw the same state again. Thus the number can differ from the probability that two named clones have different state labels, or from a simple count of differing most-probable calls. [Tree message passing and no-reset calculation](https://github.com/jdm204/BarcodeCNV/blob/main/src/barcodecnv/core/numerics/clone_tree_kernels.py)

### Searching over groups and relationships

A more flexible grouping could absorb noise by inventing many small clones. BarcodeCNV adds a partition prior to the fit score. If $n_c$ is the number of *barcodes* in clone $c$, its contribution up to constants is $K\log\gamma+\omega\sum_c\log\Gamma(n_c)$. The concentration $\gamma$ defaults to 0.2 and the size weight $\omega$ to 1. For positive integers, $\Gamma(n_c)=(n_c-1)!$. This Chinese-restaurant-process-like prior favours fewer groups and gives an established group more weight in the partition fit. It is distinct from the uniform prior used later to assess the placement of an individual barcode.

The search first fits a flat partition and uses it to initialise the tree fit. It explores barcode moves, clone splits and merges, branch rearrangements (cutting and reattaching a subtree), and insertion or removal of unobserved branch points. A split proposal in the current code looks for a segment on which members of a clone prefer two different states at a common candidate offset. This offset is called $q_{\rm sub}(r)$ in the methods. The implementation chooses it using an independent-state profile with equal state weights, then compares each member's likelihood under a proposed alternative with its likelihood under the pooled candidate state. The default tree search also checks whether the same barcodes consistently prefer an alternative state over a run of neighbouring segments. That can recover a broad contrast missed by the individual segments. A useful split can initially include a few unrelated barcodes. The adaptive search gives each eligible parent’s best single-segment proposal one more chance by letting that parent’s members change groups before comparing trees. These comparisons *propose* a division. The full penalised tree score decides whether to keep it. After accepting a revised split, the adaptive search holds membership fixed and checks once more where the branches should attach. The result is a searched partition and topology, and reported supports condition on that choice. [Tree and partition search](https://github.com/jdm204/BarcodeCNV/blob/main/src/barcodecnv/grouping/clone_tree.py)

The optional `structure="flat"` uses the same segment evidence and shared offsets. It models a segment as either common across clones or drawn from a subclonal mixture, with prior probability 0.01 on the latter by default. That alternative emphasises sharing two states (weight 0.75) or three (0.20), averaging over their frequencies. The remaining weight allows clones to diverge from a common background to any catalogue state. It yields exchangeable groups without a branching history. Normally both grouping modes use the model's native $P_0$. An explicit self-reference ploidy grid can compare fits at different baselines, favouring the native baseline on near ties within two nats when it is a candidate. [Grouping options and ploidy selection](https://github.com/jdm204/BarcodeCNV/blob/main/src/barcodecnv/grouping/subclonal_mixture.py)

### When a barcode supports a branch but cannot resolve its tip

Imagine a sparse barcode with reads on the shared gain and no reads on the LOH arm separating the two gain-bearing clones. Reporting it as a certain member of either clone would turn missing data into apparent precision. The software removes the barcode's likelihood from its fitted clone pool and scores placing it at each observed clone. This **leave-one-out** check keeps the partition, topology and breakpoint discovery fixed. An expanded clone has no extra placement prior merely because many barcodes joined it during fitting.

For this calculation $s_c$ is a predictive *log score* for placement at clone $c$. The best clone is $c_*=\arg\max_c s_c$, and $s_*=s_{c_*}$ is its score. Let $A$ contain one or more candidate clones, $A^c$ its complement, and $|A|$ its size. Summing predictive weights inside and outside $A$ gives

$$
\begin{aligned}
\Delta_{\rm mass}(b,A)&=\log\sum_{c\in A}e^{s_c}
                        -\log\sum_{c\in A^c}e^{s_c},\\
\Delta_{\rm BF}(b,A)&=\Delta_{\rm mass}(b,A)-\log(|A|/|A^c|),\\
\Delta(b,A)&=\min(\Delta_{\rm mass},\Delta_{\rm BF}).
\end{aligned}
$$

The first line measures total odds for this set under equal prior weight per clone. The second removes the odds the set enjoyed from its size alone. A side containing nine of ten clones already has 9:1 prior odds even with identical scores everywhere. Requiring the smaller of the two margins to clear $t=\log(\text{placement odds})$, by default $\log10$, asks for both sufficient total support and sufficient enrichment over those starting odds.

For example, suppose three clones have predictive weights $45,45,1$ after removing our sparse barcode. The best tip has odds $45/46$, far below ten. If the two tied clones form one side of a tree edge, that side has mass odds $90/1$ and size-adjusted odds $90/2=45$. Both clear ten. The barcode can be placed on that side without choosing between the sisters. In general the algorithm first tests the best single clone against all alternatives combined. If this fails it forms $C_b=\{c:s_*-s_c\le t\}$, the clones within a factor of ten of the best. It reports the smallest proper side of a tree edge containing this set and clearing both margins, breaking ties by the larger margin. With no such side it abstains. A single-clone fit has no competing placement.

In `groups.tsv`, `fit_group` records the partition used for the fit. An assigned barcode gets a final positive `group`. A clade-placed or abstained barcode has `group=0` and a status explaining how far the evidence reaches. The pairwise top-to-runner-up gap is `log_margin`. The set comparison is `clade_log_margin`. In a many-clone tree a strong pairwise lead can coexist with substantial *combined* support outside the best clone. [Placement equations](statistical-model.md#34-conditional-leave-one-out-leaf-and-clade-placement)

## 9. What if all the families carry the alteration?

Return to the limiting example in section 3. Every family has the extra arm, so self-referenced expression ratios are near one. Pooling more barcodes or building a better tree cannot restore the missing normal reference. There is, however, another statistic still available from the individual cells. A weakly expressed gene might yield zero molecules in most cells. An extra copy can raise the fraction of cells in which it is detected. Two genes with 100 pooled UMIs can differ strikingly if one was detected in 80 cells and the other in five. Human trisomy data provide an empirical motivation for this measurement for genes with low to moderate expression. [Stamoulis et al., 2019](https://www.nature.com/articles/s41467-019-12273-8)

The separate **clonal HMM** uses cohort-wide detection and, where available, allele measurements to propose a shared background. Its biological assumption is that a stretch of active genes can be compared to a fitted background distribution of active autosomal genes. Gene content, cell type and ascertainment can violate that assumption locally. A reference-free clonal call is consequently more model-dependent than a segregation contrast between two well-measured groups. In the ordinary pipeline supported dual self-reference fits can use corroborated clonal dosage to correct the reference *before* grouping. The final composition step can also combine the clonal and clone-specific results. The following calculations explain what permits those uses.

### From detection probability to a dosage measurement

Let $X_{gi}$ be a gene's UMI count in one cell and $p_g=P(X_{gi}>0)$ its detection probability, estimated by the fraction of selected cells with a nonzero count. Assume an NB count distribution with gene mean $\lambda_g$ and common size parameter $\hat r$ fitted from the data. Here $r$ is a distribution parameter, whereas the $r$ in $\ell_{q,b,r,s}$ indexed a segment. The NB zero probability gives

$$
p_g=1-(1+\lambda_g/\hat r)^{-\hat r}.
$$

Solving for the rate gives $\lambda_g=\hat r[(1-p_g)^{-1/\hat r}-1]$. Its natural log $u_g=\log\lambda_g$ is the clonal expression measurement. To see the scale, take $\hat r=1$ just for illustration. Detection in 20% of cells gives $\lambda_g=0.25$. Increasing that mean by a factor of 1.5 gives detection $0.375/(1+0.375)\approx27.3\%$. Here a 50% increase in mean counts raises the detection fraction by about seven percentage points. The inversion translates that fraction to the scale on which a dosage fold acts.

The pipeline keeps genes with $p_g\ge p_{\min}$. For $N_{\rm cells}$ selected cells and median library size $L_{\rm med}$ the automatic floor is $\operatorname{clip}(\max(100/N_{\rm cells},\,0.10L_{\rm med}/10{,}000),0.03,0.10)$, where clip confines the result to its last two arguments. The same inversion maps that floor to $u_{\min}$. Among active autosomal genes the model fits a Normal location $\mu_0$ and scale $\sigma_0$, **left-truncated** at $u_{\min}$. The density above the cutoff must be divided by the probability of clearing the cutoff. Otherwise a state that predicts many undetected genes would be judged only on the favourable survivors. A state with fold $f_s$ shifts the location by $\log f_s$. The primary fit bounds $(u_{\min}-\mu_0)/\sigma_0$ between $-2$ and 2 and $\sigma_0$ between 0.2 and 4. If a bound is active a relaxed refit marks sensitive segments. For counts-only reference-free calls, an altered interval returns to neutral if every assessed gene decodes as neutral in the relaxed fit or if neutral has higher mean relaxed posterior support across the interval than the original call. [Clonal emissions and sensitivity checks](https://github.com/jdm204/BarcodeCNV/blob/main/src/barcodecnv/calling/clonal_hmm.py)

### Why absence of heterozygotes sometimes counts as evidence

If our whole cohort lost one homolog, many sites heterozygous in the original donor could now appear homozygous. A table containing *only retained heterozygotes* loses the denominator needed to interpret this disappearance. A gene with no sequenced SNP bases and a gene with ten well-covered candidate sites, all homozygous, would both have zero entries. A BAM-derived pre-filter catalogue (`measured_alleles`) can distinguish them.

Let $c_g$ be the number of callable candidate sites on an active gene (default pooled depth at least 15), and $q$ the model rate that a callable site is heterozygous. Observing at least one heterozygote has model probability

$$
1-(1-q)^{\min(c_g,4)}.
$$

This is one minus the probability of seeing none, with a cap on effective trials so a single gene cannot dominate by furnishing many nearby SNPs. The model contrasts a background rate $q_{\rm het}$ with a lower rate $q_{\rm loh}$. A gene with zero callable sites contributes zero log evidence to that contrast. If the pre-filter catalogue is absent, this source of evidence is disabled. Separately, a representative retained SNP per informative gene supplies phased beta-binomial counts with an ASE outlier component. The phase chain between allele-bearing genes multiplies the intervening physical transition matrices where available, uses the genetic map otherwise and resets orientation across centromeres.

### How the clonal HMM calls a segment

The clonal caller has its own state ladder. At a 2N baseline, for example, its dual alternatives include `1+0`, `2+0`, `1+1`, `2+1`, `2+2` and `3+1`. It combines detection, callable heterozygosity and representative alleles down the chromosome. A switching penalty (default 7 in counts mode, 20 in dual mode) encourages adjacent genes to keep their state, with a lower cost at a centromere. A forward–backward pass describes uncertainty at each gene. A separate decoding calculation sums over phase paths and chooses the most probable sequence of copy states. This is a **maximum a posteriori** (MAP) path. The boundaries belong to this clonal model and may differ from the shared boundaries found in section 6.

With a usable external reference, the caller learns how predictive its fractions $r_g^{\rm ext}$ are of log detection rates. A robust regression gives the prediction $u_{\rm pred}=\beta_0+\beta_1\log r_g^{\rm ext}$, with slope $\beta_1$ constrained to $[0,1]$ and Student-$t$ residuals with four degrees of freedom. A small slope shrinks the panel's influence. The implementation uses the external predictor when it improves fit and floors its residual scale at 0.25. An external profile preserved during automatic fallback may still help here. Explicit self-reference selects the reference-free calculation.

For each altered interval under a shrunk external reference the caller asks whether the panel could simply be shifted on that arm. In the methods' notation $a_u$ is the observed active-gene log capture rate, $\Delta_k$ is the log dosage fold for candidate state $k$, and $\delta_{\rm ref}$ is a common regional panel error given a Normal prior with standard deviation 0.5. The chain-rule expression is

$$
 p(a_u\mid a_u\ge u_{\min},\Delta_k)\;
 p(u_{\rm pred}\mid a_u,\Delta_k+\delta_{\rm ref}).
$$

The first factor asks whether the observed rates of *selected* genes look shifted on their own. The second asks how the external predictions line up with those measurements. The CNA explanation shifts the biological dosage. Its competitor keeps baseline dosage and integrates over a shared panel error. Phased and callable-site evidence also enters the comparison when available. A panel-driven shift can revert to baseline. The reference-free comparison state and `log_bf_cna_vs_ref_offset` make the distinction inspectable.

This caller supports 2N or 3N. Used on its own with unspecified ploidy and dual evidence, it can compare forward evidence for those two ladders. In integrated composition it uses the grouping's supported baseline. Counts-only defaults to 2N and requires an explicit 3N choice for that ladder. Its loss, neutral and gain totals are then 2, 3 and 4. A shrunk external counts model adds a high amplification at three times the baseline. The main boundary and grouping models also support 4N, for which this clonal HMM and composition are unavailable. Uniform genome doubling can preserve RNA fractions and allele balance, so absolute DNA content can remain unresolved. [Clonal HMM state ladders and decoder](https://github.com/jdm204/BarcodeCNV/blob/main/src/barcodecnv/core/numerics/clonal_hmm.py)

### Does the proposed background hold across families?

A pooled signal can be strong because one large family contributes most cells. The software scores each candidate clonal segment again within each barcode, across the clonal state ladder. For proposed state $k$, the shared hypothesis says all barcodes have $k$. The alternative allows a fraction $f$ to draw another state $j\ne k$. It averages over $f\sim{\rm Beta}(1,1)$, a uniform distribution, conditional on there being at least one exception. That condition keeps the all-agree case out of the competing explanation. The resulting `ancestral_log_bf` compares a universal background with a background containing exceptions. Two informative barcodes are needed to assess it. A nonnegative log BF and more supporting than conflicting barcodes are required for `ancestral_supported`. “Ancestral” here describes compatibility with a shared background in the measured families.

A supported non-baseline dosage can **anchor** a self-reference. Suppose most families have three copies of an arm but a descendant has returned to two. As an idealised illustration, a reference effectively centred on three makes the descendant appear at fold $2/3$. Dividing the affected reference fractions by the background fold $3/2$ restores the two-copy scale, on which the descendant sits near one. The anchor rule also permits a bound-insensitive strict majority of informative families supporting the background when measured dosage lies closer in log space to its predicted fold than to one. This lets a majority background guide *relative* subclonal states even if a minority supplies convincing exceptions. Filling a previously unassessed row with a clonal HMM call requires the stronger ancestral corroboration. [Anchor selection](https://github.com/jdm204/BarcodeCNV/blob/main/src/barcodecnv/grouping/clonal_anchors.py) · [Barcode corroboration](https://github.com/jdm204/BarcodeCNV/blob/main/src/barcodecnv/calling/clonal_corroboration.py)

## 10. From fitted families to a reported clone state

For each assessed clone–segment, `call_clone_states()` pools the evidence of barcodes with an accepted assignment. It compares the candidate copy states while integrating the same regional reference offset across members. The state with the greatest posterior mass wins. `conditional_support` is the mass on that reported state given the fitted grouping, segment, reference model and catalogue. For example, 0.97 support for `2+0` concerns the state of that clone *on that interval*. It says nothing directly about the probability that a particular barcode belongs to the clone or that the two breakpoints are at the exact displayed coordinates.

Under an external reference both common and varying segments can be assessed relative to that reference. Under self-reference this clone-state calculation normally assesses an interval when the Layer 2 subclonal score reaches 0.5, using cross-clone MAP disagreement if those scores are unavailable. A uniform interval is ordinarily left unassessed at this step. In the cohort summary, `p_all_baseline` would describe all assigned clones having their baseline genotype, `p_common_altered` all sharing one altered genotype, and `p_different_genotypes` variation among them. The first two and their log-BF comparison are suppressed when the self-reference cannot distinguish them. A blank state and missing support convey a different result from a high-support baseline.

**Whose evidence supports the call?** Three views make this question answerable.

| Quantity | Evidence and conditioning | What to ask of it |
| --- | --- | --- |
| Independent barcode score in `informativeness.tsv` | One barcode, with regional offset averaged over its full prior | Could this barcode distinguish states on its own? |
| Individual and peer scores in `member_evidence.tsv` from `call_clone_states()` | The individual's measurements, with regional offset learned from other clones where available. Its same-clone peers can also be scored after leaving it out. | Does this member agree with the consensus once the regional baseline is calibrated? |
| Pooled clone state and `conditional_support` | Joint evidence from assigned members for one state, with a common regional offset | What does the clone collectively support on this piece? |

The first table distinguishes *likelihood support* (equal weight per reported state) from *posterior support* (with the state prior). A barcode with almost no reads can have baseline as its posterior winner and still supply little information. If $v_s$ denotes the normalised likelihood over $S$ states, its entropy is $H=-\sum_s v_s\log v_s$. The reported informativeness is $1-H/\log S$. Equal likelihoods give zero, and all mass on one state gives one. This measures concentration under the model. Systematic error can also yield a concentrated distribution. For a within-clone conflict, the software compares a held-out member allowed its own state with the same member predicted from peers sharing one state. A log-evidence advantage of at least $\log10$ for independence flags a conflict by default. A singleton has no peers for this test. [Informativeness calculation](https://github.com/jdm204/BarcodeCNV/blob/main/src/barcodecnv/calling/region_states.py) · [Clone and member scoring](https://github.com/jdm204/BarcodeCNV/blob/main/src/barcodecnv/grouping/clone_states.py)

**Did alleles corroborate the state, or the split?** These are two different comparisons in the output. For a clone–segment, `independent_phase_allele_log_bf` compares allele-only log evidence for the called state against that clone's ploidy baseline. The default `allele_supported` label needs at least 2 nats and, in the island check, positive support after removing each informative gene island in turn (numerically greater than $10^{-6}$). A value at or below $-2$ is `allele_opposed`. An intermediate or single-island-dependent signal can be `rna_only`. `balanced_state` marks an altered configuration with the same allelic balance as baseline. A balanced gain has no reason to shift HF. Other labels identify baseline, haploid, unassessed and counts-only settings.

For an edge of the tree, cut the edge and pool the families on each side. On a segment with different fitted states on those sides, $\Delta_{\rm AF}$ is the log likelihood for the two side-specific states using *only* alleles, minus that for the better of those same two states shared across both sides. The comparison asks whether the alleles support a *difference*, which can hold even if neither side is diploid. Each differing segment is counted as supported, opposed or RNA-only using the same $\pm2$ nat thresholds. The edge is supported if total $\Delta_{\rm AF}$ is at least 2, or if at least two segments support it and supportive segments outnumber opposed ones. It is opposed if the total is at most $-2$ with no supportive segments. Otherwise it is RNA-only in dual mode. Optional edge contraction merges chosen unsupported relationships and re-evaluates branch parameters and placements. [Allelic contrasts](https://github.com/jdm204/BarcodeCNV/blob/main/src/barcodecnv/grouping/segment_evidence.py) · [Edge scoring and contraction](https://github.com/jdm204/BarcodeCNV/blob/main/src/barcodecnv/grouping/tree_contraction.py)

![Example clone and barcode state calls alongside expression and phased haplotype frequency on a copy-neutral LOH segment](../assets/example-region-detail.png)

In the repository's worked example this is the chromosome 4 interval. Read the expression and haplotype tracks alongside the inferred states. `2+0` and `1+1` both predict baseline depth. A consistent shift in haplotype frequency across genes in the affected clone is the measurement that can distinguish them. A sparse barcode whose individual posterior is diffuse can still belong to a well-supported clone because other segments informed its placement. [Worked example and figure key](../guide/running-and-outputs.md)

### Putting two genomic partitions on one set of coordinates

`compose_clone_states()` intersects the clonal HMM intervals with the clone-state intervals. The output uses zero-based, half-open coordinates $[a,z)$, including base $a$ and ending just before $z$. If a varying region straddles a clonal breakpoint it is divided there, and clone evidence is rescored on the pieces with prepared evidence. An uncovered gap remains unassessed. In `clone_states.tsv`, `call_source` distinguishes a subclonal call, an assessed common call and a corroborated `clonal_hmm` fill. `clonal_background` can still record a candidate that lacked the support needed to fill a cell in the table. Joining `region_genes.tsv` identifies genes overlapping each interval, including genes whose own expression was unmeasured.

A clonal LOH proposal raises a biological question. If one homolog was genuinely lost in an ancestor, subsequent gains would usually copy the survivor. By default the software records the evidence without imposing this history. The optional `enforce_clonal_loh` conditions on LOH only with a corroborated, allelically resolved, high-support clonal background meeting the heterozygosity check. It also tests `raw_loh_mass`, the clone's unconditioned posterior mass on LOH configurations. Mass below $10^{-3}$ vetoes conditioning and flags a conflict. When enabled and supported, the update mixes the LOH-restricted posterior with the original one in proportion to confidence in the background. This preserves uncertainty about whether the ancestral event really occurred. [Composition implementation](https://github.com/jdm204/BarcodeCNV/blob/main/src/barcodecnv/grouping/compose.py)

## 11. Two related questions at different resolutions

**Do barcodes carry regional signal at all?** The optional `signal` diagnostic can be run before CN inference. It groups markers into bins (default 10 Mb), predicts each barcode's regional counts from pooled rates and exposure, and sums squared residuals divided by expected sampling variance. When alleles are present it adds the analogous residuals for H1 counts around each bin's pooled H1 fraction. It permutes barcode labels across *whole cells*, preserving barcode sizes and each cell's internal correlations. With $J$ permutations and observed score $T_{\rm obs}$, the reported permutation $p$-value is $(1+\#\{j:T_j\ge T_{\rm obs}\})/(J+1)$ up to a numerical tie tolerance. Here $\#$ counts permutations. An unusually large observed statistic means the real barcode families differ more than random groups of those sizes. A lineage-associated expression programme can produce that result even with identical genomes. [Permutation test](https://github.com/jdm204/BarcodeCNV/blob/main/src/barcodecnv/calling/signal.py)

**Which established clone best predicts an unbarcoded cell?** After fitting the barcoded cohort, BarcodeCNV can transfer labels to additional cells from the same donor and assay. An individual cell is much sparser than a barcode pseudobulk. The transfer model uses a supervised classifier trained on cells whose barcodes have accepted clone assignments. It uses library-normalised RNA counts in selected segments split at 5 Mb boundaries. For a bin with $y$ molecules in a cell of library size $L_i$, the implemented transform is $\log(1+10{,}000y/L_i)$, standardised using the training cells.

If $x_i$ is the vector of features of cell $i$, a multinomial logistic classifier gives each clone a linear score (a weighted sum of those features plus an intercept). A softmax converts these scores to relative weights. Training rewards the log weight given to each known label (minimising weighted cross-entropy) and penalises the sum of squared coefficients (ridge regularisation, default strength 0.01). This curbs unstable coefficients in sparse regions. By default clones contribute equal training weight and each barcode within a clone contributes equally, so a single expanded family does not dominate the classifier. A user can instead weight cells equally within clone or ask for a prior based on training-cell frequencies. The prediction is an established clone label for the additional cell.

A maximum-score decision takes the best label. A selective decision also asks whether the lead over the runner-up and the absolute fit are adequate. Its calibration holds out entire barcodes together while keeping the discovered labels and boundaries fixed. Clones represented by a single barcode stay in training. Default clone-specific margin cutoffs seek at most 5% empirical error on informative held-out calls, with at least 20 accepted cells and two correctly represented barcodes. Goodness-of-fit gates use upper held-out quantiles where available. Thus a cell can abstain even with a large lead when *all* established clones fit poorly. The empirical error rate pertains to this held-out transfer exercise. It is separate from the conditional posterior support in a clone-state table. [Cell assignment guide](../guide/cell-assignment.md) · [Classifier implementation](https://github.com/jdm204/BarcodeCNV/blob/main/src/barcodecnv/cells/cell_discriminant.py)

## A notation map for reading the methods

The shortest way to parse a dense expression in the reference is to identify what varies, what stays shared and what has already been averaged away. For instance, in $L_{q,r,c,s}$ the absence of $b$ means the barcode likelihoods in clone $c$ have already been pooled. The continued presence of $q$ means everybody in segment $r$ still has to agree on the regional reference correction.

| When you encounter | How to read it |
| --- | --- |
| $i,b,g,\ell,u,r,m$ | Cell, lineage barcode, gene, SNP locus, gene island, segment, interior cut. A segment can contain many genes and islands. |
| $s,c,e$ and $B,S,R,K$ | A state, a clone, a tree edge. The capitals count barcodes, states, segments and clones respectively. The $c$ in $c_s$ instead denotes a *number of DNA copies*. |
| $P_0,c_s,f_s,p_s$ | Baseline ploidy, state total CN, its dosage relative to baseline, its expected H1 fraction in the stated orientation. |
| $y_{bg}, L_b, r_g, E_{bg}$ | Observed gene UMIs, whole-assay exposure, reference gene fraction, and their baseline prediction $L_b r_g$. |
| $h_{b\ell,1},h_{b\ell,2},n,\phi,\kappa,q_\ell$ | The two measured haplotype counts, their sum, hidden phase orientation, beta-binomial concentration, and locus heterozygosity weight. |
| $\hat\mu,\hat\alpha,\sigma^2,\eta$ | Fitted global log offset and dispersion, latent log variance $\log(1+\hat\alpha)$, and one gene-observation's log fluctuation. A hat denotes an estimate. |
| $\pi(s),\pi_{\rm out},p_{\rm ASE}$ | Prior mass on a CN state, probability of a depth outlier, probability of an allelic outlier for a gene island. |
| $\hat c_b,\delta_{b,r},\mu_{{\rm ref},r}$ | One estimated centring correction per barcode, one integrated RNA drift per barcode–segment, one integrated reference error shared across a segment. |
| $q,Q_\mu,\mu_{q,r},w_{q,r},\ell_{q,b,r,s}$ | An integration-node index, node count, candidate offset, its integration weight and the conditional log likelihood at that node. The phase window's $q$ instead denotes a haplotype fraction. |
| $\mathcal C,\boldsymbol\rho,\lambda,T_m$ | The interior cut set, reset strengths at those cuts, penalty per cut and transition across cut $m$. |
| $T=(V,E),P_e,\varepsilon_e,r_{e,r},\hat m_e$ | Tree, transition along an edge, edge reset probability, a latent reset on one segment, expected number of resets on the edge. |
| $s_c,C_b,A,A^c,t,\Delta$ | Placement log score for clone $c$, credible set for barcode $b$, a candidate tree side and its complement, required log odds, and the smaller of mass and size-adjusted margins. |
| $p_g,\lambda_g,\hat r,u_g,u_{\min},\Delta_k$ | In the clonal HMM, detection probability, mean UMI rate, fitted NB size, log rate, active-gene cutoff on that scale, and the log fold for state $k$. |
| $\sum,\int,\mathbb E,\propto,\arg\max$ | Add over discrete alternatives, integrate a continuum, take a probability-weighted average, equal up to a normalising factor, and select the argument with largest score. |

In the gain example the expression question was whether several nearby genes moved from roughly 10 towards 15 molecules at the reference exposure. In the LOH example it was the repeated departure from half H1 that carried the information. In a region altered in every family, the self-reference could absorb the whole depth change, leaving gene detection, allele evidence and cross-barcode corroboration to establish a candidate background. Those three situations can all yield a coloured segment in the final plot. Its biological meaning comes from the reference used, the observations that distinguish the winning state from its competitors, and the unit over which the evidence was pooled. [Statistical model and inference](statistical-model.md) · [Calibration and reference fitting](calibration-and-reference.md) · [Reading the outputs](../guide/running-and-outputs.md)
