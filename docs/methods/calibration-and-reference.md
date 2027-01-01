# Depth Calibration and Expression Reference Fitting

This page details the two parameter-estimation steps that anchor expression depth emissions before boundary search and clone grouping: **normal reference mixture fitting** and **joint $(\mu, \alpha)$ depth calibration**, plus the **automatic cohort self-reference fallback**.

---

## 1. Normal Expression Reference Fitting

Implemented in `src/barcodecnv/prep/reference.py`.

When a normal expression panel (`--reference-panel`) is supplied, BarcodeCNV fits a convex mixture of reference cell-type profiles to the **pooled counts of the selected cells** before CN inference. Unselected cells in the count matrix never participate.

### 1.1 Panel bundle format (schema v1)

A panel directory contains four files verified by SHA-256 checksums:

- `dataset.toml`: schema version (`version = 1`), `complete = true`, and SHA-256 digests of every member.
- `panel.toml`: `schema_version = 1`, `units = "fraction"`, `id`, `genome`, `annotation`, and provenance.
- `profiles.tsv`: profile metadata (`id`, `study`, `donor`, `tissue`, `cell_type`, `cell_state`, `capture`, `platform`, `processing`, `n_cells`) matching matrix column order.
- `expression.h5`: `gene_ids`, `gene_symbols`, `profile_ids`, and normalized fraction matrix `expression` (transposed explicitly from Julia's column-major HDF5 convention).

Gene joins always use version-stripped Ensembl IDs (preserving `_PAR_Y` suffixes), never gene symbols. Genes absent from the panel remain unmeasured rather than becoming zero-fraction entries.

### 1.2 Optimization modes

- **`--reference-method pln` (default):**
  Fits convex mixture weights $w = \operatorname{softmax}(z)$ and a shared log-scale offset $\mu$ over all overlapping fitting genes (including zero-count genes) whose maximum panel expression or observed sample expression exceeds `--reference-min-cpm` (default `2.0`) under a floored two-component Gaussian-mixture (inlier/outlier) objective:

    $$
    r_g(z, \mu) = \log\!\left((M w)_g + \epsilon e^{\mu}\right) - \mu - \log\!\left(y_g + \epsilon\right), \quad \epsilon = 2 \times 10^{-6},
    $$

    combining a `95%` inlier component ($\sigma_{\text{in}}^2 = 0.25$) with a `5%` broad outlier component ($\sigma_{\text{out}}^2 = 6.25$) so extreme gene-expression outliers or off-lineage marker genes cannot dominate the mixture fit. Individual panel columns are **not** renormalized, so learned weights remain valid on the full panel gene universe.
  - **Supported pooled-depth regime:** Because the floored log-fraction objective treats sampling zeros using a fixed floor $\epsilon$ rather than a Poisson count likelihood, `pln` is intended for typical pooled cohorts with **$\ge 10{,}000$ UMIs across fitting genes** (at very shallow fitting-gene depths $\le 2{,}000$ UMIs, sampling zeros across low-expression genes can drive extreme weights; BarcodeCNV logs a warning when `fitting_umi_total < 10,000` and recommends higher pooling or `--reference-method global`).
- **`--reference-method global`:**
  Adapts Numbat's `fit_ref_sse`. Fitting genes are those with mean panel expression strictly above `--reference-min-cpm` (default `2.0`) and positive pooled observed counts. For fitting-gene submatrix $M$ and softmax weights $w = \operatorname{softmax}(z)$, both observed fractions $y_{\text{fit}}$ and mixture predictions $\hat{y}_{\text{fit}} = (M w) / \mathbf{1}^\top (M w)$ are normalized over the fitting gene set:

    $$
    \mathcal{J}(z) = \frac{1}{|G_{\text{fit}}|} \sum_{g \in G_{\text{fit}}} \left(\log \hat{y}_{\text{fit}, g} - \log y_{\text{fit}, g}\right)^2.
    $$

    Individual panel columns are **not** renormalized, so the learned weights $w$ remain valid on the full panel gene universe when computing the output reference profile $r = M_{\text{full}} w$. Optimization runs Adam (`lr=0.05`, $\beta_1=0.9$, $\beta_2=0.999$, $\epsilon=10^{-8}$, zero-initialized free logits) for a fixed budget of `--reference-iterations 2000`.
- **`--reference-method regional_consensus`:**
  Divides chromosomes into contiguous gene windows (`--reference-bin-genes 200`) across two half-window-offset layouts, fits each window with a nuisance log-scale via SciPy BFGS (`gtol=1e-7`), and combines window weights using a smoothed geometric median (`consensus`). Reduces sensitivity to large regional CNAs biasing global mixture weights.

### 1.3 Reference fitting diagnostics

After fitting, BarcodeCNV logs the reference fitting error:

- Under `method="pln"`, it reports the numerical floored centered MSLE across all fitting genes (`fit.json` → `floored_msle`) alongside `median_abs_log_error` and `fitting_umi_total` (while also recording `mean_squared_log_error` in `fit.json`). Categorical mismatch cutoffs are omitted for `pln` because sampling zeros at moderate depth can elevate `floored_msle` even on an exact matched panel.
- Under `global` and `regional_consensus`, it logs the unfloored observed-gene MSLE (`fit.json` → `mean_squared_log_error`) against provisional cutoffs (`1.0` and `2.0`):

| Logged MSLE (`global` / `regional_consensus`) | Logged category | Meaning |
| --- | --- | --- |
| $\le 1.0$ | Below provisional cutoff | Broadly consistent with panel (still includes any clonal CNAs). |
| $(1.0, 2.0]$ | `reference mismatch regime` | Noticeable transcriptional divergence between assay and panel. |
| $> 2.0$ | `severe mismatch` | Strong tissue/platform mismatch; clonal calls from expression are unreliable. |

These cutoffs are working diagnostics rather than calibrated accuracy guarantees.

---

## 2. Joint $(\mu, \alpha)$ Depth Calibration

Implemented in `src/barcodecnv/calling/calibration.py` and `src/barcodecnv/calling/calibration_checkpoint.py`.

Default counts-only and dual CN fits estimate two depth parameters jointly before shared-boundary search:

- **Shared log offset $\mu$:** scales reference exposure by $e^\mu$ (moving the PLN latent median $E_{bg} f_s e^\mu$).
- **Inlier dispersion $\alpha$:** mapped to PLN log-normal standard deviation $\sigma = \sqrt{\log(1 + \alpha)}$ (or NB dispersion in NB mode).

The CN-independent broad outlier component remains centred at the original unshifted reference exposure with its fixed mixture weight $\pi_{\text{out}}$.

### 2.1 Objective and multi-start search

Calibration maximizes the sum of per-barcode marginal HMM log-likelihoods:
- Counts-only mode integrates total-CN HMM paths.
- Dual mode integrates joint CN $\times$ phase HMM paths while holding allele-model parameters fixed.

No ground-truth states, selected baseline genes, or clone labels enter calibration. Because a coarse grid score alone can misrank competing $(\mu, \text{CN})$ basins, calibration evaluates a 2-D coarse grid over $\mu \in [-2, 2]$ and $\sigma \in [0.02, 2]$ (`offset_bounds`, `alpha_bounds`), initializes a local optimizer from the best noise seed at each distinct grid offset (five offsets by default), and selects the best converged optimum. Non-converged retained fits halt inference rather than silently falling back.

### 2.2 Controls and checkpointing

- `--joint-depth-calibration {auto,offset_and_noise,noise_only}` (default `auto`): selects `noise_only` ($\mu = 0$) automatically under a cohort self-reference (preventing CN-offset aliasing such as $2\text{N} \to 4\text{N}$ at $\mu = -\log 2$) and `offset_and_noise` under an external reference.
- Under a cohort self-reference, Stage 1 also enforces the dispersion floor `self_reference_min_alpha = 0.05` (`stage1_alpha_used = max(alpha_fitted, 0.05)`) to protect against in-sample variance shrinkage when the cohort mean is built from the same cells.
- `--calibration-checkpoint PATH` (automatically saved as a sibling `<out>.calibration.json` when `--out` is given and `offset_and_noise` calibration runs) caches objective evaluations keyed to input hashes, reference, model, and settings so restarted runs skip completed evaluations.
- Fitted parameters, bounds flags, full trace, and all local optima are stored in `calls.metadata["calibration_diagnostics"]`.

**Caveat:** Joint calibration is a fitted baseline shift, not a ploidy estimator. Reference mismatch and clonal CNAs can remain partially confounded, and downstream posteriors condition on the point estimates $(\hat{\mu}, \hat{\alpha})$ without integrating calibration uncertainty.

---

## 3. Cohort Self-Reference and Automatic Fallback

Implemented in `src/barcodecnv/prep/reference.py` (`cohort_self_reference`), `src/barcodecnv/prep/evidence.py` (`with_self_reference`), and `src/barcodecnv/grouping/segment_evidence.py` (`resolve_inference_reference`).

### 3.1 Barcode-balanced cohort self-reference

When no external reference is supplied (or `--reference self` is requested), BarcodeCNV builds a **barcode-balanced cohort self-reference**. It divides each gene count $y_{bg}$ by the barcode’s primary-chromosome library size $L_b$ and averages these fractions equally over barcodes with $L_b > 0$. No pseudocount is added. This gives each barcode one vote regardless of depth. Unobserved genes have zero reference fraction. If the total fraction exceeds one, BarcodeCNV rescales it to one.

### 3.2 Pre-Stage-1 automatic fallback (`reference_mode="auto"`)

Even when an external reference is supplied, a severely mismatched tissue or platform panel inflates $\alpha_{\text{ext}}$, fragments Stage-1 segmentation with differential-expression clusters, and degrades subclonal grouping power. Under the default `reference_mode="auto"`, `resolve_inference_reference()` evaluates the same dispersion check for both counts-only and dual evidence **before Stage-1 boundary calling** (at $\pi_{\text{out}} = 0.05$):

- Fallback triggers automatically when **both** conditions hold (`mismatch_alpha_threshold = 0.25`, `mismatch_alpha_ratio = 5.0`):

    $$
    \alpha_{\text{ext}} > 0.25 \quad \text{and} \quad \frac{\alpha_{\text{ext}}}{\max(\alpha_{\text{self}}, 0.02)} \ge 5.0.
    $$

- Once resolved in `infer()`, that single reference decision is stored in `calls.metadata["reference_resolution"]` and honoured consistently through Stage-1 boundary fitting, Layer-1/2 clone grouping, and `call_clone_states()` (logged in `summary.json["metadata"]["resolved"]`).
- When `with_self_reference()` replaces an external reference with a cohort self-reference, it records the prior external profile under `provenance["original_external_reference"]` (cleared and refreshed whenever `with_reference()` attaches a new external reference). Downstream `infer_clonal_profile()` can therefore still shrink that external reference against NB-inverted detection unless `reference="none"` is passed explicitly.
- When `--depth-outlier-probability` is left on `auto`, Stage-1 boundary search under a cohort self-reference uses $\pi_{\text{out}} = 0.30$ to cap single-gene differential-expression leverage below the breakpoint penalty, whilst external-reference Stage 1 and all Layer-1 segment scoring use $\pi_{\text{out}} = 0.05$.
- Override via `--reference-mode external` (never fall back, retaining clonal calls relative to the external reference) or `--reference-mode self` (always use cohort self-reference).
