# Depth calibration

The default dual-evidence CN/phase fit estimates two parameters together:

- a shared log offset, `mu`, that scales reference exposure by `exp(mu)`;
- inlier noise, stored as `alpha`, with PLN log standard deviation
  `sigma = sqrt(log1p(alpha))`.

For the Poisson–lognormal likelihood, exposure times copy-number fold times
`exp(mu)` is the **latent median**, not the arithmetic mean. Fitting the offset
allows the median to move; it does not apply an automatic `-sigma²/2` correction.
The broad outlier component stays centred at the original reference exposure
with its configured spread and mixture probability. Neither fitted parameter
moves that component.

Calibration maximizes the sum of per-barcode joint CN × phase marginal log
likelihoods. It integrates CN and phase paths while holding the allele likelihood
parameters fixed. No true CN states, selected baseline genes or inferred clone
labels enter barcode calibration. Final group pseudobulks are calibrated
separately at their aggregation level. The pooled conditional phase fit used for
cross-barcode haplotype alignment still fits noise only.

The small haplotype catalogue remains the default. Catalogue expansion is a
separate, optional model choice; calibration does not select or expand a model,
change the supplied baseline ploidy, or change the outlier probability.
Counts-only fitting still estimates noise with the offset fixed at zero.

## Python controls and diagnostics

`InferenceOptions()` uses `joint_depth_calibration="offset_and_noise"`. For a
controlled comparison with the earlier joint noise-only fit, pass
`InferenceOptions(joint_depth_calibration="noise_only")` to `api.infer`, or use
`--joint-depth-calibration noise_only` on the CLI. Low-level inference accepts
the same setting in `FitOptions`.
This setting applies to joint haplotype fits, including reporting-group fits;
conditional phase fitting and counts-only fitting are unchanged.

The offset is bounded to `[-2, 2]` and sigma to `[0.02, 2]` by default. A coarse
2-D grid initializes two local searches separated in offset. Each search uses
all groups; the best objective determines the retained solution. Bounds can be
configured with `offset_bounds` and `alpha_bounds` in `FitOptions`.

`result.fit.dispersion` contains fitted and initial parameters, convergence and
boundary flags, likelihood gain, the full offset/noise trace, and both local
optima. Nonconverged retained fits stop inference; a worse converged solution is
not silently substituted. With no usable depth observations the initial parameters
are retained and the status is `no_depth_evidence`.

Saved reports include `barcode_mu`, `depth_calibration` diagnostics, and group
calibration diagnostics. The HDF5 output records offsets and noise parameters
for barcode and group calls. Console stage output reports the fitted offset and
sigma, including a notice when a search boundary is reached.

## Interpretation

This is a fitted baseline, not a ploidy estimator or a correction for every form
of reference mismatch. Reference mismatch and copy number can remain confounded.
An offset that improves total likelihood can still harm a particular event.
Posteriors are conditional on the fitted offset and noise; they do not integrate
calibration uncertainty. Bounds and competing optima should therefore be inspected
when interpreting difficult samples, especially when depth evidence is sparse.

Joint calibration costs more than fitting noise alone: it evaluates a 2-D grid
and two local searches, using the existing adaptive PLN integrator. Runtime grows
with the number of usable gene observations and states. The separate group-level
fit adds another search; a large run can take substantially longer than before.
