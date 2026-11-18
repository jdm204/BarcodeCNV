"""Joint gene-count factors with a shared reference effect.

This numerical reference implementation scores a complete barcode CN pattern.
It deliberately has no ``emissions()`` method: its factors cannot be exported
as independent barcode likelihoods. Boundary/grouping integration is separate.

For a reference-backed gene, q has a mean-one lognormal inlier distribution
(log q ~ N(-tau**2/2, tau**2)); an optional broad lognormal reference-outlier
component has median one. Counts conditional on q have NB means or PLN medians
E_b * exp(mu) * fold_b * q. Barcode contamination is a broad PLN centred on
the exposure-weighted *cohort* fold, not on each barcode's candidate fold.
This expresses barcode-specific deviations from the cohort while retaining
the common-scale confounding that limits absolute CN information.

For a reference-free gene we condition on its observed total Y and integrate
the unknown log expression scale t with Lebesgue measure:

    p(y | Y, folds) = Y * integral product_b p(y_b | t, relative_fold_b) dt.

For Y > 0 this is normalized: conditional on every Poisson-mixture draw,
integrating the total Poisson probability over t gives 1/Y, independent of
the rates. Summing allocations therefore gives one. NB, PLN and their barcode
mixture all have this property. Y=0 has a single possible allocation. Neither
an arbitrary rho floor nor an empirical fixed CN scale supplies an anchor.

Adaptive quadrature is intended first for correctness and small-problem oracles;
whole-genome performance and a coupled inference approximation are not implied.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import gammaln, logsumexp, roots_legendre
from scipy.stats import norm

from .depth import poilog_logpmf
from .depth_controls import DepthOptions
from .model import nb_logpmf
from .reference_depth import _structured_genes


@dataclass(frozen=True)
class IntegralResult:
    log_value: float
    relative_error: float
    evaluations: int


@lru_cache(maxsize=8)
def _legendre(order):
    nodes, weights = roots_legendre(order)
    nodes.flags.writeable = weights.flags.writeable = False
    return nodes, weights


def _panel_estimates(evaluate, height, left, right):
    half = (right - left) / 2
    mid = (right + left) / 2
    masses = []
    for order in (16, 32):
        x, w = _legendre(order)
        nodes = mid[:, None] + half[:, None] * x
        values = evaluate(nodes.ravel()).reshape(nodes.shape)
        masses.append(half * (np.exp(values - height) @ w))
    return masses[1], np.abs(masses[0] - masses[1])


def _panel_mass(evaluate, height, limits, tolerance, *, refinements=0):
    """Check panel masses at two orders, bisecting underresolved intervals.

    Sum absolute errors across the whole mesh, retaining the error estimate
    of each untouched panel. Unresolved meshes fall back to adaptive QUADPACK.
    Posterior moments still have to converge on independent quadrature orders.
    """
    left, right = limits[:-1], limits[1:]
    values, errors = _panel_estimates(evaluate, height, left, right)
    for step in range(refinements + 1):
        mass, error = values.sum(), errors.sum()
        if not np.isfinite(mass) or mass <= 0 or not np.isfinite(error):
            return None
        target = 0.1 * tolerance * mass
        if error <= target:
            return mass, error, dict(alist=left, blist=right, last=len(left))
        if step == refinements:
            break
        split = errors > target / len(left)
        mid = (left[split] + right[split]) / 2
        lo, hi = np.r_[left[split], mid], np.r_[mid, right[split]]
        refined_values, refined_errors = _panel_estimates(evaluate, height, lo, hi)
        left, right = np.r_[left[~split], lo], np.r_[right[~split], hi]
        values = np.r_[values[~split], refined_values]
        errors = np.r_[errors[~split], refined_errors]
    return None


def _adaptive_integral(
    log_density, centres, *, relative_tolerance=1e-8, batch_panels=False
):
    """Integrate a possibly multimodal 1-D log density without underflow.

    Observation-derived knots bracket narrow competing mixture modes; adaptive
    tail expansion and curvature knots avoid missing a high-depth peak between
    fixed quadrature nodes. Return diagnostics and fail on nonconvergence.
    """
    centres = np.unique(np.asarray(centres, float))
    if not len(centres) or not np.isfinite(centres).all():
        raise ValueError("integration centres must be finite and nonempty")
    lo, hi = float(centres.min() - 8), float(centres.max() + 8)
    evaluations = 0

    def evaluate(x):
        nonlocal evaluations
        evaluations += np.size(x)
        return log_density(x)

    for _ in range(12):
        grid = np.unique(np.r_[np.linspace(lo, hi, max(33, int(hi - lo) + 1)), centres])
        values = np.asarray(evaluate(grid))
        height = float(values.max())
        if not np.isfinite(height):
            raise ArithmeticError(
                "joint gene likelihood has no finite integration mass"
            )
        expand_left, expand_right = values[0] > height - 50, values[-1] > height - 50
        if not expand_left and not expand_right:
            break
        span = hi - lo
        lo -= span / 2 if expand_left else 0
        hi += span / 2 if expand_right else 0
    else:
        raise ArithmeticError("joint gene likelihood tails did not converge")

    peaks = (
        np.flatnonzero((values[1:-1] >= values[:-2]) & (values[1:-1] >= values[2:])) + 1
    )
    knots = []
    for i in peaks:
        fitted = minimize_scalar(
            lambda x: -float(evaluate(x)),
            bounds=(grid[i - 1], grid[i + 1]),
            method="bounded",
            options={"xatol": 1e-10},
        )
        if not fitted.success:
            raise ArithmeticError("joint gene likelihood mode search did not converge")
        mode, value = fitted.x, -fitted.fun
        height = max(height, value)
        h = 1e-3
        curvature = max(
            1e-6,
            (2 * value - float(evaluate(mode - h)) - float(evaluate(mode + h))) / h**2,
        )
        width = min(2.0, 1 / np.sqrt(curvature))
        knots.extend(mode + width * np.array([-10, -6, -1, 0, 1, 6, 10]))
    knots = np.unique(knots)
    knots = knots[(knots > lo) & (knots < hi)]

    if batch_panels and len(knots) <= 64:
        panel = _panel_mass(
            evaluate, height, np.r_[lo, knots, hi], relative_tolerance, refinements=3
        )
        if panel is not None:
            mass, error, mesh = panel
            return height, mass, error, evaluations, mesh

    result = quad(
        lambda x: float(np.exp(evaluate(x) - height)),
        lo,
        hi,
        points=knots,
        epsabs=0,
        epsrel=relative_tolerance,
        limit=max(200, 4 * len(knots)),
        full_output=1,
    )
    mass, error = result[:2]
    if len(result) != 3 or not np.isfinite(mass) or mass <= 0:
        raise ArithmeticError("joint gene likelihood quadrature did not converge")
    if error > relative_tolerance * mass:
        raise ArithmeticError("joint gene likelihood quadrature exceeded its tolerance")
    return height, mass, error, evaluations, result[2]


def _log_integral(log_density, centres, *, relative_tolerance=1e-8):
    height, mass, error, evaluations, _ = _adaptive_integral(
        log_density, centres, relative_tolerance=relative_tolerance
    )
    return IntegralResult(
        float(height + np.log(mass)), float(error / mass), evaluations
    )


def _log_quadrature(
    log_density, centres, moments, *, tolerance=1e-9, weighted_moments=False
):
    """Adaptive continuous density and moment integration, retaining its rule.

    Mode-based Gaussian panels or adaptive QUADPACK intervals supply an
    independent scalar mass check. Increasing Gaussian orders on those
    intervals must also converge for the supplied moments. The returned weights approximate a *continuous* posterior;
    their discrete entropy is not its differential entropy.
    """
    # A sharp inlier and a broad reference tail can fool QUADPACK's local
    # error estimate. A conflicting Gaussian check requires a new adaptive
    # partition, not just more Gaussian nodes on the same intervals.
    targets = (tolerance, max(tolerance / 100, 64 * np.finfo(float).eps))
    for target in dict.fromkeys(targets):
        height, mass, _, _, info = _adaptive_integral(
            log_density,
            centres,
            relative_tolerance=target,
            batch_panels=weighted_moments and target == tolerance,
        )
        result = _checked_rule(
            log_density,
            moments,
            weighted_moments,
            info,
            height + np.log(mass),
            tolerance,
        )
        if result is not None:
            return result
    raise ArithmeticError("shared-reference posterior moments did not converge")


def _checked_rule(
    log_density, moments, weighted_moments, info, expected_log_mass, tolerance
):
    left, right = info["alist"][: info["last"]], info["blist"][: info["last"]]
    previous = None
    for order in (12, 24, 48, 96, 192):
        x, w = _legendre(order)
        nodes = (
            (left[:, None] + right[:, None]) / 2 + (right - left)[:, None] * x / 2
        ).ravel()
        log_weights = np.log(((right - left)[:, None] * w / 2).ravel())
        unnormalized = log_weights + log_density(nodes)
        log_mass = float(logsumexp(unnormalized))
        weights = np.exp(unnormalized - log_mass)
        expected = (
            np.einsum("q,q...->...", weights, moments(nodes))
            if not weighted_moments
            else moments(nodes, weights)
        )
        if previous is not None:
            error = np.max(np.abs(expected - previous) / (1 + np.abs(expected)))
            if abs(log_mass - expected_log_mass) <= tolerance and error <= tolerance:
                return nodes, weights, log_mass, expected
        previous = expected
    return None


class JointDepthLikelihood:
    """Owned gene factors, evaluated on complete barcode fold configurations.

    This first joint implementation accepts binary observation weights. Raising
    densities to arbitrary weights would invalidate the normalized reference-free
    model, so fractional weights are rejected instead of silently reinterpreted.
    Supplied reference-error parameters are used as given, with no hidden HMM or
    gene-order-dependent scale estimation. All-barcode rho=0 genes need exposures.
    """

    def __init__(self, data, model, options, *, outlier_center="cohort"):
        if not isinstance(options, DepthOptions):
            raise TypeError("joint reference likelihood requires DepthOptions")
        if outlier_center not in {"cohort", "dosage"}:
            raise ValueError("outlier center must be cohort or dosage")
        self.outlier_center = outlier_center
        if np.any((data.genes.weight != 0) & (data.genes.weight != 1)):
            raise ValueError(
                "joint gene likelihood requires binary observation weights"
            )
        if len(data.genes.count) and data.genes.gene is None:
            raise ValueError("joint gene likelihood requires explicit gene identifiers")
        if data.genes.gene is not None:
            _, first, inverse = np.unique(
                data.genes.gene, return_index=True, return_inverse=True
            )
            if not np.array_equal(data.genes.marker, data.genes.marker[first][inverse]):
                raise ValueError(
                    "each gene identifier must refer to one genomic marker"
                )
            pairs = np.rec.fromarrays((data.genes.group, data.genes.gene))
            if len(np.unique(pairs)) != len(pairs):
                raise ValueError(
                    "joint gene likelihood requires one record per barcode and gene"
                )
        counts, expected, weights, markers = _structured_genes(data)
        if np.any(weights > 1):
            raise ValueError(
                "joint gene likelihood requires one record per barcode and gene"
            )
        self.data, self.model, self.options = data, model, options
        for name, value in (
            ("counts", counts),
            ("expected", expected),
            ("active", weights > 0),
            ("markers", markers),
        ):
            value = np.array(value, copy=True)
            value.flags.writeable = False
            setattr(self, name, value)
        self.shape = counts.shape

    def _observations(self, gene):
        if not isinstance(gene, (int, np.integer)) or not 0 <= gene < self.shape[1]:
            raise ValueError("gene index outside joint likelihood axis")
        active = self.active[:, gene].copy()
        expected = self.expected[:, gene]
        has_reference = bool(np.any((expected > 0) & active))
        if has_reference:
            # A partially missing expected value has no reference observation;
            # native CellBundle data have a common rho across all barcodes.
            active &= expected > 0
            exposure = expected[active]
        elif self.options.rescue_zero_reference and np.any(active):
            if self.data.exposures is None:
                raise ValueError(
                    "zero-reference joint likelihood requires barcode exposures"
                )
            exposure = self.data.exposures[active]
        else:
            active[:] = False
            exposure = np.empty(0)
        return active, exposure, has_reference

    def gene_log_likelihood(self, gene, folds, parameters, *, relative_only=False):
        """One joint log likelihood, or conditional relative log likelihood.

        ``folds`` has one strictly positive entry per barcode; CN0 uses the
        model's explicit background fold. ``relative_only`` also removes the
        absolute anchor from reference-backed genes for diagnostic comparisons.
        """
        return self.gene_integral(
            gene, folds, parameters, relative_only=relative_only
        ).log_value

    def gene_integral(self, gene, folds, parameters, *, relative_only=False):
        """As gene_log_likelihood, retaining numerical integration diagnostics."""
        folds = np.asarray(folds, float)
        if (
            folds.shape != (self.shape[0],)
            or np.any(~np.isfinite(folds))
            or np.any(folds <= 0)
        ):
            raise ValueError(
                "joint gene folds must be finite, positive and match barcodes"
            )
        active, exposure, has_reference = self._observations(gene)
        if not np.any(active):
            return IntegralResult(0.0, 0.0, 0)
        y = self.counts[active, gene]
        total = int(y.sum())
        p = exposure / exposure.sum()
        cohort_fold = float(p @ folds[active])
        relative_fold = folds[active] / cohort_fold
        relative = relative_only or not has_reference
        if relative and (total == 0 or len(y) == 1):
            return IntegralResult(0.0, 0.0, 0)
        sigma = float(np.sqrt(np.log1p(parameters.alpha)))
        eps = self.options.outlier_probability
        lp, lr = np.log(p), np.log(relative_fold)

        def conditional(t):
            log_median = np.asarray(t)[..., None] + lp
            rate = np.exp(log_median + lr)
            if self.model.depth_family == "nb":
                terms = nb_logpmf(y, rate, parameters.alpha)
            else:
                terms = poilog_logpmf(
                    y, rate, sigma, threads=self.options.likelihood_threads
                )
            if eps:
                outlier = poilog_logpmf(
                    y,
                    rate if self.outlier_center == "dosage" else np.exp(log_median),
                    self.options.outlier_log_sd,
                    threads=self.options.likelihood_threads,
                )
                terms = np.logaddexp(np.log1p(-eps) + terms, np.log(eps) + outlier)
            return terms.sum(-1)

        centres = np.r_[
            np.log(total + 0.5),
            np.log(y + 0.5) - lp - lr,
            np.log(y + 0.5) - lp if eps else [],
        ]
        if relative:
            if parameters.alpha == 0 and eps == 0:
                # Exact Poisson allocation limit, also a normalization oracle.
                value = (
                    gammaln(total + 1) - gammaln(y + 1).sum() + (y * (lp + lr)).sum()
                )
                return IntegralResult(float(value), 0.0, 0)
            result = _log_integral(conditional, centres)
            return IntegralResult(
                result.log_value + np.log(total),
                result.relative_error,
                result.evaluations,
            )

        log_total = float(np.log(exposure.sum()) + parameters.mu + np.log(cohort_fold))

        def component(sd, *, mean_one):
            if sd == 0:
                return IntegralResult(float(conditional(log_total)), 0.0, 1)
            location = log_total - (sd**2 / 2 if mean_one else 0)
            if parameters.alpha == 0 and eps == 0:
                value = (
                    float(poilog_logpmf(total, np.exp(location), sd, threads=1))
                    + gammaln(total + 1)
                    - gammaln(y + 1).sum()
                    + (y * (lp + lr)).sum()
                )
                return IntegralResult(float(value), 1e-8, 0)
            return _log_integral(
                lambda t: conditional(t) + norm.logpdf(t, loc=location, scale=sd),
                np.r_[centres, location - 8 * sd, location, location + 8 * sd],
            )

        inlier = component(self.options.reference_error_sd, mean_one=True)
        eps_gene = self.options.reference_outlier_probability
        if not eps_gene:
            return inlier
        outlier = component(self.options.reference_outlier_log_sd, mean_one=False)
        return IntegralResult(
            float(
                np.logaddexp(
                    np.log1p(-eps_gene) + inlier.log_value,
                    np.log(eps_gene) + outlier.log_value,
                )
            ),
            max(inlier.relative_error, outlier.relative_error),
            inlier.evaluations + outlier.evaluations,
        )

    def log_likelihoods(self, states, parameters, *, relative_only=False):
        """One factor per gene for a barcode × genomic-marker state assignment."""
        states = np.asarray(states)
        if (
            states.shape != self.data.shape
            or not np.issubdtype(states.dtype, np.integer)
            or np.any(states < 0)
            or np.any(states >= len(self.model.states))
        ):
            raise ValueError(
                "joint states must index the model on the barcode × marker grid"
            )
        folds = self.model.depth_folds[states[:, self.markers]]
        return np.array(
            [
                self.gene_log_likelihood(
                    g, folds[:, g], parameters, relative_only=relative_only
                )
                for g in range(self.shape[1])
            ]
        )

    def score(self, states, parameters, *, relative_only=False):
        """Sum joint gene factors, without state/transition/partition priors."""
        return float(
            self.log_likelihoods(states, parameters, relative_only=relative_only).sum()
        )
