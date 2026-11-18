"""A conditional expression calibration step for native clone fits."""

import logging
from dataclasses import dataclass, replace
from functools import cache

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from .cohort_partition import validate_disjoint_domains
from .fitting import FitOptions
from .reference_variational import _CountTerms


@dataclass(frozen=True)
class CohortDepthUpdate:
    parameters: object
    objective_gain: float
    converged: bool
    message: str
    evaluations: int
    observations: int


def fit_cohort_depth_step(domains, *, options=FitOptions()):
    """Fit offset and dispersion for a set of disjoint native training domains.

    Each (workspace, posterior, resets) triple supplies the fitted joint state,
    phase and gene-scale distributions. This variational M-step maximizes
    expected expression log likelihood with those distributions held fixed.
    Reference-free genes inform dispersion and have no absolute offset term.
    The objective gain is relative to the supplied parameters.
    """
    domains = tuple(domains)
    if not domains:
        raise ValueError("provide at least one fitted domain")
    validate_disjoint_domains([work for work, _, _ in domains])
    first = domains[0][0].reference
    model, initial = first.depth.model, first.parameters
    # Collapse orientations sharing an absolute copy number before evaluating depth.
    copies, indices, inverse = np.unique(
        [s.total_cn for s in model.states], return_index=True, return_inverse=True
    )
    observations = []
    for work, post, _ in domains:
        ref = work.reference
        if ref.depth.model != model or ref.parameters != initial:
            raise ValueError("domains must share a starting model and calibration")
        members = list(post.barcode_to_clone or range(ref.depth.shape[0]))
        for mass, chains, factors in zip(
            post.component_weights, post.cn_chains, post.reference_factors, strict=True
        ):
            if not mass:
                continue
            if tuple(f.gene for f in factors.genes) != ref.genes:
                raise ValueError("calibration requires saved gene-scale distributions")
            probs = np.array([c.probabilities for c in chains])[members]
            by_copy = np.stack(
                [probs[..., inverse == i].sum(axis=-1) for i in range(len(copies))],
                axis=-1,
            )
            for f in factors.genes:
                if not len(f.nodes):
                    continue
                active, exposure, referenced = ref.depth._observations(f.gene)
                marker = ref.local[int(ref.depth.markers[f.gene])]
                seg = np.searchsorted(post.cuts, marker, side="right") - 1
                exposure = exposure if referenced else exposure / exposure.sum()
                observations.append(
                    (
                        ref.depth.counts[active, f.gene],
                        np.log(exposure),
                        referenced,
                        f.nodes,
                        mass * f.weights,
                        by_copy[active, seg],
                        ref.depth.options,
                    )
                )
    if not observations:
        return CohortDepthUpdate(
            initial, 0.0, True, "no informative expression observations", 0, 0
        )

    log_folds = np.log(model.depth_folds[indices])

    @cache
    def score(mu, log_sigma):
        sigma = np.exp(log_sigma)
        alpha = np.expm1(sigma**2)
        value = 0.0
        for (
            counts,
            exposure,
            anchored,
            nodes,
            weights,
            states,
            depth_options,
        ) in observations:
            rates = exposure[:, None] + log_folds + (mu if anchored else 0)
            terms = _CountTerms(
                counts,
                rates,
                slice(None),
                model.depth_family,
                alpha,
                sigma,
                depth_options,
            )
            # Bound the temporary node x barcode x copy tensor on deep cohorts.
            size = max(1, 131072 // rates.size)
            for i in range(0, len(nodes), size):
                block = slice(i, i + size)
                value += np.einsum(
                    "q,qbk,bk->", weights[block], terms(nodes[block]), states
                )
        if not np.isfinite(value):
            raise ArithmeticError("nonfinite conditional depth calibration objective")
        return float(value)

    low, high = 0.5 * np.log(np.log1p(options.alpha_bounds))
    initial_log_sigma = (
        0.5 * np.log(np.log1p(initial.alpha)) if initial.alpha else -np.inf
    )
    has_anchor = any(row[2] for row in observations)
    offset_bounds = options.offset_bounds if has_anchor else (initial.mu, initial.mu)
    bounds = [offset_bounds, (low, high)]
    start = [np.clip(initial.mu, *bounds[0]), np.clip(initial_log_sigma, low, high)]
    scale = sum(
        len(counts) * weights.sum() for counts, _, _, _, weights, _, _ in observations
    )

    def objective(x):
        return -score(*x) / scale

    baseline = -score(initial.mu, initial_log_sigma)
    opt = minimize(
        objective,
        start,
        method="L-BFGS-B",
        jac="3-point",
        bounds=bounds,
        options=dict(
            ftol=1e-12, gtol=1e-6, maxls=40, maxiter=options.calibration_max_iterations
        ),
    )
    mu, log_sigma = opt.x[:2]
    return CohortDepthUpdate(
        replace(initial, mu=float(mu), alpha=float(np.expm1(np.exp(2 * log_sigma)))),
        float(baseline + score(mu, log_sigma)),
        bool(opt.success),
        str(opt.message),
        score.cache_info().misses,
        round(scale),
    )


@dataclass(frozen=True)
class CohortDepthCalibration:
    parameters: object
    domains: tuple
    history: tuple
    converged: bool


def _shift_reference_scales(domains, mu, bounds):
    """Shift anchored log scales opposite the offset, preserving every count rate.

    Translation preserves differential entropy. Its only cost is the change
    in expected gene log prior. The next E-step optimizes each gene factor at
    the new parameters. A prior containing a point mass prevents translation.
    """
    laws = {}
    for work, post, _ in domains:
        ref = work.reference
        opt = ref.depth.options
        for mass, factors in zip(
            post.component_weights, post.reference_factors, strict=True
        ):
            for gene in factors.genes:
                if (
                    not mass
                    or not len(gene.nodes)
                    or not ref.depth._observations(gene.gene)[2]
                ):
                    continue
                if opt.reference_error_sd == 0:
                    return 0.0, 0.0
                key = (
                    opt.reference_error_sd,
                    opt.reference_outlier_probability,
                    opt.reference_outlier_log_sd,
                )
                laws.setdefault(key, []).append((gene.nodes, mass * gene.weights))
    if not laws:
        return 0.0, 0.0
    samples = [
        (
            sd,
            eps,
            tail,
            np.concatenate([x for x, _ in entries]),
            np.concatenate([w for _, w in entries]),
        )
        for (sd, eps, tail), entries in laws.items()
    ]

    def log_prior(shift):
        value = 0.0
        for sd, eps, tail, nodes, weights in samples:
            t = nodes - shift
            # Common Gaussian normalization cancels between the two offsets.
            lp = -0.5 * ((t + 0.5 * sd**2) / sd) ** 2 - np.log(sd)
            if eps:
                lp = np.logaddexp(
                    np.log1p(-eps) + lp, np.log(eps / tail) - 0.5 * (t / tail) ** 2
                )
            value += weights @ lp
        return value

    fit = minimize_scalar(
        lambda x: -log_prior(x),
        bounds=(bounds[0] - mu, bounds[1] - mu),
        method="bounded",
    )
    gain = -fit.fun - log_prior(0)
    return (float(fit.x), float(gain)) if fit.success and gain > 0 else (0.0, 0.0)


def calibrate_cohort_depth(
    domains, *, max_iterations=30, tolerance=1e-6, options=FitOptions()
):
    """Alternate native posterior refits with joint offset/dispersion updates.

    Shared cuts and clone memberships are fixed to the training fit. The
    frequency/reset priors, shared gene effects, allele/phase model and barcode
    outlier law are inherited from each domain. Convergence uses improvement
    in penalized ELBO per active expression observation. Returned domains and
    parameters describe the same last iterate.
    """
    from .count_boundary_transitions import reset_log_prior
    from .reference_variational import SharedReferenceFactors
    from .segment_frequencies import _relax_frequencies, frequency_log_prior

    domains = tuple(domains)
    if not domains:
        raise ValueError("calibration requires at least one fitted domain")
    domains[0][0]._validate_iteration_options(max_iterations, tolerance)
    pars = domains[0][0].reference.parameters

    def bound(work, post, resets):
        value = post.log_evidence_lower_bound
        if post.profiled_frequencies is not None:
            value += frequency_log_prior(
                work.prior, post.profiled_frequencies, post.redraw_strength
            )
            value += reset_log_prior(resets, *post.reset_prior)
        return float(value)

    def record():
        return dict(mu=pars.mu, alpha=pars.alpha, score=sum(bound(*d) for d in domains))

    history = [record()]
    original = tuple(w for w, _, _ in domains)
    for _ in range(max_iterations):
        update = fit_cohort_depth_step(domains, options=options)
        if not update.converged:
            raise RuntimeError(
                f"conditional depth calibration failed: {update.message}"
            )
        if update.evaluations == 0:
            return CohortDepthCalibration(pars, domains, tuple(history), True)
        pars = update.parameters
        shift, prior_gain = _shift_reference_scales(
            domains, pars.mu, options.offset_bounds
        )
        pars = replace(pars, mu=pars.mu + shift)
        updated = []
        for base, (work, post, resets) in zip(original, domains, strict=True):
            w = base._restore(post)
            ref = work.reference
            w.reference = SharedReferenceFactors(
                ref.depth.data,
                ref.depth.model,
                pars,
                ref.depth.options,
                work.marker_indices,
            )
            phase, constants = w._update_phase(post.cn_chains, post.cuts)
            if post.profiled_frequencies is None:
                fitted, _, _, _, ok = w._relax(
                    phase, constants, post.cuts, resets, 150, 1e-7, len(phase), 1
                )
            else:
                fitted, profile, _, ok = _relax_frequencies(
                    w,
                    phase,
                    post.cuts,
                    post.profiled_frequencies,
                    resets,
                    post.redraw_strength,
                    post.reset_prior,
                    150,
                    1e-7,
                )
                resets = profile.resets
            if not ok:
                raise RuntimeError(
                    "native posterior failed to converge during calibration"
                )
            updated.append(
                (w, replace(fitted, inferred_groups=post.inferred_groups), resets)
            )
        domains = tuple(updated)
        current = record()
        predicted = history[-1]["score"] + update.objective_gain + prior_gain
        # Reoptimizing the nuisance distributions must at least retain the M-step gain.
        work._check_ascent(predicted, current["score"])
        work._check_ascent(history[-1]["score"], current["score"])
        gain = current["score"] - history[-1]["score"]
        history.append(current)
        logging.getLogger("barcodecnv").info(
            "Shared-reference depth calibration iteration %d, offset %.6g, dispersion %.6g, bound improvement %.6g",
            len(history) - 1,
            pars.mu,
            pars.alpha,
            gain,
        )
        if gain <= update.observations * tolerance:
            return CohortDepthCalibration(pars, domains, tuple(history), True)
    return CohortDepthCalibration(pars, domains, tuple(history), False)
