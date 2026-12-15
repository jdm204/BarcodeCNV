"""Normal expression mixture losses, fits and error diagnostics."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax


def _global_loss_gradient(matrix, log_observed, weights):
    """Matched-normalization log error and its gradient in softmax logits."""
    fitted = matrix @ weights
    if np.any(fitted <= 0):
        raise ValueError("nonpositive mixture prediction on fitting genes")
    total = fitted.sum()
    residual = np.log(fitted / total) - log_observed
    gradient_weights = (2 / len(residual)) * (
        matrix.T @ (residual / fitted) - matrix.sum(axis=0) * (residual.sum() / total)
    )
    gradient = weights * (gradient_weights - weights @ gradient_weights)
    return float(np.mean(residual**2)), gradient


def global_weights(matrix, observed, *, max_iter=2000):
    """Fit mixture shape on selected genes using Optimisers.jl's Adam settings.

    Normalize the mixture, not individual columns: weights retain their meaning
    on the full panel universe when fitting-gene coverage differs by profile.
    """
    logits = np.zeros(matrix.shape[1])
    first = logits.copy()
    second = logits.copy()
    log_observed = np.log(observed)
    beta1_power, beta2_power = 0.9, 0.999
    for _ in range(max_iter):
        weights = softmax(logits)
        _, gradient = _global_loss_gradient(matrix, log_observed, weights)
        first = 0.9 * first + 0.1 * gradient
        second = 0.999 * second + (1 - 0.999) * gradient**2
        logits -= (
            0.05
            * (first / (1 - beta1_power))
            / (np.sqrt(second / (1 - beta2_power)) + 1e-8)
        )
        beta1_power *= 0.9
        beta2_power *= 0.999
    return softmax(logits)


def _pln_loss_gradient(
    matrix,
    log_observed_floored,
    weights,
    log_offset,
    *,
    floor=2e-6,
    inlier_var=0.25,
    outlier_var=6.25,
    outlier_prob=0.05,
):
    """Floored two-component Gaussian-mixture NLL and gradients in logits and log_offset."""
    fitted = matrix @ weights
    exp_offset = float(np.exp(log_offset))
    fc = fitted + floor * exp_offset
    if np.any(fc <= 0):
        raise ValueError("nonpositive floored mixture prediction on fitting genes")
    residual = np.log(fc) - log_offset - log_observed_floored
    log_c_in = np.log(1.0 - outlier_prob) - 0.5 * np.log(2.0 * np.pi * inlier_var)
    log_c_out = np.log(outlier_prob) - 0.5 * np.log(2.0 * np.pi * outlier_var)
    l_in = log_c_in - 0.5 * (residual**2) / inlier_var
    l_out = log_c_out - 0.5 * (residual**2) / outlier_var
    m_max = np.maximum(l_in, l_out)
    e_in = np.exp(l_in - m_max)
    e_out = np.exp(l_out - m_max)
    denom = e_in + e_out
    p_in = e_in / denom
    nll = -float(np.mean(m_max + np.log(denom)))
    psi = residual * (p_in / inlier_var + (1.0 - p_in) / outlier_var)
    grad_weights = (matrix.T @ (psi / fc)) / len(residual)
    grad_logits = weights * (grad_weights - weights @ grad_weights)
    grad_offset = -float(np.mean(psi * (fitted / fc)))
    return nll, grad_logits, grad_offset


def pln_weights(
    matrix,
    observed,
    *,
    max_iter=2000,
    floor=2e-6,
    inlier_var=0.25,
    outlier_var=6.25,
    outlier_prob=0.05,
):
    """Fit mixture weights and scale offset under a PLN outlier-mixture objective."""
    observed = np.asarray(observed, dtype=float)
    log_observed_floored = np.log(observed + floor)
    k = matrix.shape[1]
    w0 = np.full(k, 1.0 / k, dtype=float)
    f0 = matrix @ w0
    pos = (f0 > 0) & (observed > 0)
    if np.any(pos):
        mu = float(np.median(np.log(f0[pos] / observed[pos])))
    else:
        mu = float(
            np.log(max(float(f0.sum()), 1e-12) / max(float(observed.sum()), 1e-12))
        )
    mu = float(np.clip(mu, -20.0, 20.0))

    if k == 1:
        w1 = np.ones(1, dtype=float)
        m, v = 0.0, 0.0
        b1p, b2p = 0.9, 0.999
        for _ in range(min(int(max_iter), 200)):
            _, _, g_mu = _pln_loss_gradient(
                matrix,
                log_observed_floored,
                w1,
                mu,
                floor=floor,
                inlier_var=inlier_var,
                outlier_var=outlier_var,
                outlier_prob=outlier_prob,
            )
            m = 0.9 * m + 0.1 * g_mu
            v = 0.999 * v + 0.001 * (g_mu**2)
            mu -= 0.05 * (m / (1.0 - b1p)) / (np.sqrt(v / (1.0 - b2p)) + 1e-8)
            mu = float(np.clip(mu, -20.0, 20.0))
            b1p *= 0.9
            b2p *= 0.999
        return w1, mu

    theta = np.r_[np.zeros(k, dtype=float), mu]
    first = np.zeros_like(theta)
    second = np.zeros_like(theta)
    b1p, b2p = 0.9, 0.999
    for _ in range(max_iter):
        weights = softmax(theta[:-1])
        _, g_logits, g_mu = _pln_loss_gradient(
            matrix,
            log_observed_floored,
            weights,
            float(theta[-1]),
            floor=floor,
            inlier_var=inlier_var,
            outlier_var=outlier_var,
            outlier_prob=outlier_prob,
        )
        grad = np.r_[g_logits, g_mu]
        first = 0.9 * first + 0.1 * grad
        second = 0.999 * second + 0.001 * (grad**2)
        theta -= 0.05 * (first / (1.0 - b1p)) / (np.sqrt(second / (1.0 - b2p)) + 1e-8)
        theta[-1] = float(np.clip(theta[-1], -20.0, 20.0))
        b1p *= 0.9
        b2p *= 0.999
    return softmax(theta[:-1]), float(theta[-1])


def fit_mixture(matrix, observed, *, max_iter=2000):
    k = matrix.shape[1]
    log_y = np.log(observed)

    def objective(x):
        weights = softmax(np.r_[x[: k - 1], 0.0])
        fitted = matrix @ weights
        residual = np.log(fitted) - log_y + x[-1]
        gradient_weights = matrix.T @ (residual / fitted) / len(observed)
        gradient = (weights * (gradient_weights - weights @ gradient_weights))[: k - 1]
        return 0.5 * np.mean(residual**2), np.r_[gradient, residual.mean()]

    initial = np.zeros(k)
    initial[-1] = np.mean(log_y - np.log(matrix @ np.full(k, 1 / k)))
    result = minimize(
        objective,
        initial,
        method="BFGS",
        jac=True,
        options={"gtol": 1e-7, "maxiter": max_iter},
    )
    converged = bool(result.success and np.max(np.abs(result.jac)) <= 1e-7)
    return softmax(np.r_[result.x[: k - 1], 0.0]), converged


def consensus(votes):
    center = votes.mean(axis=1)
    for _ in range(1000):
        weights = 1 / np.maximum(np.linalg.norm(votes - center[:, None], axis=0), 1e-6)
        following = votes @ weights / weights.sum()
        if np.linalg.norm(following - center) < 1e-8:
            return following
        center = following
    return center


def contiguous_bins(chromosomes, width, offset=0):
    if width < 2 or not 0 <= offset < width:
        raise ValueError("invalid regional bin width or offset")
    bins = []
    tail = min(25, width)
    chromosomes = np.asarray(chromosomes)
    for chrom in dict.fromkeys(chromosomes):
        indices = np.flatnonzero(chromosomes == chrom)
        starts = sorted(
            set([0, *range(offset if offset else width, len(indices), width)])
        )
        local = [
            indices[start:end]
            for start, end in zip(starts, starts[1:] + [len(indices)])
        ]
        if len(local) > 1 and len(local[0]) < tail:
            local[1] = np.r_[local[0], local[1]]
            local.pop(0)
        if len(local) > 1 and len(local[-1]) < tail:
            local[-2] = np.r_[local[-2], local[-1]]
            local.pop()
        bins.extend(local)
    return bins


def regional_weights(matrix, observed, chromosomes, *, bin_genes=200, max_iter=2000):
    if bin_genes < 2:
        raise ValueError("regional bin_genes must be at least two")
    if matrix.shape[1] == 1:
        return np.ones(1), dict(informative_bins=[0, 0], failed_bins=0)
    results = []
    informative = []
    failures = 0
    for offset in (0, bin_genes // 2):
        votes = []
        for indices in contiguous_bins(chromosomes, bin_genes, offset):
            selected = indices[observed[indices] > 0]
            if len(selected) < 2:
                continue
            shapes = np.log(matrix[selected])
            shapes -= shapes.mean(axis=0)
            if np.max(np.abs(shapes - shapes[:, [0]])) <= 1e-8:
                continue
            weights, converged = fit_mixture(
                matrix[selected], observed[selected], max_iter=max_iter
            )
            failures += not converged
            votes.append(weights)
        if not votes:
            raise ValueError(
                "regional reference mixture is unidentified: no informative bins in a boundary layout"
            )
        informative.append(len(votes))
        results.append(consensus(np.array(votes).T))
    if failures:
        raise RuntimeError(
            f"regional reference fitting did not converge in {failures} bins; increase --reference-iterations"
        )
    return np.mean(results, axis=0), dict(
        informative_bins=informative, failed_bins=failures
    )


def fit_reference_weights(
    matrix,
    observed_sub,
    obs_total,
    *,
    method,
    max_iter,
    bin_genes,
    chromosomes=None,
    order=None,
):
    """Fit on selected genes, retaining the full library size for the PLN offset."""
    details = {}
    if method == "pln":
        fit_umi_total = float(observed_sub.sum())
        observed_full = observed_sub / obs_total
        floor = 2e-6
        weights, log_offset = pln_weights(
            matrix, observed_full, max_iter=max_iter, floor=floor
        )
        nll, grad_logits, grad_offset = _pln_loss_gradient(
            matrix,
            np.log(observed_full + floor),
            weights,
            log_offset,
            floor=floor,
        )
        floored_residuals = (
            np.log(matrix @ weights + floor * np.exp(log_offset))
            - log_offset
            - np.log(observed_full + floor)
        )
        centered_residuals = floored_residuals - floored_residuals.mean()
        positive = (observed_sub > 0) & ((matrix @ weights) > 0)
        if np.any(positive):
            obs_pos = observed_sub[positive] / observed_sub[positive].sum()
            loss, _ = _global_loss_gradient(matrix[positive], np.log(obs_pos), weights)
        else:
            loss = 0.0
        details["termination"] = "fixed_iteration_budget; not a convergence guarantee"
        details["objective"] = "pln_outlier_mixture_with_floored_log_offset"
        details["pooled_umi_total"] = float(obs_total)
        details["fitting_umi_total"] = fit_umi_total
        details["pln_nll"] = float(nll)
        details["floored_msle"] = float(np.mean(centered_residuals**2))
        details["median_abs_log_error"] = float(np.median(np.abs(floored_residuals)))
        details["mad_log_error"] = float(
            np.median(np.abs(floored_residuals - np.median(floored_residuals)))
        )
        details["log_offset"] = float(log_offset)
        details["logit_gradient_max_abs"] = float(np.max(np.abs(grad_logits)))
        details["offset_gradient_abs"] = float(abs(grad_offset))
        details["mean_squared_log_error"] = float(loss)
        gene_count = int(np.count_nonzero(positive))
    elif method == "global":
        observed = observed_sub / observed_sub.sum()
        floored_matrix = np.maximum(matrix, 1e-12)
        weights = global_weights(floored_matrix, observed, max_iter=max_iter)
        details["termination"] = "fixed_iteration_budget; not a convergence guarantee"
        loss, gradient = _global_loss_gradient(
            floored_matrix, np.log(observed), weights
        )
        details["mean_squared_log_error"] = loss
        details["logit_gradient_max_abs"] = float(np.max(np.abs(gradient)))
        details["objective"] = (
            "mean_squared_log_error_after_normalizing_observed_and_mixture_on_fitting_genes"
        )
        gene_count = int(np.count_nonzero(observed))
    else:
        observed = observed_sub / observed_sub.sum()
        weights, details = regional_weights(
            np.maximum(matrix[order], 1e-12),
            observed[order],
            chromosomes[order],
            bin_genes=bin_genes,
            max_iter=max_iter,
        )
        # Report the same global diagnostic for regional fits, without changing
        # their objective. As for global fitting, exclude unobserved genes and
        # normalize both profiles on the genes contributing to the error.
        positive = observed > 0
        loss, _ = _global_loss_gradient(
            np.maximum(matrix[positive], 1e-12), np.log(observed[positive]), weights
        )
        details["mean_squared_log_error"] = loss
        gene_count = int(np.count_nonzero(observed))
    details["mean_squared_log_error_gene_count"] = gene_count
    return weights, details
