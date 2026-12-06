"""Class-balanced ridge multinomial regression on frozen regional observations.

Training has an effective uniform clone prior; the assignment layer subsequently
adds the requested clone prior exactly once. No target transformations are fitted.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from .cell_assignment import _log_cpm


def objective(theta, x, labels, weights, penalty, classes):
    """Weighted mean cross entropy plus half penalty times squared coefficients."""
    beta = theta.reshape(x.shape[1] + 1, classes)
    logits = x @ beta[:-1] + beta[-1]
    loss = np.dot(
        weights, logsumexp(logits, axis=1) - logits[np.arange(len(x)), labels]
    )
    loss += 0.5 * penalty * np.sum(beta[:-1] ** 2)
    residual = softmax(logits, axis=1)
    residual[np.arange(len(x)), labels] -= 1
    residual *= weights[:, None]
    gradient = np.vstack((x.T @ residual + penalty * beta[:-1], residual.sum(0)))
    return float(loss), gradient.ravel()


def features(obs, parameters):
    """RNA standardized on training; allele residuals shrink towards zero at low depth."""
    p = parameters
    eu = p["expression_use"] & obs.expression_available
    x = _log_cpm(obs.expression, obs.libraries)
    x = (x - p["classifier_expression_mean"]) / p["classifier_expression_scale"]
    x[:, ~eu] = 0
    x[(obs.libraries == 0) | (obs.expression[:, eu].sum(1) == 0)] = 0
    a = (obs.haplotype - obs.allele_total * p["classifier_allele_background"]) / (
        obs.allele_total + 10
    )
    a /= p["classifier_allele_scale"]
    a[:, ~(p["allele_use"] & obs.allele_available)] = 0
    return x, a


def fit(obs, labels, barcodes, clones, options, parameters):
    clone_to_idx = {int(c): idx for idx, c in enumerate(clones)}
    ci = np.array([clone_to_idx[int(g)] for g in labels], dtype=np.int64)
    n_clones = len(clones)
    if options.pooling == "barcode":
        _, bc_codes = np.unique(barcodes, return_inverse=True)
        n_bc = int(bc_codes.max()) + 1 if len(bc_codes) else 1
        unit_keys = ci * n_bc + bc_codes
        uniq_units, unit_inv, unit_counts = np.unique(
            unit_keys, return_inverse=True, return_counts=True
        )
        unit_clone = uniq_units // n_bc
        clone_n_units = np.bincount(unit_clone, minlength=n_clones)
        weight = 1.0 / (n_clones * clone_n_units[ci] * unit_counts[unit_inv])
    else:
        clone_counts = np.bincount(ci, minlength=n_clones)
        weight = 1.0 / (n_clones * clone_counts[ci])
    k = obs.expression.shape[1]
    if options.channel == "allele":
        mean = np.zeros(k, dtype=np.float64)
        scale = np.ones(k, dtype=np.float64)
    else:
        raw = _log_cpm(obs.expression, obs.libraries)
        mean = weight @ raw
        scale = np.maximum(np.sqrt(weight @ (raw - mean) ** 2), 0.1)
    if options.channel == "expression":
        background = np.full(k, 0.5, dtype=np.float64)
        allele_scale = np.full(k, 0.02, dtype=np.float64)
    else:
        # A zero-depth locus contributes exactly zero, not a synthetic balanced AF.
        denominator = weight @ obs.allele_total
        background = np.divide(
            weight @ obs.haplotype,
            denominator,
            out=np.full(k, 0.5),
            where=denominator > 0,
        )
        allele = (obs.haplotype - obs.allele_total * background) / (
            obs.allele_total + 10
        )
        allele_scale = np.maximum(np.sqrt(weight @ allele**2), 0.02)
    fitted = dict(
        classifier_expression_mean=mean,
        classifier_expression_scale=scale,
        classifier_allele_background=background,
        classifier_allele_scale=allele_scale,
    )
    p = {**parameters, **fitted}
    if options.channel == "expression":
        eu = p["expression_use"] & obs.expression_available
        x = (_log_cpm(obs.expression, obs.libraries) - mean) / scale
        x[:, ~eu] = 0
        x[(obs.libraries == 0) | (obs.expression[:, eu].sum(1) == 0)] = 0
        matrix = x
    elif options.channel == "allele":
        a = (obs.haplotype - obs.allele_total * background) / (obs.allele_total + 10)
        a /= allele_scale
        a[:, ~(p["allele_use"] & obs.allele_available)] = 0
        matrix = a
    else:
        x, a = features(obs, p)
        matrix = np.column_stack((x, a))
    start = np.zeros((matrix.shape[1] + 1) * n_clones)
    result = minimize(
        objective,
        start,
        args=(matrix, ci, weight, options.discriminant_l2, n_clones),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 1000, "gtol": 1e-7, "ftol": 1e-12},
    )
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError(
            f"cell logistic regression did not converge: {result.message}"
        )
    coefficients = result.x.reshape(matrix.shape[1] + 1, n_clones)
    if options.channel == "expression":
        expr_w = coefficients[:k]
        allele_w = np.zeros((k, n_clones), dtype=np.float64)
    elif options.channel == "allele":
        expr_w = np.zeros((k, n_clones), dtype=np.float64)
        allele_w = coefficients[:k]
    else:
        expr_w = coefficients[:k]
        allele_w = coefficients[k:-1]
    fitted.update(
        classifier_expression_weights=expr_w,
        classifier_allele_weights=allele_w,
        classifier_intercept=coefficients[-1],
        classifier_loss=np.array(result.fun),
        classifier_iterations=np.array(result.nit),
        classifier_gradient_max=np.array(np.max(np.abs(result.jac))),
    )
    return fitted


def score(obs, parameters):
    x, a = features(obs, parameters)
    return x @ parameters["classifier_expression_weights"], a @ parameters[
        "classifier_allele_weights"
    ]
