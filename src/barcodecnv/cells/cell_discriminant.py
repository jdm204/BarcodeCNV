"""Class-balanced ridge multinomial regression on frozen regional observations.

Training has an effective uniform clone prior; the assignment layer subsequently
adds the requested clone prior exactly once. No target transformations are fitted.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax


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
    x = np.log1p(1e4 * obs.expression / np.maximum(obs.libraries[:, None], 1))
    x = (x - p["classifier_expression_mean"]) / p["classifier_expression_scale"]
    x[:, ~(p["expression_use"] & obs.expression_available)] = 0
    x[(obs.libraries == 0) | (obs.expression.sum(1) == 0)] = 0
    a = (obs.haplotype - obs.allele_total * p["classifier_allele_background"]) / (
        obs.allele_total + 10
    )
    a /= p["classifier_allele_scale"]
    a[:, ~(p["allele_use"] & obs.allele_available)] = 0
    return x, a


def fit(obs, labels, barcodes, clones, options, parameters):
    ci = np.array([clones.index(int(g)) for g in labels])
    weight = np.zeros(len(labels))
    for clone in clones:
        mask = labels == clone
        if options.pooling == "barcode":
            members = np.unique(barcodes[mask])
            for barcode in members:
                unit = mask & (barcodes == barcode)
                weight[unit] = 1 / (len(clones) * len(members) * unit.sum())
        else:
            weight[mask] = 1 / (len(clones) * mask.sum())
    raw = np.log1p(1e4 * obs.expression / obs.libraries[:, None])
    mean = weight @ raw
    scale = np.maximum(np.sqrt(weight @ (raw - mean) ** 2), 0.1)
    # A zero-depth locus contributes exactly zero, not a synthetic balanced AF.
    denominator = weight @ obs.allele_total
    background = np.divide(
        weight @ obs.haplotype,
        denominator,
        out=np.full(raw.shape[1], 0.5),
        where=denominator > 0,
    )
    allele = (obs.haplotype - obs.allele_total * background) / (obs.allele_total + 10)
    allele_scale = np.maximum(np.sqrt(weight @ allele**2), 0.02)
    fitted = dict(
        classifier_expression_mean=mean,
        classifier_expression_scale=scale,
        classifier_allele_background=background,
        classifier_allele_scale=allele_scale,
    )
    p = {**parameters, **fitted}
    x, a = features(obs, p)
    if options.channel == "allele":
        x[:] = 0
    if options.channel == "expression":
        a[:] = 0
    matrix = np.column_stack((x, a))
    start = np.zeros((matrix.shape[1] + 1) * len(clones))
    result = minimize(
        objective,
        start,
        args=(matrix, ci, weight, options.discriminant_l2, len(clones)),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 1000, "gtol": 1e-7, "ftol": 1e-12},
    )
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError(
            f"cell logistic regression did not converge: {result.message}"
        )
    coefficients = result.x.reshape(matrix.shape[1] + 1, len(clones))
    k = raw.shape[1]
    fitted.update(
        classifier_expression_weights=coefficients[:k],
        classifier_allele_weights=coefficients[k:-1],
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
