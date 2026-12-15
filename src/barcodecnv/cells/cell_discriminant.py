"""Class-balanced ridge multinomial regression on frozen regional observations.

Training has an effective uniform clone prior; the assignment layer subsequently
adds the requested clone prior exactly once. No target transformations are fitted.
"""

import numpy as np

from ..core.numerics.discriminant import fit_classifier, log_cpm, training_weights


def features(obs, parameters):
    """RNA standardized on training; allele residuals shrink towards zero at low depth."""
    p = parameters
    eu = p["expression_use"] & obs.expression_available
    x = log_cpm(obs.expression, obs.libraries)
    x = (x - p["classifier_expression_mean"]) / p["classifier_expression_scale"]
    x[:, ~eu] = 0
    x[(obs.libraries == 0) | (obs.expression[:, eu].sum(1) == 0)] = 0
    a = (obs.haplotype - obs.allele_total * p["classifier_allele_background"]) / (
        obs.allele_total + 10
    )
    a /= p["classifier_allele_scale"]
    a[:, ~(p["allele_use"] & obs.allele_available)] = 0
    return x, a


def fit(obs, ci, units, n_clones, options, parameters):
    weight = training_weights(ci, n_clones, units)
    k = obs.expression.shape[1]
    if options.channel == "allele":
        mean = np.zeros(k, dtype=np.float64)
        scale = np.ones(k, dtype=np.float64)
    else:
        raw = log_cpm(obs.expression, obs.libraries)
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
        x = (log_cpm(obs.expression, obs.libraries) - mean) / scale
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
    result = fit_classifier(matrix, ci, weight, options.discriminant_l2, n_clones)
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
