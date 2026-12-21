"""Class-balanced ridge multinomial regression on frozen regional observations.

Training has an effective uniform clone prior; the assignment layer subsequently
adds the requested clone prior exactly once. No target transformations are fitted.
"""

import numpy as np

from ..core.numerics.discriminant import fit_classifier, log_cpm, training_weights


def features(obs, parameters):
    """Standardize regional expression using the training set."""
    eu = parameters["expression_use"] & obs.expression_available
    x = log_cpm(obs.expression, obs.libraries)
    x = (x - parameters["classifier_expression_mean"]) / parameters[
        "classifier_expression_scale"
    ]
    x[:, ~eu] = 0
    x[(obs.libraries == 0) | (obs.expression[:, eu].sum(1) == 0)] = 0
    return x


def fit(obs, ci, units, n_clones, options, parameters):
    weight = training_weights(ci, n_clones, units)
    raw = log_cpm(obs.expression, obs.libraries)
    mean = weight @ raw
    scale = np.maximum(np.sqrt(weight @ (raw - mean) ** 2), 0.1)
    fitted = dict(classifier_expression_mean=mean, classifier_expression_scale=scale)
    matrix = features(obs, {**parameters, **fitted})
    result = fit_classifier(matrix, ci, weight, options.discriminant_l2, n_clones)
    coefficients = result.x.reshape(matrix.shape[1] + 1, n_clones)
    fitted.update(
        classifier_expression_weights=coefficients[:-1],
        classifier_intercept=coefficients[-1],
        classifier_loss=np.array(result.fun),
        classifier_iterations=np.array(result.nit),
        classifier_gradient_max=np.array(np.max(np.abs(result.jac))),
    )
    return fitted


def score(obs, parameters):
    return features(obs, parameters) @ parameters["classifier_expression_weights"]
