"""Class-balanced weights and ridge multinomial regression."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax


def log_cpm(y, libraries):
    denom = np.where(libraries[:, None] > 0, libraries[:, None], 1.0)
    return np.log1p(1e4 * y / denom)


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


def training_weights(ci, n_clones, units):
    if units is not None:
        unit_clone, unit_inv, unit_counts = units
        clone_n_units = np.bincount(unit_clone, minlength=n_clones)
        weight = 1.0 / (n_clones * clone_n_units[ci] * unit_counts[unit_inv])
    else:
        clone_counts = np.bincount(ci, minlength=n_clones)
        weight = 1.0 / (n_clones * clone_counts[ci])
    return weight


def fit_classifier(matrix, ci, weight, penalty, n_clones):
    start = np.zeros((matrix.shape[1] + 1) * n_clones)
    result = minimize(
        objective,
        start,
        args=(matrix, ci, weight, penalty, n_clones),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 1000, "gtol": 1e-7, "ftol": 1e-12},
    )
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError(
            f"cell logistic regression did not converge: {result.message}"
        )
    return result
