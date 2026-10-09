"""Frozen robust metric-mixture selector from the transfer experiments."""

import warnings

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.special import logsumexp


def select_mixture(frame, options, kind):
    features = options.features
    if features == "auto":
        features = "dual" if kind == "dual" else "expression_shuffle"
    columns = ["expression_score", "expression_spatial_cosine"]
    if features != "expression":
        columns.append("shuffle_drop")
    if features == "dual":
        columns.append("hf_score")
    # Missing expression must never turn an allele-only event into an expression
    # hit through imputation. That event can still enter through the HF route.
    eligible = np.isfinite(frame.expression_score) & np.isfinite(
        frame.expression_spatial_cosine
    )
    d = frame.loc[eligible]
    columns = [c for c in columns if np.isfinite(d[c]).any()]
    summary = {"features": features, "columns": columns, "eligible": d.index.tolist()}
    if len(d) < 3:
        return set(), {**summary, "mixture_k": 1, "status": "too_few_candidates"}
    x = d[columns].to_numpy(dtype=float, copy=True)
    x[~np.isfinite(x)] = np.nan
    for j, c in enumerate(columns):
        if c != "expression_spatial_cosine":
            x[:, j] = np.sign(x[:, j]) * np.log1p(abs(x[:, j]) / 10)
    x = np.where(np.isnan(x), np.nanmedian(x, axis=0), x)
    x = (x - np.median(x, axis=0)) / np.maximum(
        np.quantile(x, 0.75, axis=0) - np.quantile(x, 0.25, axis=0), 0.1
    )
    fits = []
    for k in range(
        1, min(options.max_components, len(x) // 3, len(np.unique(x, axis=0))) + 1
    ):
        best = None
        for seed in range(options.starts):
            # Empty initial clusters are harmless: EM below floors variance and
            # gives zero-responsibility components negligible positive mass.
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="One of the clusters is empty.*",
                    category=UserWarning,
                )
                means, _ = kmeans2(x, k, minit="++", seed=options.seed + seed)
            var = np.full((k, x.shape[1]), max(np.var(x), 0.1))
            weights = np.ones(k) / k
            old = -np.inf
            converged = False
            for _ in range(options.max_iterations):
                lp = _density(x, means, var, weights)
                ll = logsumexp(lp, axis=1)
                resp = np.exp(lp - ll[:, None])
                nk = resp.sum(0) + 1e-10
                means = resp.T @ x / nk[:, None]
                var = np.maximum(
                    np.einsum(
                        "nk,nkd->kd", resp, (x[:, None, :] - means[None, :, :]) ** 2
                    )
                    / nk[:, None],
                    0.1,
                )
                weights = nk / nk.sum()
                if abs(ll.sum() - old) < 1e-7:
                    converged = True
                    break
                old = ll.sum()
            lp = _density(x, means, var, weights)
            bic = float(
                -2 * logsumexp(lp, axis=1).sum()
                + (k * (2 * x.shape[1]) + k - 1) * np.log(len(x))
            )
            if best is None or bic < best[0]:
                best = bic, lp.argmax(1), converged
        fits.append((best[0], k, best[1], best[2]))
    _, k, labels, converged = min(fits, key=lambda v: v[0])
    ids = set()
    if k > 1:
        high = max(
            np.unique(labels),
            key=lambda g: d.expression_score.to_numpy()[labels == g].mean(),
        )
        ids = set(d.index[labels == high])
    return ids, {
        **summary,
        "mixture_k": k,
        "status": "separated" if k > 1 else "unseparated",
        "converged": converged,
        "bic": {str(v[1]): v[0] for v in fits},
        "clusters": {str(i): int(g) for i, g in zip(d.index, labels)},
    }


def _density(x, means, var, weights):
    return (
        -0.5
        * np.sum(
            np.log(2 * np.pi * var)[None, :, :]
            + (x[:, None, :] - means[None, :, :]) ** 2 / var[None, :, :],
            axis=2,
        )
        + np.log(weights)[None, :]
    )
