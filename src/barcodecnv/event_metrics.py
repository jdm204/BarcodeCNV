"""Event diagnostics; no fitted selection threshold or truth labels.

All score differences use natural-log predictive density units, not probabilities.
Spatial permutations are diagnostic perturbations, not a calibrated null test.
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh, solve_triangular
from scipy.stats import theilslopes


def predictive_scorer(y, covariance, prior_sd):
    """Cache covariance solves, then score alternative shared-event designs."""
    factors = [cho_factor(c, lower=True, check_finite=False) for c in covariance]
    solved_y = [cho_solve(f, v, check_finite=False) for f, v in zip(factors, y)]
    prior_precision = np.diag(1 / np.square(prior_sd))

    def score(design):
        solved_a = [cho_solve(f, design, check_finite=False) for f in factors]
        q = [design.T @ v for v in solved_a]
        u = [design.T @ v for v in solved_y]
        result = []
        for s in (0, 1):
            t = 1 - s
            precision = prior_precision + q[s]
            mean = np.linalg.solve(precision, u[s])
            residual = u[t] - q[t] @ mean
            sign, ld = np.linalg.slogdet(
                np.eye(len(mean)) + np.linalg.solve(precision, q[t])
            )
            if sign <= 0:
                raise ArithmeticError("Non-positive predictive determinant")
            gain = 0.5 * (
                2 * mean @ u[t]
                - mean @ q[t] @ mean
                + residual @ np.linalg.solve(precision + q[t], residual)
                - ld
            )
            result.append(gain)
        return np.asarray(result)

    return score


def spatial_shuffle_metrics(
    y, covariance, design, window_ids, *, seed=84014, repeats=32, prior_sd=0.2
):
    """Disrupt the barcode pattern independently in each expression subwindow.

    Identical permutations are used for both cell halves. Data and covariance stay
    paired; column permutations change which barcode effects are shared across bins.
    A single bin cannot inform this diagnostic and receives NaN, not zero evidence.
    """
    names = (
        "shuffle_median",
        "shuffle_q05",
        "shuffle_q95",
        "shuffle_drop",
        "shuffle_drop_q05",
        "shuffle_drop_fraction",
        "shuffle_win_fraction",
    )
    if len(np.unique(window_ids)) < 2:
        return dict(zip(names, [np.nan] * len(names))) | {"shuffle_repeats": 0}
    if repeats < 2:
        raise ValueError("At least two spatial permutations required")
    scorer = predictive_scorer(y, covariance, np.full(design.shape[1], prior_sd))
    observed = scorer(design).min()
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(repeats):
        shuffled = design.copy()
        for window in np.unique(window_ids):
            ix = window_ids == window
            shuffled[ix] = design[ix][:, rng.permutation(design.shape[1])]
        scores.append(scorer(shuffled).min())
    low, median, high = np.quantile(scores, [0.05, 0.5, 0.95])
    return dict(
        zip(
            names,
            [
                median,
                low,
                high,
                observed - median,
                observed - high,
                (observed - median) / abs(observed) if abs(observed) > 1e-8 else np.nan,
                np.mean(observed > np.asarray(scores)),
            ],
        )
    ) | {"shuffle_repeats": repeats}


def add_comparison_metrics(frame):
    """Preserve raw channels plus interpretable event-vs-bin score contrasts."""
    frame = frame.copy()
    frame["expression_shared_minus_separate"] = (
        frame.expression_score - frame.separate_bin_expression_score
    )
    frame["expression_shared_minus_strongest"] = (
        frame.expression_score - frame.strongest_bin_expression_score
    )
    frame["expression_covariance_effect"] = (
        frame.expression_score - frame.independent_expression_score
    )
    # These differences are descriptive: joint and marginal covariance floors differ.
    frame["joint_minus_expression"] = frame.joint_score - frame.expression_score
    frame["joint_minus_hf"] = frame.joint_score - frame.hf_score
    return frame


def add_regression_diagnostics(frame, fit_ids=None):
    """Label-free robust trend residuals, supplied on raw and signed-log scales.

    No threshold: a visual vertical gap depends on the axis transformation.
    Use a fixed candidate universe before comparing datasets or training a filter.
    """
    frame = frame.copy()
    ids = frame.index if fit_ids is None else fit_ids
    fit = frame.loc[ids].dropna(
        subset=["expression_spatial_cosine", "expression_score"]
    )
    x = fit.expression_spatial_cosine.to_numpy()
    lines = {}
    for name, transform in [
        ("raw", lambda a: a),
        ("signed_log", lambda a: np.sign(a) * np.log1p(abs(a) / 10)),
    ]:
        y = transform(fit.expression_score.to_numpy())
        if len(x) < 3 or np.ptp(x) == 0:
            frame["expression_trend_residual_" + name] = np.nan
            continue
        slope, intercept, _, _ = theilslopes(y, x)
        all_y = transform(frame.expression_score.to_numpy())
        residual = (
            all_y - intercept - slope * frame.expression_spatial_cosine.to_numpy()
        )
        frame["expression_trend_residual_" + name] = residual
        lines[name] = dict(slope=float(slope), intercept=float(intercept))
    return frame, lines


def covariance(draws, readfloor):
    empirical = np.atleast_2d(np.cov(draws, rowvar=False))
    chol = np.linalg.cholesky(readfloor)
    whitened = solve_triangular(chol, empirical, lower=True)
    whitened = solve_triangular(chol, whitened.T, lower=True).T
    values, vectors = eigh((whitened + whitened.T) / 2)
    c = chol @ (vectors * np.maximum(values, 1)) @ vectors.T @ chol.T
    return (c + c.T) / 2


def gaussian_predictive(ytrain, Ctrain, ytest, Ctest, A, prior_sd):
    if not len(ytrain):
        return np.nan, None
    prior_precision = np.diag(1 / np.square(prior_sd))
    ct = cho_factor(Ctrain, lower=True, check_finite=False)
    cv = cho_factor(Ctest, lower=True, check_finite=False)
    train = cho_solve(ct, np.column_stack([ytrain, A]), check_finite=False)
    test = cho_solve(cv, np.column_stack([ytest, A]), check_finite=False)
    T = A.T @ train[:, 1:]
    u = A.T @ train[:, 0]
    precision = prior_precision + T
    V = np.linalg.inv(precision)
    m = V @ u
    Q = A.T @ test[:, 1:]
    v = A.T @ test[:, 0]
    r = v - Q @ m
    sign, ld = np.linalg.slogdet(np.eye(len(m)) + V @ Q)
    if sign <= 0:
        raise ArithmeticError("Predictive covariance determinant")
    score = 0.5 * (2 * m @ v - m @ Q @ m + r @ np.linalg.solve(precision + Q, r) - ld)
    return float(score), m


def orient_hf_design(training, design, window_ids):
    """Learn per-window phase reflections on the training half only."""
    windows = np.unique(window_ids)
    vectors = np.array(
        [design[window_ids == w].T @ training[window_ids == w] for w in windows]
    )
    oriented = design.copy()
    if len(windows):
        u, _, _ = np.linalg.svd(vectors, full_matrices=False)
        for w, sign in zip(windows, np.where(u[:, 0] >= 0, 1.0, -1.0)):
            oriented[window_ids == w] *= sign
    return oriented


def hf_spatial_metrics(y, covariance, design, window_ids, lengths, *, seed, repeats):
    """Held-out HF coherence and spatial shuffles with re-fitted orientations.

    Shuffle only observed barcode identities within each window, preserving its
    missingness/coverage pattern. Relearn orientation separately on each training
    half after every shuffle; never use test data to choose phase reflections.
    """
    scorer = predictive_scorer(y, covariance, np.full(design.shape[1], 1.5))
    windows = np.unique(window_ids)

    def evaluate(a):
        return np.array(
            [scorer(orient_hf_design(y[s], a, window_ids))[s] for s in (0, 1)]
        )

    observed = evaluate(design).min()
    cosines = []
    for s in (0, 1):
        oriented = orient_hf_design(y[s], design, window_ids)
        _, mean = gaussian_predictive(
            y[s],
            covariance[s],
            y[1 - s],
            covariance[1 - s],
            oriented,
            np.full(design.shape[1], 1.5),
        )
        values = []
        for w in windows:
            ix = window_ids == w
            expected = oriented[ix] @ mean
            actual = y[1 - s][ix]
            denominator = np.linalg.norm(expected) * np.linalg.norm(actual)
            values.append(
                float(expected @ actual / denominator) if denominator > 1e-12 else 0.0
            )
        cosines.append(values)
    weights = np.array([lengths[w] for w in windows])
    result = {
        "hf_spatial_cosine": float(
            min(np.average(v, weights=weights) for v in cosines)
        ),
        "hf_positive_span_fraction": float(
            min(np.average(np.array(v) > 0, weights=weights) for v in cosines)
        ),
    }
    names = [
        "hf_shuffle_median",
        "hf_shuffle_q05",
        "hf_shuffle_q95",
        "hf_shuffle_drop",
        "hf_shuffle_drop_q05",
        "hf_shuffle_drop_fraction",
        "hf_shuffle_win_fraction",
    ]
    if len(windows) < 2:
        return result | dict.fromkeys(names, np.nan) | {"hf_shuffle_repeats": 0}
    rng = np.random.default_rng(seed)
    perturbed = []
    for _ in range(repeats):
        a = design.copy()
        for w in windows:
            ix = window_ids == w
            eligible = np.flatnonzero(np.any(design[ix] != 0, axis=0))
            perm = np.arange(design.shape[1])
            perm[eligible] = rng.permutation(eligible)
            a[ix] = design[ix][:, perm]
        perturbed.append(evaluate(a).min())
    low, median, high = np.quantile(perturbed, [0.05, 0.5, 0.95])
    return (
        result
        | dict(
            zip(
                names,
                [
                    median,
                    low,
                    high,
                    observed - median,
                    observed - high,
                    (observed - median) / abs(observed)
                    if abs(observed) > 1e-8
                    else np.nan,
                    np.mean(observed > np.asarray(perturbed)),
                ],
            )
        )
        | {"hf_shuffle_repeats": repeats}
    )


def barcode_effect_support(pattern):
    """Participation ratio of centred effect energy, not a barcode count or probability."""
    v = np.asarray(pattern) - np.mean(pattern)
    energy = v * v
    if energy.sum() <= 1e-20:
        return np.nan, np.nan
    weights = energy / energy.sum()
    return float(1 / np.sum(weights**2)), float(weights.max())


def gene_removal_metrics(
    values, counts, gene_counts, gene_ids, libraries, patterns, lengths
):
    """Held-out expression-pattern retention after deleting each individual gene.

    Freeze the training-half continuous pattern and genome-wide centring. This
    is an influence diagnostic, not a refitted likelihood or a two-group test.
    Non-replicating/zero baseline projections have undefined retention.
    """
    lengths = np.asarray(lengths, float)
    lengths = lengths / lengths.sum()
    result = {}
    minima = []
    worst_genes = []
    for side, direction in enumerate(("ab", "ba")):
        test = 1 - side
        pattern = np.asarray(patterns[side], float)
        pattern = pattern - pattern.mean()
        norm = np.linalg.norm(pattern)
        pattern = pattern / norm if norm > 1e-12 else np.zeros_like(pattern)
        projection = np.asarray(values[test]) @ pattern
        baseline = float(lengths @ projection)
        result[f"expression_gene_projection_{direction}"] = baseline
        best, worst = np.nan, None
        if norm > 1e-12 and baseline > 1e-9:
            lib = libraries[test]
            for j, count in enumerate(counts[test]):
                removed = np.asarray(gene_counts[test][j])
                # Recompute regional exposure after deletion; preserve global centring.
                reduced = np.maximum(count[None, :] - removed, 0)
                exposure = reduced.sum(axis=1)[:, None] / lib.sum() * lib
                original = np.log2(
                    (count + 0.5) / (count.sum() / lib.sum() * lib + 0.5)
                )
                delta = np.log2((reduced + 0.5) / (exposure + 0.5)) - original
                retention = 1 + lengths[j] * (delta @ pattern) / baseline
                if len(retention):
                    k = int(np.argmin(retention))
                    if not np.isfinite(best) or retention[k] < best:
                        best, worst = float(retention[k]), str(gene_ids[j][k])
        result[f"expression_leave_gene_retention_{direction}"] = best
        result[f"expression_leave_gene_worst_gene_{direction}"] = worst
        minima.append(best)
        worst_genes.append(worst)
    valid = np.isfinite(minima).all()
    result["expression_leave_gene_retention"] = min(minima) if valid else np.nan
    result["expression_leave_gene_worst_gene"] = (
        worst_genes[int(np.argmin(minima))] if valid else None
    )
    result.update(
        cumulative_gene_removal_metrics(
            values, counts, gene_counts, gene_ids, libraries, patterns, lengths
        )
    )
    return result


def cumulative_gene_removal_metrics(
    values, counts, gene_counts, gene_ids, libraries, patterns, lengths
):
    """Train-rank genes, then delete the top 1/2/3 jointly in held-out cells.

    Rank by the loss of the length-weighted projection after individual deletion
    in training cells, breaking ties by gene ID. Reuse that ranking for cumulative
    held-out deletion; freeze the learned pattern, libraries and global centring.
    Retention is undefined for a nonpositive baseline or too few measured genes.
    This is a projection diagnostic, not a refitted predictive likelihood.
    """
    lengths = np.asarray(lengths, float)
    lengths = lengths / lengths.sum()

    def log_relative(count, library):
        exposure = np.sum(count, axis=-1, keepdims=True) / library.sum() * library
        return np.log2((count + 0.5) / (exposure + 0.5))

    result = {}
    for side, direction in enumerate(("ab", "ba")):
        test = 1 - side
        pattern = np.asarray(patterns[side], float)
        pattern = pattern - pattern.mean()
        norm = np.linalg.norm(pattern)
        pattern = pattern / norm if norm > 1e-12 else np.zeros_like(pattern)
        baseline = float(lengths @ (np.asarray(values[test]) @ pattern))
        losses = {}
        if norm > 1e-12:
            for j, count in enumerate(counts[side]):
                genes = np.asarray(gene_counts[side][j])
                delta = log_relative(
                    np.maximum(count - genes, 0), libraries[side]
                ) - log_relative(count, libraries[side])
                loss = -lengths[j] * (delta @ pattern)
                for gene, effect, measured in zip(
                    gene_ids[j], loss, genes.sum(axis=1) > 0
                ):
                    if measured:
                        gene = str(gene)
                        losses[gene] = losses.get(gene, 0.0) + float(effect)
        ranked = sorted(losses, key=lambda gene: (-losses[gene], gene))
        result[f"expression_removal_measured_genes_{direction}"] = len(ranked)
        for k in (1, 2, 3):
            prefix = f"expression_remove_top{k}"
            selected = ranked[:k] if len(ranked) >= k else []
            result[f"{prefix}_genes_{direction}"] = ";".join(selected) or None
            retained = np.nan
            projection = np.nan
            if selected and norm > 1e-12:
                projection = baseline
                for j, count in enumerate(counts[test]):
                    mask = np.isin(gene_ids[j], selected)
                    removed = np.asarray(gene_counts[test][j])[mask].sum(axis=0)
                    delta = log_relative(
                        np.maximum(count - removed, 0), libraries[test]
                    ) - log_relative(count, libraries[test])
                    projection += float(lengths[j] * (delta @ pattern))
                if baseline > 1e-9:
                    retained = projection / baseline
            result[f"{prefix}_projection_{direction}"] = projection
            result[f"{prefix}_retention_{direction}"] = retained
    for k in (1, 2, 3):
        prefix = f"expression_remove_top{k}"
        v = [result[f"{prefix}_retention_{direction}"] for direction in ("ab", "ba")]
        result[f"{prefix}_retention"] = min(v) if np.isfinite(v).all() else np.nan
    return result
