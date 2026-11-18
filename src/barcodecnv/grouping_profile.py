"""Collapsed clone-genotype mixture; an optional regional grouper.

Discrete regional genotypes are integrated exactly conditional on a partition.
Partition search is MAP optimisation, NOT posterior sampling.
"""

import numpy as np
from scipy.special import gammaln, logsumexp, softmax

from .cohort_root import root_message, root_region_evidence


def canonical(z):
    labels = {value: index for index, value in enumerate(dict.fromkeys(z))}
    return np.array([labels[value] for value in z])


def shared_state_log_weights(x, prior):
    """Unnormalised regional state posterior conditional on shared clone identity."""
    return x.sum(0) + np.log(prior)


def cluster_score(x, prior):
    return logsumexp(shared_state_log_weights(x, prior), axis=-1).sum()


def objective(x, z, prior, alpha=1.0, size_prior_weight=0.5):
    return sum(
        cluster_score(x[z == g], prior)
        + size_prior_weight * gammaln(sum(z == g))
        + np.log(alpha)
        for g in set(z)
    )


def polish(x, z, rng, evaluate, options):
    z = canonical(z)
    score = evaluate(z)
    exhausted = True
    for _iteration in range(options.max_passes):
        moved = False
        for b in rng.permutation(len(z)):
            moves = []
            for g in range(z.max() + 2):
                v = z.copy()
                v[b] = g
                v = canonical(v)
                moves.append((evaluate(v), v))
            s, v = max(moves, key=lambda v: v[0])
            if s > score + options.tolerance:
                z, score = v, s
                moved = True
        if not moved:
            exhausted = False
            break
    return z, score, exhausted


def fit(x, prior, options, *, cluster_evidence=None, incompatible=()):
    alpha = options.alpha
    cache = {}

    eta = options.root_divergence
    if eta is not None and cluster_evidence is not None:
        raise ValueError("cohort-root grouping requires per-state likelihoods")
    log_prior = np.broadcast_to(np.log(prior), x.shape[1:])
    # Root caches store region-by-state matrices. Limit their total bytes.
    max_entries = (
        options.cache_size
        if eta is None
        else max(1, min(options.cache_size, (32 << 20) // max(1, log_prior.nbytes)))
    )
    partition_cache = {}

    def evaluate(z):
        if eta is not None:
            key = canonical(z).tobytes()
            if key in partition_cache:
                return partition_cache[key]
        if any(z[a] == z[b] for a, b in incompatible):
            return -np.inf
        total = 0.0
        root = log_prior.copy() if eta is not None else None
        for g in set(z):
            members = tuple(np.flatnonzero(z == g))
            if members not in cache:
                if len(cache) >= max_entries:
                    cache.clear()
                if eta is not None:
                    likelihood = root_message(x[list(members)].sum(0), prior, eta)
                elif cluster_evidence is None:
                    likelihood = cluster_score(x[list(members)], prior)
                else:
                    likelihood = cluster_evidence(members)
                size_score = options.size_prior_weight * gammaln(len(members)) + np.log(
                    alpha
                )
                cache[members] = likelihood, size_score
            likelihood, size_score = cache[members]
            total += size_score
            if root is None:
                total += likelihood
            else:
                root += likelihood
        if root is not None:
            total += root_region_evidence(root).sum()
            if len(partition_cache) >= options.cache_size:
                partition_cache.clear()
            partition_cache[key] = total
        return total

    return search_partitions(
        x, options, evaluate, incompatible=incompatible, screen_blocks=eta is not None
    )


def search_partitions(
    x, options, evaluate, *, incompatible=(), screen_blocks=False, initial=None
):
    """Search a supplied partition objective; site-wise patterns only propose moves."""
    rng = np.random.default_rng(options.seed)
    n = len(x)
    starts = [np.zeros(n, int), np.arange(n)]
    starts += [
        rng.integers(0, rng.integers(2, min(n, 7) + 1), n)
        for _ in range(options.restarts)
        if n > 1
    ]
    if initial is not None:
        starts.insert(0, canonical(initial))
    starts = [z for z in starts if all(z[a] != z[b] for a, b in incompatible)]
    best = None
    trace = []
    budget_exhausted = False
    for j, start in enumerate(starts):
        z, score, exhausted = polish(x, start, rng, evaluate, options)
        budget_exhausted |= exhausted
        stopped = False
        for step in range(options.max_rounds):
            proposals = []
            groups = list(set(z))
            for a in groups:
                for b in groups:
                    if b <= a:
                        continue
                    v = z.copy()
                    v[v == b] = a
                    proposals.append(("merge", canonical(v)))
                members = np.flatnonzero(z == a)
                if len(members) < 2:
                    continue
                # Single-barcode split plus random and region-state-based splits.
                for b in members:
                    v = z.copy()
                    v[b] = z.max() + 1
                    proposals.append(("split_one", v))
                for _ in range(options.random_splits):
                    take = rng.choice(
                        members, size=rng.integers(1, len(members)), replace=False
                    )
                    v = z.copy()
                    v[take] = z.max() + 1
                    proposals.append(("split_random", v))
                for r in range(x.shape[1]):
                    state = x[members, r].argmax(1)
                    for s in set(state):
                        take = members[state == s]
                        if len(take) == len(members):
                            continue
                        v = z.copy()
                        v[take] = z.max() + 1
                        proposals.append(("split_region", v))
            # Polish every proposal: moves can be undone and all barcodes reassigned.
            improved = (score, z, "none")
            if screen_blocks and proposals:
                # For the coupled search, score distinct block moves first.
                # Polish the best improving block proposal before the next round.
                unique = {canonical(v).tobytes(): (kind, v) for kind, v in proposals}
                kind, v = max(unique.values(), key=lambda item: evaluate(item[1]))
                proposals = (
                    [(kind, v)] if evaluate(v) > score + options.tolerance else []
                )
            for kind, v in proposals:
                v, s, exhausted = polish(x, v, rng, evaluate, options)
                budget_exhausted |= exhausted
                if s > improved[0] + options.tolerance:
                    improved = (s, v, kind)
            if improved[0] <= score + options.tolerance:
                stopped = True
                break
            score, z, kind = improved
            trace.append(
                dict(start=j, step=step, move=kind, k=len(set(z)), score=score)
            )
        budget_exhausted |= not stopped
        trace.append(dict(start=j, step="final", k=len(set(z)), score=score))
        if best is None or score > best[0]:
            best = score, z.copy()
    score, z = best
    # Leave-this-barcode-out conditional membership incl. a new singleton option.
    conditional = np.zeros((n, z.max() + 2))
    for b in range(n):
        scores = []
        for g in range(z.max() + 2):
            v = z.copy()
            v[b] = g
            scores.append(evaluate(v))
        if sum(z == z[b]) == 1:
            scores[
                -1
            ] = -np.inf  # New singleton duplicates the existing singleton partition.
        conditional[b] = softmax(scores)
    return dict(
        z=z,
        score=score,
        conditional=conditional,
        trace=trace,
        budget_exhausted=budget_exhausted,
    )
