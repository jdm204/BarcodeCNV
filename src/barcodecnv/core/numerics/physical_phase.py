"""Binary elimination for phase links observed on the same molecule."""

from collections import defaultdict

import numpy as np
from scipy.special import logsumexp

PHYSICAL_PHASE_ERROR = 0.01
MAX_ELIMINATION_FRONTIER = 16


def _frontier_width(n_links: int, factors) -> int:
    last = np.arange(n_links + 1)
    for pattern, _ in factors:
        end = pattern[-1][0]
        for site, _ in pattern:
            if end > last[site]:
                last[site] = end
    live = [0]
    width = 1
    for j in range(1, n_links + 1):
        if len(live) > width:
            width = len(live)
        live = [s for s in live if last[s] > j] + [j]
    return width


def eliminate(
    prior,
    factors,
    *,
    error_probability=PHYSICAL_PHASE_ERROR,
    max_frontier: int = MAX_ELIMINATION_FRONTIER,
):
    """Exact binary variable elimination for adjacent phase switch posteriors.

    Parameters
    ----------
    prior:
        Log transition array of shape ``(n_links, 2)`` where column 0 is
        ``log P(stay)`` and column 1 is ``log P(switch)``.
    factors:
        Sequence of ``(pattern, count)`` pairs where ``pattern`` is a sorted
        sequence of ``(local_site_index, parity_bit)`` tuples within the block.
    error_probability:
        Per-SNP base/phase-link error rate (default 0.01).

    Returns
    -------
    posterior:
        Array of shape ``(n_links, 2)`` with normalized ``(log P(stay), log P(switch))``.
    max_frontier:
        Maximum active elimination frontier width encountered in the block.
    dropped:
        Number of long-range factors removed to respect the frontier cap.
    """
    if not 0 < error_probability < 0.5:
        raise ValueError("error_probability must lie in (0, 0.5)")
    if len(prior) == 0:
        return np.empty((0, 2), dtype=float), 0, 0

    dropped = 0
    active_factors = list(factors)
    if max_frontier is not None and max_frontier >= 1 and active_factors:
        while _frontier_width(len(prior), active_factors) > max_frontier:
            # Drop the single longest-span factor first so short local links stay exact.
            worst_i = max(
                range(len(active_factors)),
                key=lambda idx: (
                    active_factors[idx][0][-1][0] - active_factors[idx][0][0][0],
                    len(active_factors[idx][0]),
                ),
            )
            active_factors.pop(worst_i)
            dropped += 1
    ends = defaultdict(list)
    last = np.arange(len(prior) + 1)
    for pattern, count in active_factors:
        end = pattern[-1][0]
        ends[end].append((pattern, count))
        for site, _ in pattern:
            last[site] = max(last[site], end)

    r = np.log(error_probability)
    q = np.log1p(-error_probability)

    live = [0]
    alpha = np.array([0.0, -np.inf])
    trace = []
    for j, tr in enumerate(prior, 1):
        size = 1 << len(live)
        old = np.repeat(np.arange(size), 2)
        new = np.tile([0, 1], size)
        indices = {s: i for i, s in enumerate(live)}
        bit_values = {site: (old >> index) & 1 for site, index in indices.items()}
        bit_values[j] = new
        flip = bit_values[j - 1] ^ new
        potentials = tr[flip].copy()
        for pattern, count in ends[j]:
            mismatches = sum(bit_values[s] ^ parity for s, parity in pattern)
            matches = len(pattern) - mismatches
            potentials += count * np.logaddexp(
                r * mismatches + q * matches, q * mismatches + r * matches
            )
        retained = [s for s in live if last[s] > j] + [j]
        dest = sum(bit_values[s] << i for i, s in enumerate(retained))
        previous = alpha[old] + potentials
        alpha = np.full(1 << len(retained), -np.inf)
        np.logaddexp.at(alpha, dest, previous)
        norm = logsumexp(alpha)
        if not np.isfinite(norm):
            raise ValueError("no supported phase configuration")
        alpha -= norm
        trace.append((old, dest, previous - norm, potentials - norm, flip, size))
        live = retained

    beta = np.zeros_like(alpha)
    posterior = np.zeros((len(prior), 2))
    for j in reversed(range(len(trace))):
        old, dest, forward, potential, flip, size = trace[j]
        logjoint = forward + beta[dest]
        posterior[j] = [logsumexp(logjoint[flip == bit]) for bit in (0, 1)]
        posterior[j] -= logsumexp(posterior[j])
        preceding = np.full(size, -np.inf)
        np.logaddexp.at(preceding, old, potential + beta[dest])
        beta = preceding - logsumexp(preceding)

    max_frontier = max((x[-1].bit_length() - 1 for x in trace), default=0)
    return posterior, max_frontier, dropped
