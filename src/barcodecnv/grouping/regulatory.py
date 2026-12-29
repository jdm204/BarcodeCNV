"""Local unrooted tree contractions under the shared-phase ASE model."""

from concurrent.futures import ThreadPoolExecutor
from itertools import combinations

import numpy as np

from ..core.numerics.clone_tree_kernels import numba_threads
from ..core.numerics.phase_comparison import (
    ComparisonFit,
    ContractionBatch,
    PhaseOffsets,
)
from ..core.numerics.quadrature_rules import as_kernel_offset_log_weights
from ..core.numerics.tree_offsets import MergedPool, TreePilot
from ..core.numerics.tree_scoring import MIN_MOVE_GAIN
from . import adaptive_tree as adaptive
from . import clone_tree as ct
from .local_topology import local_topologies
from .shared_phase import prepare_records


def _contractions(tree):
    """Join adjacent observed groups or terminal sisters at a binary fork.

    Contracting the whole path preserves the other incident branches.
    Removing the higher observed index keeps labels aligned with MergedPool.
    """
    k = int(tree.z.max()) + 1
    adj = [set() for _ in range(tree.n_nodes)]
    for u, v in tree.edges:
        adj[u].add(v)
        adj[v].add(u)
    paths = [(min(u, v), max(u, v)) for u, v in tree.edges if max(u, v) < k]
    for h in range(k, tree.n_nodes):
        if len(adj[h]) == 3:
            leaves = sorted(i for i in adj[h] if i < k and len(adj[i]) == 1)
            paths.extend((a, h, b) for a, b in combinations(leaves, 2))
    for path in sorted(paths):
        a, b = path[0], path[-1]
        labels = [a if i in path else i - int(i > b) for i in range(tree.n_nodes)]
        topology = ct.normalize_tree(
            [(labels[u], labels[v]) for u, v in tree.edges], k - 1
        )
        yield (a, b), tree.merged_tree(a, b, topology)


def _neighbourhoods(current):
    """One pool per membership, regardless of how many topologies share it."""
    yield None, current.values, list(local_topologies(current.tree))
    for pair, tree in _contractions(current.tree):
        yield pair, MergedPool(current.values, *pair), list(local_topologies(tree))


def _choose(trees, partitions, ordinary, corrections, history):
    """Compare the best shared-phase topology on each side of every merge."""
    scores = ordinary + corrections
    if not np.isfinite(scores).all():
        raise ArithmeticError("Invalid shared-phase comparison")
    winners = {}
    for i, pair in enumerate(partitions):
        if pair not in winners or scores[i] > scores[winners[pair]] + MIN_MOVE_GAIN:
            winners[pair] = i
    keep = winners.pop(None)
    best = max(winners.values(), key=scores.__getitem__, default=keep)
    if scores[best] <= scores[keep] + MIN_MOVE_GAIN:
        best = keep
    k = int(trees[0].z.max()) + 1
    for (a, b), i in winners.items():
        history.append(
            dict(
                n_groups=k,
                groups=[int(a) + 1, int(b) + 1],
                original=float(ordinary[keep] - ordinary[i]),
                paired=float(scores[keep] - scores[i]),
                accepted=i == best,
            )
        )
    return trees[best]


def _round(current, pilot, options, groups, records, history):
    neighbourhoods = list(_neighbourhoods(current))
    # Stream the envelope so memory does not scale as topologies x segments x knots.
    profile = current.profile(pilot)
    for _, values, variants in neighbourhoods:
        for tree in variants:
            if tree is not current.tree:
                np.maximum(
                    profile, adaptive._Pooled(tree, values).profile(pilot), out=profile
                )
    rule = pilot.rule(profile, final=True)
    grid = rule.project(current.values)
    weights = as_kernel_offset_log_weights(rule.log_weights, len(grid))
    trees, partitions, fits = [], [], []
    for pair, values, variants in neighbourhoods:
        projected = grid if pair is None else rule.project(values)
        for tree in variants:
            trees.append(tree)
            partitions.append(pair)
            fits.append(
                ComparisonFit.fit(
                    projected, weights, tree.z, tree.edges, pilot.prior, options.prior
                )
            )
    k = grid.shape[2]
    batch = ContractionBatch.build(
        [f.oriented(groups) for f in fits], partitions[1:], k
    )

    def correction(r):
        record = records[r]
        if not len(record.starts):
            return np.zeros(len(fits))
        z = current.tree.z
        af = np.zeros(grid.shape[2:])
        np.add.at(af, z, pilot.alleles[:, r] + pilot.shift[:, r, None])
        offsets = PhaseOffsets(pilot.x, pilot.sd, current.values[r] - af, profile[:, r])
        rna = (grid[r] - af).transpose(1, 0, 2)[:, :, batch.models[0].mapping]
        inputs = (
            record.pooled(z, k),
            record.transitions,
            record.starts,
            record.ends,
            record.epsilon,
            record.outliers,
        )
        return batch.correction(
            record, rna, weights[r], af, inputs, [options.seed, r], offsets
        )

    with ThreadPoolExecutor(max_workers=options.threads) as pool:
        corrections = sum(pool.map(correction, range(len(records))))
    ordinary = np.array([f.score for f in fits])
    return _choose(trees, partitions, ordinary, corrections, history)


def refine_tree(evidence, fit, options, *, pilot=None):
    """Return ordinary fit diagnostics on the chosen partition and shared-phase records."""
    records = prepare_records(evidence, options)
    channels = evidence.channels
    grid = channels.grid_for(evidence.ploidy)
    history = []
    if (
        fit.n_groups < 2
        or not any(len(r.starts) for r in records)
        or not grid.selective
    ):
        return evidence, fit, records, history
    with numba_threads(options.threads):
        if pilot is None:
            pilot = TreePilot.build(grid, evidence.state_prior)
        tree = ct.TreeCandidate(fit.membership, fit.edges, fit.n_nodes)
        current = adaptive._Pooled.build(tree, pilot)
        while current.tree.z.max() > 0:
            winner = _round(
                current, pilot, options, channels.state_groups, records, history
            )
            if winner is current.tree:
                break
            # A topology-only win ends this pass. Every repeat removes one
            # observed group, so sampled scores cannot cause a search cycle.
            contracted = winner.z.max() < current.tree.z.max()
            current = adaptive._Pooled.build(winner, pilot)
            if not contracted:
                break
        if current.tree is not tree:
            chosen = current.tree.reordered()
            evidence = adaptive._final_evidence(
                evidence, pilot, chosen, options.threads
            )
            search = ct.make_search(
                evidence.ll_grid, evidence.mu_log_w, evidence.state_prior, options
            )
            fit = ct.summarize_tree(search, chosen)
    return evidence, fit, records, history
