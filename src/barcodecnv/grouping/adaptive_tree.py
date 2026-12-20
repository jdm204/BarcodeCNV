"""F81 search policy for bounded, shared reference offsets."""

from dataclasses import dataclass, replace
from itertools import combinations

import numpy as np

from ..core.numerics.clone_tree_kernels import numba_threads
from ..core.numerics.tree_offsets import TreePilot
from ..core.numerics.tree_scoring import (
    ranked_segment_splits,
    ranked_span_splits,
    score_tree_pool,
)
from . import clone_tree as ct


@dataclass(frozen=True)
class _Candidate:
    z: np.ndarray
    edges: list
    n_nodes: int

    @classmethod
    def from_state(cls, state):
        return cls(state.z, state.edges, state.n_nodes)

    def pooled(self, pilot):
        return _Pooled(self, pilot.pool(self.z))


@dataclass(frozen=True)
class _Pooled:
    tree: _Candidate
    values: np.ndarray

    def profile(self, pilot):
        return pilot.profile(self.values, self.tree.edges, self.tree.n_nodes)

    def score(self, pilot, prior, rule):
        return score_tree_pool(
            rule.project(self.values),
            self.tree.z,
            self.tree.edges,
            self.tree.n_nodes,
            rule.log_weights,
            np.log(pilot.prior),
            prior.edge_prior_alpha,
            prior.edge_prior_beta,
            prior.concentration,
            prior.size_prior_weight,
        )


def _best_move(pilot, prior, current, profile, candidates):
    """Re-evaluate both sides with refitted rates on each common grid."""
    best = current
    best_gain = 1e-4
    for candidate in candidates:
        shared = pilot.rule(np.maximum(profile, candidate.profile(pilot)), final=True)
        gain = candidate.score(pilot, prior, shared) - current.score(
            pilot, prior, shared
        )
        if gain > best_gain:
            best, best_gain = candidate, gain
    return best


def _splits(pilot, current, group, members, rule):
    grid = pilot.expand(rule, members).transpose(2, 0, 1, 3)
    sides = ranked_segment_splits(
        grid, np.arange(len(members)), rule.log_weights, np.log(pilot.prior)
    )
    yield from _split_candidates(pilot, current, group, members, sides)


def _split_candidates(pilot, current, group, members, sides):
    tree = current.tree
    k = current.values.shape[2]
    edges, n = ct._attach_new_leaf(tree.edges, k, group)
    for side in ct.unique_split_sides(sides, k):
        z = tree.z.copy()
        z[members[side]] = k
        extra = pilot.summed(members[side])
        values = np.concatenate([current.values, extra[:, :, None, :]], axis=2)
        values[:, :, group] -= extra
        yield _Pooled(_Candidate(z, edges, n), values)


def _merges(current):
    tree = current.tree
    k = current.values.shape[2]
    for first, second in combinations(range(k), 2):
        z = tree.z.copy()
        z[z == second] = first
        z[z > second] -= 1
        values = np.delete(current.values, second, axis=2)
        values[:, :, first] += current.values[:, :, second]
        edges, n = ct._merge_tree_topology(tree.edges, k, second)
        yield _Pooled(_Candidate(z, edges, n), values)


def _structural_moves(pilot, prior, tree):
    current = tree.pooled(pilot)
    profile = current.profile(pilot)
    for group in range(current.values.shape[2]):
        members = np.flatnonzero(current.tree.z == group)
        if len(members) < 4:
            continue
        moves = _splits(pilot, current, group, members, pilot.rule(profile))
        winner = _best_move(pilot, prior, current, profile, moves)
        if winner is not current:
            current = winner
            profile = current.profile(pilot)
    return _best_move(pilot, prior, current, profile, _merges(current)).tree


def _work_grid(pilot, options, tree):
    current = tree.pooled(pilot)
    rule = pilot.rule(current.profile(pilot))
    grid = pilot.expand(rule).transpose(2, 0, 1, 3)
    search = ct.make_search(grid, rule.log_weights, pilot.prior, options)
    state = ct._TreeState(
        current.score(pilot, options.prior, rule),
        tree.z.copy(),
        np.bincount(tree.z),
        tree.edges,
        tree.n_nodes,
        rule.project(current.values),
    )
    return search, state


def _barcode_sweep(pilot, options, tree):
    search, state = _work_grid(pilot, options, tree)
    state, moved = ct._try_single_barcode_tree_moves(search, state)
    return _Candidate.from_state(state), moved


def _optimize_topology(pilot, options, tree):
    search, state = _work_grid(pilot, options, tree)
    candidate, _ = search.optimize(state, tree.edges, tree.n_nodes)
    if candidate.score > state.score + 1e-4:
        return _Candidate.from_state(candidate)
    return tree


def _from_start(pilot, options, tree):
    # Keep the expanded barcode grid local to each sweep so only one is live.
    for _ in range(ct.MAX_TREE_ROUNDS):
        local, moved = _barcode_sweep(pilot, options, tree)
        tree = _structural_moves(pilot, options.prior, local)
        if not moved and tree is local:
            break
        tree = _optimize_topology(pilot, options, tree)
    return tree.pooled(pilot)


def _span_pass(pilot, options, current, chromosomes):
    """Offer one genome-wide split after the ordinary starts converge."""
    profile = current.profile(pilot)
    rule = pilot.rule(profile)
    prior = options.prior

    def candidates():
        for group in range(current.values.shape[2]):
            members = np.flatnonzero(current.tree.z == group)
            if len(members) < 2:
                continue
            sides = ranked_span_splits(
                pilot.expand(rule, members),
                chromosomes,
                rule.log_weights,
                np.log(pilot.prior),
                prior.concentration,
                prior.size_prior_weight,
            )
            yield from _split_candidates(pilot, current, group, members, sides)

    best = _best_move(pilot, prior, current, profile, candidates())
    if best is current:
        return current
    refined = _from_start(pilot, options, best.tree)
    return _best_start(pilot, prior, [current, best, refined])


def _best_start(pilot, prior, results):
    shared = pilot.rule(
        np.maximum.reduce([r.profile(pilot) for r in results]), final=True
    )
    return max(results, key=lambda r: r.score(pilot, prior, shared))


def _final_evidence(evidence, pilot, tree, threads):
    grid, shift, rule = pilot.final_grid(tree.z, tree.edges, tree.n_nodes, threads)
    return replace(
        evidence,
        ll_grid=grid,
        shift=shift,
        mu_log_w=rule.log_weights,
        offset_nodes=rule.nodes,
    )


def fit_adaptive_tree(evidence, options, seed):
    pilot = TreePilot.build(
        evidence.channels.grid_for(evidence.ploidy), evidence.state_prior
    )
    starts = [np.zeros_like(seed)]
    if seed.max() > 0:
        starts.append(seed)
    with numba_threads(options.threads):
        rule = pilot.rule(pilot.envelope)
        initial = ct.make_search(
            pilot.expand(rule).transpose(2, 0, 1, 3),
            rule.log_weights,
            pilot.prior,
            options,
        )
        trees = [_Candidate.from_state(ct._initial_tree(initial, z)) for z in starts]
        del initial
        results = [_from_start(pilot, options, tree) for tree in trees]
        best = _best_start(pilot, options.prior, results)
        del results
        if evidence.channels.chromosomes:
            best = _span_pass(pilot, options, best, evidence.channels.chromosomes)
        winner = best.tree
        del best
        tree = _Candidate(
            *ct._reorder_partition_and_tree(winner.z, winner.edges, winner.n_nodes)
        )
        final = _final_evidence(evidence, pilot, tree, options.threads)
        search = ct.make_search(final.ll_grid, final.mu_log_w, pilot.prior, options)
        fit = ct._summarize_tree(search, tree.z, tree.edges, tree.n_nodes)
    return final, fit


def replay_reference_tree(evidence, source, threads):
    """The discovery tree defines the grid even after edge contraction."""
    grid = evidence.channels.grid_for(evidence.ploidy)
    if source is None or not grid.selective:
        return evidence
    z = np.asarray(source["membership"], dtype=np.int64)
    edges = [tuple(pair) for pair in source["edges"]]
    nodes = len(edges) + 1
    if (
        z.shape != (len(grid.alleles),)
        or z.min() < 0
        or z.max() >= nodes
        or not np.array_equal(np.unique(z), np.arange(z.max() + 1))
    ):
        raise ValueError("Invalid reference tree membership")
    seen = {0}
    for a, b in edges:
        if a not in seen or b in seen or not 0 <= b < nodes:
            raise ValueError("Invalid reference tree edge")
        seen.add(b)
    pilot = TreePilot.build(grid, evidence.state_prior)
    return _final_evidence(evidence, pilot, _Candidate(z, edges, nodes), threads)
