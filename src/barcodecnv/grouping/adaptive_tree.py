"""F81 search policy for bounded, shared reference offsets."""

from dataclasses import dataclass, replace

import numpy as np

from ..core.numerics.clone_tree_kernels import numba_threads
from ..core.numerics.quadrature_rules import drift_quadrature
from ..core.numerics.rna_drift import MIN_PEER_SCALE, calibrate_drift, peer_drift_floors
from ..core.numerics.tree_offsets import MergedPool, TreePilot
from ..core.numerics.tree_scoring import (
    MIN_MOVE_GAIN,
    MIN_SEGMENT_DAUGHTER,
    ranked_segment_splits,
    score_tree_pool,
)
from . import clone_tree as ct
from .local_topology import daughter_forks


@dataclass(frozen=True)
class _Pooled:
    """A proposed tree with clone likelihoods on the adaptive pilot grid."""

    tree: ct.TreeCandidate
    values: np.ndarray | MergedPool

    @classmethod
    def build(cls, tree, pilot):
        return cls(tree, pilot.pool(tree.z))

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


def _best_move(pilot, prior, current, profile, candidates, *, propose=False):
    """Compare moves on paired grids, refitting rates on each side.

    Proposal ranking may return a losing trial. Acceptance always requires
    a gain over the unmodified incumbent.
    """
    best = None if propose else current
    best_gain = -np.inf if propose else MIN_MOVE_GAIN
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
    for tree, values in current.tree.splits(
        current.values, group, members, sides, pilot.summed
    ):
        yield _Pooled(tree, values)


def _merges(current):
    for first, second, topology in current.tree.merge_topologies():
        tree = current.tree.merged_tree(first, second, topology)
        yield _Pooled(tree, MergedPool(current.values, first, second))


def _structural_moves(pilot, prior, tree):
    current = _Pooled.build(tree, pilot)
    profile = current.profile(pilot)
    for group in range(current.values.shape[2]):
        members = np.flatnonzero(current.tree.z == group)
        if len(members) < 2 * MIN_SEGMENT_DAUGHTER:
            continue
        moves = _splits(pilot, current, group, members, pilot.rule(profile))
        winner = _best_move(pilot, prior, current, profile, moves)
        if winner is not current:
            current = winner
            profile = current.profile(pilot)
    return _best_move(pilot, prior, current, profile, _merges(current)).tree


def _work_grid(pilot, options, tree):
    current = _Pooled.build(tree, pilot)
    rule = pilot.rule(current.profile(pilot))
    grid = pilot.expand(rule).transpose(2, 0, 1, 3)
    search = ct.make_search(grid, rule.log_weights, pilot.prior, options)
    return search, search.state_for(tree, rule.project(current.values))


def _barcode_sweep(pilot, options, tree, *, members=None):
    search, state = _work_grid(pilot, options, tree)
    state, moved = ct.barcode_sweep(search, state, members=members)
    return state.tree, moved


def _optimize_topology(pilot, options, tree):
    search, state = _work_grid(pilot, options, tree)
    return search.improve_topology(state).tree


def _from_start(pilot, options, tree):
    # Keep the expanded barcode grid local to each sweep so only one is live.
    for _ in range(ct.MAX_TREE_ROUNDS):
        local, moved = _barcode_sweep(pilot, options, tree)
        tree = _structural_moves(pilot, options.prior, local)
        if not moved and tree is local:
            break
        tree = _optimize_topology(pilot, options, tree)
    return _Pooled.build(tree, pilot)


def _span_pass(pilot, options, current, chromosomes):
    """Offer one genome-wide split after the ordinary starts converge."""
    profile = current.profile(pilot)
    rule = pilot.rule(profile)
    prior = options.prior

    proposals = ct.span_proposals(
        current.tree.z,
        chromosomes,
        lambda members: pilot.expand(rule, members),
        rule.log_weights,
        np.log(pilot.prior),
        prior,
    )
    candidates = (
        move
        for group, members, sides in proposals
        for move in _split_candidates(pilot, current, group, members, sides)
    )
    best = _best_move(pilot, prior, current, profile, candidates)
    if best is current:
        return current
    refined = _from_start(pilot, options, best.tree)
    return _best_start(pilot, prior, [current, best, refined])


def _regional_trials(pilot, current, profile, groups=None):
    """Stream each eligible parent's splits against one fixed incumbent."""
    rule = pilot.rule(profile)
    if groups is None:
        groups = range(current.values.shape[2])
    for group in groups:
        members = np.flatnonzero(current.tree.z == group)
        if len(members) >= 2 * MIN_SEGMENT_DAUGHTER:
            yield group, members, _splits(pilot, current, group, members, rule)


def _polish_splits(pilot, options, current):
    """Give one noisy split per parent a chance to improve before acceptance.

    Only barcodes originally in that parent can move. Compare all polished
    proposals against the same incumbent and accept at most one improvement.
    """
    profile = current.profile(pilot)
    prior = options.prior

    def candidates():
        for _, members, moves in _regional_trials(pilot, current, profile):
            trial = _best_move(pilot, prior, current, profile, moves, propose=True)
            if trial is None:
                continue
            tree, _ = _barcode_sweep(pilot, options, trial.tree, members=members)
            yield _Pooled.build(tree, pilot)

    best = _best_move(pilot, prior, current, profile, candidates())
    if best is current:
        return current

    # The split's attachment predates the barcode sweep. Revisit it once
    # at fixed membership, so both trees can share the same pooled evidence.
    tree = _optimize_topology(pilot, options, best.tree)
    if tree.edges == best.tree.edges:
        return best
    alternative = replace(best, tree=tree)
    return _best_move(pilot, prior, best, best.profile(pilot), [alternative])


def _local_split_pass(pilot, options, current, *, eligible=None):
    """Test split and attachment together, accepting at most one new fork.

    A direct parent-to-daughter edge can lose before topology optimisation
    gets a chance to move it. Each attachment shares the split's pooled data.
    """
    if eligible is None and current.values.shape[2] == 1:
        return current
    profile = current.profile(pilot)

    def candidates():
        for group, _, moves in _regional_trials(pilot, current, profile, eligible):
            for split in moves:
                if eligible is not None:
                    # Direct leaves were only tested under the original calibration.
                    yield split
                for tree in daughter_forks(split.tree, group):
                    yield replace(split, tree=tree)

    return _best_move(pilot, options.prior, current, profile, candidates())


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
        trees = [ct.initial_tree(initial, z).tree for z in starts]
        del initial
        results = [_from_start(pilot, options, tree) for tree in trees]
        best = _best_start(pilot, options.prior, results)
        del results
        if evidence.channels.chromosomes:
            best = _span_pass(pilot, options, best, evidence.channels.chromosomes)
        best = _polish_splits(pilot, options, best)
        best = _local_split_pass(pilot, options, best)
        tree = best.tree.reordered()
        del best
        final = _final_evidence(evidence, pilot, tree, options.threads)
        search = ct.make_search(final.ll_grid, final.mu_log_w, pilot.prior, options)
        fit = ct.summarize_tree(search, tree)
    return final, fit, pilot


def refine_peer_drift(evidence, fit, pilot, options):
    """Accept at most one extra split after selecting ploidy, before shared phase."""
    ch = evidence.channels
    q = options.nuisance
    if (
        ch.rna_totals is None
        or not ch.drift_posterior
        or q.rna_drift_sd <= MIN_PEER_SCALE
    ):
        return evidence, fit, pilot
    floors, eligible = peer_drift_floors(
        ch.rna_totals,
        ch.chromosomes,
        fit.membership,
        q.rna_drift_sd,
        2 * MIN_SEGMENT_DAUGHTER,
    )
    if not eligible:
        return evidence, fit, pilot

    # Reweight the original quadrature, never the already calibrated mixture.
    _, raw = drift_quadrature(
        q.rna_drift_sd, q.rna_drift_df, q.rna_drift_bound, q.drift_nodes
    )
    grid, _ = calibrate_drift(
        replace(ch.grid, drift_log_weights=raw),
        ch.chromosomes,
        ch.model.baseline_ploidy,
        q,
        fitted=ch.drift_posterior,
        floors=floors,
        marker_counts=ch.marker_counts,
    )
    ch = replace(ch, grid=grid, drift_floors=floors)
    tree = ct.TreeCandidate(fit.membership, fit.edges, fit.n_nodes)
    with numba_threads(options.threads):
        trial = TreePilot.build(ch.grid_for(evidence.ploidy), evidence.state_prior)
        base = _Pooled.build(tree, trial)
        best = _local_split_pass(trial, options, base, eligible=eligible)
        if best is base:
            return evidence, fit, pilot
        tree = best.tree.reordered()
        # Reports also consume the per-barcode marginal before grid compression.
        marginal = ch.grid_for(evidence.ploidy).refine(evidence.state_prior)[3]
        final = _final_evidence(
            replace(evidence, channels=ch, segment_ll_marginal=marginal),
            trial,
            tree,
            options.threads,
        )
        search = ct.make_search(final.ll_grid, final.mu_log_w, trial.prior, options)
        return final, ct.summarize_tree(search, tree), trial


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
    return _final_evidence(evidence, pilot, ct.TreeCandidate(z, edges, nodes), threads)
