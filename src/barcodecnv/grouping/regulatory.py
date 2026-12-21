"""Regulatory ASE merge proposals after ordinary tree and ploidy selection."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..core.numerics.clone_tree_kernels import numba_threads
from ..core.numerics.phase_comparison import ComparisonFit, paired_correction
from ..core.numerics.quadrature_rules import as_kernel_offset_log_weights
from ..core.numerics.regulatory_screen import ProposalUnits
from ..core.numerics.tree_offsets import TreePilot
from ..core.numerics.tree_scoring import MIN_MOVE_GAIN
from . import adaptive_tree as adaptive
from . import clone_tree as ct
from .shared_phase import prepare_records


def _fit(candidate, rule, pilot, options):
    grid = rule.project(candidate.values)
    weights = as_kernel_offset_log_weights(rule.log_weights, len(grid))
    return ComparisonFit.fit(
        grid,
        weights,
        candidate.tree.z,
        candidate.tree.edges,
        pilot.prior,
        options.prior,
    )


def _compare(left, right, pilot, groups, records, options):
    models = [side.oriented(groups) for side in (left, right)]
    join = right.membership[np.unique(left.membership, return_index=True)[1]]

    def correction(r):
        record = records[r]
        if not len(record.starts):
            return 0.0
        af = pilot.alleles[:, r] + pilot.shift[:, r, None]
        split = left.segment(r, models[0], record, af)
        merged = right.segment(r, models[1], record, af)
        return paired_correction(split, merged, record, join, [options.seed, r])

    with ThreadPoolExecutor(max_workers=options.threads) as pool:
        return left.score - right.score + sum(pool.map(correction, range(len(records))))


def _round(current, pilot, options, groups, units, records, history):
    """Screen on independent phase. Compare both trees on a common offset rule."""
    profile = current.profile(pilot)
    best = None
    margin = -MIN_MOVE_GAIN
    for candidate in adaptive._merges(current):
        rule = pilot.rule(np.maximum(profile, candidate.profile(pilot)), final=True)
        left = _fit(current, rule, pilot, options)
        right = _fit(candidate, rule, pilot, options)
        delta = left.score - right.score
        screen = (
            delta
            + units.adjustment(left, options.regulatory_probability)
            - units.adjustment(right, options.regulatory_probability)
        )
        if screen >= -MIN_MOVE_GAIN:
            continue
        paired = _compare(left, right, pilot, groups, records, options)
        if not np.isfinite(paired):
            raise ArithmeticError("Invalid shared-phase comparison")
        history.append(
            dict(
                n_groups=int(current.tree.z.max() + 1),
                groups=[
                    int(candidate.values.first) + 1,
                    int(candidate.values.second) + 1,
                ],
                original=float(delta),
                proposal=float(screen),
                paired=float(paired),
                accepted=False,
            )
        )
        if paired < margin:
            margin = paired
            best = (candidate.tree, history[-1])
    if best is None:
        return None
    tree, entry = best
    entry["accepted"] = True
    return adaptive._Pooled.build(tree, pilot)


def refine_tree(evidence, fit, options):
    """Return ordinary fit diagnostics on the chosen partition and shared-phase records."""
    records = prepare_records(evidence, options)
    channels = evidence.channels
    grid = channels.grid_for(evidence.ploidy)
    history = []
    if fit.n_groups < 2 or not channels.proposal_batches or not grid.selective:
        return evidence, fit, records, history
    with numba_threads(options.threads):
        units = ProposalUnits.build(channels.proposal_batches, evidence.state_prior)
        pilot = TreePilot.build(grid, evidence.state_prior)
        tree = ct.TreeCandidate(fit.membership, fit.edges, fit.n_nodes)
        current = adaptive._Pooled.build(tree, pilot)
        while current.tree.z.max() > 0:
            winner = _round(
                current, pilot, options, channels.state_groups, units, records, history
            )
            if winner is None:
                break
            current = winner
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
