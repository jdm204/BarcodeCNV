"""Clone partition search conditional on fitted phase, ASE and reference laws.

Each domain integrates one CN chain per proposed clone, then mixes its donor
phase components once. Nuisance priors and entropy enter once per component.
The resulting scores are variational bounds at fixed nuisance distributions.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numba import njit
from scipy.special import gammaln

from .count_boundary_transitions import _lse, reset_log_prior, state_evidence
from .grouping_profile import canonical, search_partitions
from .segment_frequencies import _relax_frequencies, frequency_log_prior


@dataclass(frozen=True)
class ConditionalPartitionDomain:
    barcodes: tuple
    emissions: np.ndarray
    constants: np.ndarray
    prior: np.ndarray
    resets: np.ndarray
    parameter_penalty: float = 0.0

    @classmethod
    def from_posterior(cls, workspace, posterior, resets):
        """Freeze nuisance distributions and retain barcode-resolved CN potentials."""
        if posterior.dosage_sectors:
            raise ValueError("partition search requires unrestricted clone dosage")
        work = workspace._restore(posterior)
        work._membership, work._labels = None, ()
        constants = work._phase_constants(posterior.phase_chains)
        scorer = work._conditional(posterior.phase_chains, constants)
        cuts = posterior.cuts
        resets = np.asarray(resets, float)
        if resets.shape != (len(cuts) - 2,) or not np.all(
            (resets >= 0) & (resets <= 1)
        ):
            raise ValueError("one reset probability is required for each internal cut")
        prior = work.prior
        penalty = 0.0
        if posterior.profiled_frequencies is not None:
            if posterior.redraw_strength is None or len(posterior.reset_prior) != 2:
                raise ValueError(
                    "profiled domain requires its frequency and reset regularizers"
                )
            prior = posterior.profiled_frequencies
            penalty = frequency_log_prior(work.prior, prior, posterior.redraw_strength)
            penalty += reset_log_prior(resets, *posterior.reset_prior)
        domain = cls(
            work.reference.depth.data.group_ids,
            scorer.segment_emissions(cuts),
            scorer.constants,
            prior,
            resets.copy(),
            penalty,
        )
        membership = posterior.barcode_to_clone or tuple(range(len(domain.barcodes)))
        membership = np.asarray(membership)
        value = domain.constants + sum(
            domain.clone_scores(np.flatnonzero(membership == g))
            for g in np.unique(membership)
        )
        if not np.isclose(
            _lse(value), posterior.log_evidence_lower_bound, atol=1e-7, rtol=1e-12
        ):
            raise ValueError(
                "conditional factors do not reproduce the supplied posterior"
            )
        return domain

    def clone_scores(self, members):
        # state_evidence treats its first axis as independent chains. Here
        # each row represents this same clone in a different phase component.
        return state_evidence(
            self.emissions[:, members].sum(axis=1), self.prior, self.resets
        )


@njit(cache=True)
def _domain_sum(scores, offsets):
    total = 0.0
    for d in range(len(offsets) - 1):
        total += _lse(scores[offsets[d] : offsets[d + 1]])
    return total


def group_conditional_domains(domains, options, *, initial=None, active_indices=None):
    """Fit one barcode partition across independent domains with known boundaries.

    The independent clone-chain prior acts once per domain and propagates
    through its supplied resets. Uninformative barcodes receive label zero.
    `initial`, when supplied, is an extra search start in barcode order.
    """
    domains = tuple(domains)
    if not domains or any(d.barcodes != domains[0].barcodes for d in domains):
        raise ValueError("grouping requires domains on the same nonempty barcode axis")
    if options.root_divergence is not None:
        raise ValueError(
            "the continuous clone-chain model currently uses independent initial states"
        )
    n = len(domains[0].barcodes)
    if initial is not None:
        initial = np.asarray(initial)
        if initial.shape != (n,) or not np.issubdtype(initial.dtype, np.integer):
            raise ValueError("initial partition must give an integer label per barcode")
    # Component choice/orientation affects only the proposal patterns. Score
    # every move with all components, even when their genotype patterns differ.
    proposal_patterns = np.concatenate([d.emissions[0] for d in domains], axis=1)
    if active_indices is None:
        active = np.flatnonzero(
            np.logical_or.reduce(
                [
                    np.any(np.ptp(d.emissions, axis=-1) > 1e-12, axis=(0, 2))
                    for d in domains
                ]
            )
        )
    else:
        active = np.asarray(active_indices)
        if (
            active.ndim != 1
            or not np.issubdtype(active.dtype, np.integer)
            or np.any(active < 0)
            or np.any(active >= n)
            or np.any(np.diff(active) <= 0)
        ):
            raise ValueError("active indices must be ordered distinct barcode indices")
    groups = np.zeros(n, int)
    constants = np.concatenate([d.constants + d.parameter_penalty for d in domains])
    offsets = np.r_[0, np.cumsum([len(d.constants) for d in domains])]
    # Flat barcodes can still contribute state-independent constants, including
    # relative phase evidence. Keep those contributions in every comparison.
    for b in np.setdiff1d(np.arange(n), active):
        constants += np.concatenate([d.clone_scores([b]) for d in domains])
    if not len(active):
        return dict(
            groups=groups,
            score=float(_domain_sum(constants, offsets)),
            trace=[],
            budget_exhausted=False,
            active=active,
            conditional=np.empty((0, 0)),
        )

    cache_size = max(1, min(options.cache_size, (32 << 20) // constants.nbytes))

    @lru_cache(maxsize=cache_size)
    def message(members):
        idx = active[list(members)]
        return np.concatenate([d.clone_scores(idx) for d in domains])

    @lru_cache(maxsize=min(options.cache_size, max(1, (32 << 20) // (4 * len(active)))))
    def score(labels):
        labels = np.frombuffer(labels, dtype=np.int32)
        terms, partition_prior = constants.copy(), 0.0
        for g in np.unique(labels):
            members = tuple(np.flatnonzero(labels == g))
            terms += message(members)
            partition_prior += np.log(
                options.alpha
            ) + options.size_prior_weight * gammaln(len(members))
        return _domain_sum(terms, offsets) + partition_prior

    result = search_partitions(
        proposal_patterns[active],
        options,
        lambda z: score(canonical(z).astype(np.int32).tobytes()),
        screen_blocks=True,
        initial=None if initial is None else initial[active],
    )
    groups[active] = result.pop("z") + 1
    return dict(groups=groups, active=active, **result)


def fit_joint_clones(
    fits, options, *, max_rounds=10, max_iterations=100, tolerance=1e-7
):
    """Alternate partition search and nuisance refits on frozen cuts.

    Each input is (workspace, posterior, resets) from native shared-reference
    inference or search. Domains must represent independent nonoverlapping
    spans. For profiled domains the search conditions on the current frequencies
    and resets, then refits both for the accepted partition. Return the fitted
    resets alongside the clone chains and gene factors for every domain.
    """
    fits = tuple(fits)
    if not fits or not isinstance(max_rounds, (int, np.integer)) or max_rounds < 1:
        raise ValueError("provide fitted domains and a positive round budget")
    workspaces, posteriors, resets = zip(*fits)
    first = workspaces[0]
    first._validate_iteration_options(max_iterations, tolerance)
    n = len(first.reference.depth.data.group_ids)
    labels = np.array(posteriors[0].barcode_to_clone or tuple(range(n))) + 1
    spans = {}
    for work, post in zip(workspaces, posteriors):
        if not np.array_equal(
            canonical(post.barcode_to_clone or tuple(range(n))), canonical(labels)
        ):
            raise ValueError(
                "input posteriors must have the same starting clone partition"
            )
        ix, grid = work.marker_indices, work.reference.depth.data.grid
        chromosome = grid.chrom[ix[0]]
        lo, hi = grid.start[ix[0]], grid.end[ix[-1]]
        if any(a <= hi and lo <= b for a, b in spans.get(chromosome, [])):
            raise ValueError("clone grouping domains overlap")
        spans.setdefault(chromosome, []).append((lo, hi))
    history = []
    converged = False
    active = None
    for iteration in range(max_rounds):
        domains = [
            ConditionalPartitionDomain.from_posterior(w, p, r)
            for w, p, r in zip(workspaces, posteriors, resets)
        ]
        result = group_conditional_domains(
            domains, options, initial=labels, active_indices=active
        )
        active = result["active"]
        groups = result["groups"]
        hidden = groups.copy()
        unknown = np.flatnonzero(groups == 0)
        hidden[unknown] = groups.max() + 1 + np.arange(len(unknown))
        stationary = np.array_equal(canonical(hidden), canonical(labels))
        updates, new_resets, regularizer, all_converged = [], [], 0.0, True
        for w, p, r in zip(workspaces, posteriors, resets):
            work = w.with_partition(hidden)._restore(p)
            if p.profiled_frequencies is None:
                constants = work._phase_constants(p.phase_chains)
                updated, _, _, _, ok = work._relax(
                    p.phase_chains,
                    constants,
                    p.cuts,
                    r,
                    max_iterations,
                    tolerance,
                    len(p.phase_chains),
                    1,
                )
            else:
                updated, profile, _, ok = _relax_frequencies(
                    work,
                    p.phase_chains,
                    p.cuts,
                    p.profiled_frequencies,
                    r,
                    p.redraw_strength,
                    p.reset_prior,
                    max_iterations,
                    tolerance,
                )
                regularizer += profile.frequency_penalty + profile.reset_penalty
                r = profile.resets
            new_resets.append(r)
            updates.append(updated)
            all_converged &= ok
        posteriors, resets = tuple(updates), tuple(new_resets)
        data_score = sum(p.log_evidence_lower_bound for p in posteriors)
        _, sizes = np.unique(groups[groups > 0], return_counts=True)
        partition_prior = options.size_prior_weight * gammaln(sizes).sum() + len(
            sizes
        ) * np.log(options.alpha)
        total = data_score + partition_prior + regularizer
        first._check_ascent(result["score"], total)
        if history:
            first._check_ascent(history[-1]["score"], total)
        history.append(
            dict(
                iteration=iteration,
                groups=len(sizes),
                conditional_score=result["score"],
                score=total,
                partition_prior=partition_prior,
                log_evidence_lower_bound=data_score,
                redraw_log_prior=regularizer,
                nuisance_converged=all_converged,
                search_budget_exhausted=result["budget_exhausted"],
            )
        )
        labels = hidden
        if (
            stationary
            and all_converged
            and not result["budget_exhausted"]
            and total - result["score"] <= tolerance
        ):
            converged = True
            break
    return dict(
        groups=groups,
        posteriors=posteriors,
        resets=resets,
        history=tuple(history),
        score=history[-1]["score"],
        converged=converged,
    )
