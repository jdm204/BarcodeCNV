"""Experimental joint CN, donor phase and continuous shared-reference inference.

Each disjoint phase component has CN chains and one continuous scale posterior
per gene. Their common ELBO includes every observation and nuisance entropy
once. Expected barcode log potentials are conditional variational messages,
never independent marginal likelihoods for downstream grouping.

The dosage-centred barcode tail is an explicit model choice; the separate
cohort-centred exact oracle remains available for scientific comparisons.
Supplied calibration is required. This backend is not the public default.
"""

from copy import copy
from dataclasses import dataclass, replace
from itertools import chain

import numpy as np
from scipy.special import logsumexp

from .boundary_evidence import BoundaryChain
from .cohort_variational import (
    ConditionalPhaseEvidence,
    VariationalCohortEvidence,
    VariationalCohortPosterior,
)
from .gene_ase import GeneASEFactors
from .hmm import HMMEngine
from .model import HaplotypeCNModel, allele_terms
from .phase_paths import compress_phase, prior_phase_process
from .reference_variational import SharedReferenceFactors
from .shared_boundaries import _engine
from .total_cn import TotalCNModel


@dataclass(frozen=True)
class SharedReferencePosterior(VariationalCohortPosterior):
    reference_factors: tuple = ()
    initialization_scores: tuple = ()
    dosage_sectors: tuple = ()

    clone_labels: tuple = ()
    barcode_to_clone: tuple = ()
    # Reported membership. Zero marks a flat barcode retained as a nuisance chain.
    inferred_groups: tuple = ()
    ase_factors: tuple = ()
    profiled_frequencies: np.ndarray | None = None
    redraw_strength: float | None = None
    reset_prior: tuple = ()

    @property
    def clone_probabilities(self):
        """Marginals in clone_labels order when a partition was supplied."""
        return super().barcode_probabilities

    @property
    def barcode_segment_probabilities(self):
        probabilities = self.chain_segment_probabilities
        return (
            probabilities[list(self.barcode_to_clone)]
            if self.barcode_to_clone
            else probabilities
        )

    @property
    def barcode_probabilities(self):
        return np.repeat(self.barcode_segment_probabilities, np.diff(self.cuts), axis=1)

    def change_probabilities(self):
        changes, phase = super().change_probabilities()
        return (
            changes[list(self.barcode_to_clone)] if self.barcode_to_clone else changes
        ), phase

    def event_probability(self, barcode, start_segment, stop_segment, states):
        unit = self.barcode_to_clone[barcode] if self.barcode_to_clone else barcode
        return super().event_probability(unit, start_segment, stop_segment, states)


class _DosageSectorEvidence(ConditionalPhaseEvidence):
    """Conditional CN support for a fixed barcode, segment and total dosage."""

    def segment_emissions(self, cuts):
        e = super().segment_emissions(cuts)
        barcode, segment, allowed = self.sector
        e[:, barcode, segment, ~allowed] = -np.inf
        return e

    def chains(self, cuts, resets):
        engine = _engine(len(cuts) - 1, self.prior, resets)
        states = np.arange(len(self.prior))
        return tuple(
            tuple(BoundaryChain(engine, e, states, len(states)) for e in component)
            for component in self.segment_emissions(cuts)
        )


class SharedReferenceCohortEvidence(VariationalCohortEvidence):
    """Shared reference factors and native donor phase on one assessed domain."""

    def __init__(
        self, allele_emission, prior, phase_transitions, reference, phase_initial=None
    ):
        super().__init__(allele_emission, prior, phase_transitions, phase_initial)
        self.reference = reference
        self.marker_indices = reference.marker_indices.copy()
        self._reference = {}
        self._reference_start = "reference"
        self._membership = None
        self._labels = ()
        self.ase = None
        self._ase = {}

    @classmethod
    def from_data(
        cls,
        data,
        model,
        parameters,
        depth_options,
        *,
        marker_indices=None,
        phase_initial=None,
        allele_hosts=None,
        ase_probability=0.0,
        ase_bins=32,
    ):
        dual = isinstance(model, HaplotypeCNModel)
        if not dual and not isinstance(model, TotalCNModel):
            raise TypeError(
                "shared-reference inference requires a counts or haplotype model"
            )
        if not dual and len(data.alleles.group):
            raise ValueError("counts-only inference cannot consume allele records")
        if ase_probability and (not dual or allele_hosts is None):
            raise ValueError(
                "gene-level ASE requires dual evidence and locus host annotations"
            )
        ix = (
            np.arange(len(data.grid))
            if marker_indices is None
            else np.asarray(marker_indices)
        )
        if (
            ix.ndim != 1
            or not len(ix)
            or not np.issubdtype(ix.dtype, np.integer)
            or np.any(ix < 0)
            or np.any(ix >= len(data.grid))
            or np.any(np.diff(ix) <= 0)
        ):
            raise ValueError("marker indices must be ordered and in range")
        if len({data.grid.chrom[i] for i in ix}) != 1:
            raise ValueError(
                "shared reference and phase must fit one chromosome domain"
            )
        # Preserve whole-library exposures and phase coordinates, but do not
        # build gene/allele factors for observations outside this domain.
        genes = np.isin(data.genes.marker, ix)
        alleles = np.isin(data.loci.marker[data.alleles.locus], ix)
        data = replace(
            data,
            genes=replace(
                data.genes,
                **{
                    name: value[genes] if value is not None else None
                    for name, value in vars(data.genes).items()
                },
            ),
            alleles=replace(
                data.alleles,
                **{name: value[alleles] for name, value in vars(data.alleles).items()},
            ),
        )
        raw = np.zeros((len(data.group_ids), len(ix), len(model.states), 2))
        phase = np.full((len(ix) - 1, 2, 2), -np.inf)
        phase[:, 0, 0] = phase[:, 1, 1] = 0
        if dual:
            phase = compress_phase(prior_phase_process(data, model), ix)
            terms = allele_terms(data, model, parameters)
            local = {int(marker): j for j, marker in enumerate(ix)}
            for record, marker in enumerate(data.loci.marker[data.alleles.locus]):
                if int(marker) in local:
                    raw[data.alleles.group[record], local[int(marker)]] += terms[record]
        else:
            if phase_initial is not None:
                raise ValueError(
                    "counts-only inference has no phase initial distribution"
                )
            phase_initial = np.array([0.0, -np.inf])
        reference = SharedReferenceFactors(data, model, parameters, depth_options, ix)
        result = cls(raw, model.initial, phase, reference, phase_initial)
        if ase_probability:
            result.ase = GeneASEFactors(
                data,
                model,
                parameters,
                ix,
                terms,
                allele_hosts,
                ase_probability,
                ase_bins,
            )
        return result

    def with_partition(self, labels):
        """Condition on positive clone labels for every barcode in this domain.

        A clone draws one CN chain. Each original barcode retains its own
        observations and exposure, with the shared expression scales and phase
        refitted under this partition. Compare partitions on identical domains,
        cuts, reset strengths and calibrations. Partition priors are separate.
        """
        labels = np.asarray(labels)
        if (
            labels.shape != (self.emission.shape[0],)
            or not np.issubdtype(labels.dtype, np.integer)
            or np.any(labels <= 0)
        ):
            raise ValueError("supply one positive integer clone label per barcode")
        work = copy(self)
        unique, membership = np.unique(labels, return_inverse=True)
        work._labels, work._membership = tuple(map(int, unique)), membership
        work._reference = {}
        work._ase = {}
        return work

    def _reference_for(self, anchor):
        # A phase split conditions only phase, leaving its parent's reference
        # factor unchanged until the next coordinate update. Copy-on-write
        # maps also keep independent infer/search calls isolated.
        if not self._reference:
            initial = self.reference.initial(self._reference_start)
            self._reference = {(): initial}
        ancestors = [key for key in self._reference if set(key).issubset(anchor)]
        return self._reference[max(ancestors, key=len)]

    def _conditional(self, phase, constants):
        references = [self._reference_for(anchor) for anchor in self.anchors]
        if self.ase is not None:
            constants = constants + np.array(
                [self._ase_for(a).constant for a in self.anchors]
            )
        expected = np.array(
            [
                np.einsum("bmks,ms->bmk", self._component_emission(i), ph.probabilities)
                + reference.expected_log_likelihood
                for i, (ph, reference) in enumerate(zip(phase, references))
            ]
        )
        if self._membership is not None:
            pooled = np.zeros((len(expected), len(self._labels), *expected.shape[2:]))
            for a in range(len(expected)):
                np.add.at(pooled[a], self._membership, expected[a])
            expected = pooled
        cls = (
            _DosageSectorEvidence
            if hasattr(self, "_sector")
            else ConditionalPhaseEvidence
        )
        scorer = cls(
            expected,
            self.prior,
            constants + self.offset + np.array([r.constant for r in references]),
        )

        if hasattr(self, "_sector"):
            scorer.sector = self._sector
        return scorer

    def _ase_for(self, anchor):
        if not self._ase:
            self._ase = {(): self.ase.initial()}
        ancestors = [key for key in self._ase if set(key).issubset(anchor)]
        return self._ase[max(ancestors, key=len)]

    def _component_emission(self, component):
        if self.ase is None:
            return self.emission
        return self.ase.emission(self.emission, self._ase_for(self.anchors[component]))

    def _update_phase(self, chains, cuts, *, update_reference=True):
        if self._membership is not None:
            chains = tuple(tuple(cn[g] for g in self._membership) for cn in chains)
        phase, constants = super()._update_phase(chains, cuts)
        weights = [np.array([c.probabilities for c in cn]) for cn in chains]
        if update_reference:
            # Phase sectors can have identical CN laws even when their phase
            # paths differ. The gene update depends only on these laws and cuts.
            updates = {}
            distinct = []
            for anchor, p in zip(self.anchors, weights):
                for previous, previous_update in distinct:
                    if np.array_equal(previous, p):
                        update = previous_update
                        break
                else:
                    update = self.reference.update(p, cuts)
                    distinct.append((p, update))
                updates[anchor] = update
            self._reference = {**self._reference, **updates}
        if self.ase is not None:
            self._ase = {
                **self._ase,
                **{
                    a: self.ase.update(p, ph.probabilities, cuts)
                    for a, p, ph in zip(self.anchors, weights, phase)
                },
            }
        return phase, constants

    def _posterior(self, scorer, phase, cuts, resets):
        result = super()._posterior(scorer, phase, cuts, resets)
        return SharedReferencePosterior(
            **vars(result),
            clone_labels=self._labels,
            barcode_to_clone=tuple(map(int, self._membership))
            if self._membership is not None
            else (),
            reference_factors=tuple(
                self._reference_for(anchor) for anchor in self.anchors
            ),
            ase_factors=tuple(self._ase_for(a) for a in self.anchors)
            if self.ase is not None
            else (),
        )

    def _starts(self):
        # Both starts use the same gene-scale factor for an unreferenced
        # gene. On an entirely reference-free domain the full fits coincide.
        referenced = [
            self.reference.depth._observations(g)[2] for g in self.reference.genes
        ]
        starts = ["reference"]
        if any(referenced):
            starts.append("cohort")
        if not all(referenced):
            starts.append("relative_median")
        for name in starts:
            work = copy(self)
            work._reference, work._reference_start = {}, name
            work._ase = {}
            yield name, work

    def common_counts(self):
        """Integrate each gene scale conditional on a single shared CN state."""
        from .common_counts import CommonCountsEvidence

        return CommonCountsEvidence(self.reference)

    def _common_start(self, common, cuts, resets):
        work = copy(self)
        work._reference = {(): common.reference_start(cuts, resets)}
        return work

    def infer(self, cuts, resets, *, common_counts_start=False, **kwargs):
        """Retain the best ELBO across deterministic nuisance initializations.

        Reference/CN coordinate ascent has real scale traps. An unfitted
        reference start and a cohort-conditioned start expose competing modes;
        reference-free genes additionally get a weighted-median scale start.
        These are optimization starts, not extra evidence or a model average.
        Their scores and convergence are retained; global optimality is not
        claimed. Each fit keeps its full nuisance distributions.
        """
        results, scores = [], []
        starts = list(self._starts())
        if common_counts_start:
            common = self.common_counts()
            starts.append(("common_counts", self._common_start(common, cuts, resets)))
        candidates = (
            (name, VariationalCohortEvidence.infer(work, cuts, resets, **kwargs))
            for name, work in starts
        )
        if self.ase is not None and len(self.ase.units):
            candidates = chain(candidates, self._ase_starts(cuts, resets, **kwargs))
        for name, result in candidates:
            results.append(result)
            scores.append(
                dict(
                    initialization=name,
                    score=result[0].log_evidence_lower_bound,
                    converged=result[2],
                )
            )
        best = max(range(len(results)), key=lambda j: scores[j]["score"])
        posterior, trace, converged = results[best]
        return replace(posterior, initialization_scores=tuple(scores)), trace, converged

    def _restore(self, posterior):
        """Rebuild constrained phase priors and restore each component's nuisance laws."""
        work = copy(self)
        work.anchors = list(posterior.phase_anchors)
        work._reference = dict(
            zip(work.anchors, posterior.reference_factors, strict=True)
        )
        if posterior.ase_factors:
            work._ase = dict(zip(work.anchors, posterior.ase_factors, strict=True))
        work.phases, masses = [], []
        for constraints in work.anchors:
            initial_state = dict(constraints)[0]
            prior = self.phases[
                np.flatnonzero(np.isfinite(self.initial)).tolist().index(initial_state)
            ]
            mask = np.zeros((self.n, 2))
            for marker, state in constraints:
                mask[marker, 1 - state] = -np.inf
            constrained = prior.infer(mask)
            marginal, transition = constrained.markov_parameters()
            work.phases.append(HMMEngine(transition, marginal[0]))
            masses.append(self.initial[initial_state] + constrained.log_evidence)
        work.initial_weights = np.array(masses)
        return work

    def _ase_starts(
        self,
        cuts,
        resets,
        *,
        max_iterations=100,
        tolerance=1e-7,
        max_phase_components=2,
        phase_split_candidates=16,
    ):
        ordinary = copy(self)
        ordinary.ase = None
        source, _, _ = ordinary.infer(
            cuts,
            resets,
            max_iterations=max_iterations,
            tolerance=tolerance,
            max_phase_components=max_phase_components,
            phase_split_candidates=phase_split_candidates,
        )
        # A fitted ordinary solution is admissible under the all-inlier sector.
        # A second start allows ASE to explain residuals against a common genotype.
        for label in ("fitted_all_inlier", "common_genotype_residual"):
            work = self._restore(source)
            work._ase = {(): self.ase.initial()}
            if label == "common_genotype_residual":
                common = np.zeros(
                    (self.emission.shape[0], len(cuts) - 1, len(self.prior))
                )
                common[..., np.argmax(self.prior)] = 1
                work._ase = {
                    a: self.ase.update(common, ph.probabilities, cuts)
                    for a, ph in zip(work.anchors, source.phase_chains)
                }
            constants = work._phase_constants(source.phase_chains)
            post, _, _, trace, converged = work._relax(
                source.phase_chains,
                constants,
                cuts,
                resets,
                max_iterations,
                tolerance,
                max_phase_components,
                phase_split_candidates,
            )
            if label == "fitted_all_inlier":
                self._check_ascent(
                    source.log_evidence_lower_bound + self.ase.initial().constant,
                    trace[0],
                )
            yield label, (post, trace, converged)

    def refine_dosage(
        self, posterior, resets, *, anchor=None, max_iterations=100, tolerance=1e-7
    ):
        """Refine fixed-cut uncertainty by partitioning one barcode's segment dosage.

        Each sector inherits the previous phase laws and gene scale distributions.
        Its CN chain sums only paths with the assigned dosage at the anchor. The
        disjoint sector bounds can be added on the probability scale. The default
        anchor maximizes posterior dosage variance. Return the mixture and the
        convergence flag for every sector.
        """
        self._validate_iteration_options(max_iterations, tolerance)
        cuts = self._cuts(posterior.cuts)
        resets = np.asarray(resets, float)
        if (
            resets.shape != (len(cuts) - 2,)
            or not np.isfinite(resets).all()
            or np.any((resets < 0) | (resets > 1))
        ):
            raise ValueError("one reset probability is required per cut")
        mapping = tuple(self._membership) if self._membership is not None else ()
        if (
            posterior.barcode_to_clone != mapping
            or posterior.clone_labels != self._labels
        ):
            raise ValueError("posterior and workspace clone partitions must match")
        if posterior.profiled_frequencies is not None:
            raise ValueError("dosage refinement requires the fixed model state prior")
        if posterior.dosage_sectors:
            raise ValueError("dosage already refined")
        if bool(posterior.ase_factors) != (self.ase is not None):
            raise ValueError("posterior and workspace ASE models must match")
        folds = self.reference.depth.model.depth_folds
        if anchor is None:
            p = posterior.barcode_probabilities[:, np.array(cuts[:-1])]
            variance = p @ (folds**2) - (p @ folds) ** 2
            anchor = np.unravel_index(np.argmax(variance), variance.shape)
        barcode, segment = anchor
        if not all(
            isinstance(i, (int, np.integer)) and not isinstance(i, bool) for i in anchor
        ) or not (
            0 <= barcode < self.emission.shape[0] and 0 <= segment < len(cuts) - 1
        ):
            raise ValueError("anchor must index a barcode and segment")
        work = self._restore(posterior)
        constants = work._phase_constants(posterior.phase_chains)
        components, diagnostics, sectors = [], [], []
        for fold in np.unique(folds):
            child = copy(work)
            unit = (
                self._membership[barcode] if self._membership is not None else barcode
            )
            child._sector = unit, segment, folds == fold
            fitted, _, _, trace, converged = child._relax(
                posterior.phase_chains,
                constants,
                cuts,
                resets,
                max_iterations,
                tolerance,
                len(work.phases),
                1,
            )
            components.append(fitted)
            diagnostics.append(
                dict(
                    fold=float(fold),
                    converged=converged,
                    iterations=len(trace) - 1,
                    score=trace[-1],
                )
            )
            sectors.extend(
                [(int(barcode), int(segment), float(fold))]
                * len(fitted.component_weights)
            )
        scores = np.array([p.log_evidence_lower_bound for p in components])
        score = float(logsumexp(scores))
        self._check_ascent(posterior.log_evidence_lower_bound, score)

        def collect(field):
            return tuple(item for p in components for item in getattr(p, field))

        return SharedReferencePosterior(
            cuts,
            np.concatenate(
                [
                    np.exp(s - score) * p.component_weights
                    for s, p in zip(scores, components)
                ]
            ),
            collect("cn_chains"),
            collect("phase_chains"),
            score,
            collect("phase_anchors"),
            collect("reference_factors"),
            posterior.initialization_scores,
            tuple(sectors),
            clone_labels=posterior.clone_labels,
            barcode_to_clone=posterior.barcode_to_clone,
            ase_factors=collect("ase_factors"),
        ), tuple(diagnostics)

    def _frequency_starts(self, options, strength, include_common):
        for name, work in self._starts():
            yield name, work, (0, self.n), np.array([]), None
        if include_common:
            common = self.common_counts()
            # Each intermediate geometry initializes a different nuisance fit.
            # Keep this auxiliary path stable when accelerating the target search.
            proposal = common.search(replace(options, focal_candidates=0))
            units = len(self._labels) if self._labels else self.emission.shape[0]
            for step, row in enumerate(proposal.trace):
                cuts = row["cuts"]
                if cuts == proposal.cuts:
                    name, resets, path = (
                        "common_counts",
                        proposal.transitions.resets,
                        proposal.chain.path,
                    )
                else:
                    name = f"common_counts_step_{step}"
                    resets = common.fit(cuts, options).resets
                    path = common.chains(cuts, resets)[0][0].path
                work = self._common_start(common, cuts, resets)
                frequencies = (
                    strength * self.prior + units * np.eye(len(self.prior))[path]
                ) / (strength + units)
                yield name, work, cuts, resets, frequencies

    def search_redraws(
        self,
        options,
        *,
        strength=1.0,
        common_counts_start=False,
        phase_inner_iterations=0,
        accelerate_profiles=False,
        profile_reference_edges=False,
        on_iteration=None,
        max_iterations=30,
        tolerance=1e-6,
    ):
        """Search gaps with regularized segment frequencies and native initial phase sectors."""
        from .segment_frequencies import search_frequencies

        if not isinstance(profile_reference_edges, (bool, np.bool_)):
            raise ValueError("profile_reference_edges must be a boolean")

        starts = self._frequency_starts(options, strength, common_counts_start)
        best, scores = None, []
        settled_starts = {}
        previous_name = None
        for name, work, cuts, resets, frequencies in starts:
            phase = work._initial_phase()
            start = work._posterior(
                work._conditional(phase, work.initial_weights), phase, cuts, resets
            )
            previous = next(iter(settled_starts.values()), None)
            result = search_frequencies(
                work,
                start,
                resets,
                options,
                strength=strength,
                initial_frequencies=frequencies,
                phase_inner_iterations=phase_inner_iterations,
                accelerate_profiles=accelerate_profiles,
                profile_reference_edges=profile_reference_edges,
                on_iteration=(
                    lambda row, name=name: on_iteration(dict(row, initialization=name))
                )
                if on_iteration
                else None,
                max_iterations=max_iterations,
                tolerance=tolerance,
                _settled_starts=settled_starts,
            )
            scores.append(
                dict(
                    initialization=name,
                    initial_cuts=cuts,
                    score=result.score,
                    cuts=result.cuts,
                    converged=result.converged,
                    **({"reused_start": previous_name} if previous is result else {}),
                )
            )
            if previous is not result:
                previous_name = name
            if best is None or result.score > best.score:
                best = result
        return replace(
            best, posterior=replace(best.posterior, initialization_scores=tuple(scores))
        )

    def search(self, options, *, common_counts_start=False, **kwargs):
        """Boundary/phase/reference search from the same nuisance starts as infer."""
        results, scores = [], []
        starts = [(name, work, kwargs) for name, work in self._starts()]
        if common_counts_start:
            common = self.common_counts()
            proposed = common.search(replace(options, focal_candidates=0))
            work = self._common_start(
                common, proposed.cuts, proposed.transitions.resets
            )
            starts.append(
                ("common_counts", work, dict(kwargs, initial_cuts=proposed.cuts))
            )
        for name, work, settings in starts:
            result = VariationalCohortEvidence.search(work, options, **settings)
            results.append(result)
            scores.append(
                dict(
                    initialization=name,
                    score=result.score,
                    cuts=result.cuts,
                    converged=result.converged,
                )
            )
        best = max(range(len(results)), key=lambda j: scores[j]["score"])
        result = results[best]
        return replace(
            result,
            posterior=replace(result.posterior, initialization_scores=tuple(scores)),
        )
