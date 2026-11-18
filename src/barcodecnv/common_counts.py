"""Counts likelihood under one copy-number trajectory shared by all barcodes.

Conditional on the common CN at a gene, its expression scale can be integrated
before summing over copy-number paths. Each barcode keeps its own count, library
exposure and outlier likelihood. Only the CN state is shared. Absolute log
likelihoods use the same normalized reference-free model as cohort inference.
"""

from dataclasses import dataclass

import numpy as np

from .boundary_evidence import BoundaryChain
from .cohort_variational import ConditionalPhaseEvidence
from .count_boundary_transitions import TransitionFit
from .shared_boundaries import _BoundarySearch
from .total_cn import TotalCNModel


@dataclass(frozen=True)
class CommonCountsFit:
    cuts: tuple
    score: float
    transitions: TransitionFit
    chain: BoundaryChain
    trace: tuple
    converged: bool


class CommonCountsEvidence(ConditionalPhaseEvidence):
    def __init__(self, reference):
        depth = reference.depth
        if not isinstance(depth.model, TotalCNModel):
            raise ValueError("the common counts model requires counts-only evidence")
        self.reference = reference
        prior = depth.model.initial
        _, states, inverse = np.unique(
            depth.model.depth_folds, return_index=True, return_inverse=True
        )
        emission = np.zeros((len(reference.marker_indices), len(prior)))
        for g in reference.genes:
            active, _, referenced = depth._observations(g)
            if not np.any(active):
                continue
            marker = reference.local[int(depth.markers[g])]
            values = []
            for state in states if referenced else states[:1]:
                p = np.zeros((depth.shape[0], len(prior)))
                p[:, state] = 1
                _, posterior = reference.gene_update(g, p)
                values.append(posterior.log_normalizer)
            # A uniform change of dosage cancels from reference-free allocation.
            emission[marker] += np.asarray(values)[inverse] if referenced else values[0]
        self.site_log_likelihood = emission
        super().__init__(emission[None, None], prior, np.zeros(1))

    def search(self, options):
        search = _BoundarySearch(self, self.prior, options)
        cuts, trace, ok = search.fit()
        transitions = search.transitions(cuts)
        return CommonCountsFit(
            cuts,
            search.score(cuts),
            transitions,
            self.chains(cuts, transitions.resets)[0][0],
            tuple(trace),
            ok and transitions.converged,
        )

    def reference_start(self, cuts, resets):
        """Admissible initial gene-scale laws for the unrestricted model."""
        path = self.chains(cuts, resets)[0][0].path
        genotype = np.eye(len(self.prior))[path]
        p = np.broadcast_to(genotype, (self.reference.depth.shape[0], *genotype.shape))
        return self.reference.update(p, cuts)
