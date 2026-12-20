"""Internal results shared by partition search, placement and reporting."""

from dataclasses import dataclass

import numpy as np

from ..core.numerics.tree_scoring import TreeMessages, TreeScore


@dataclass(frozen=True, kw_only=True)
class PartitionFit:
    """Observed membership is zero-based, in input barcode order."""

    membership: np.ndarray
    n_groups: int
    score: float
    log_clonal: np.ndarray
    log_subclonal: np.ndarray
    subclonal_probability: np.ndarray


@dataclass(frozen=True, kw_only=True)
class TreeFit(PartitionFit):
    """Topology includes latent nodes. Only message order indexes edge estimates."""

    edges: list[tuple[int, int]]
    n_nodes: int
    elbo: float
    reset_probabilities: np.ndarray
    expected_events: np.ndarray
    messages: TreeMessages | None

    @classmethod
    def from_score(cls, membership, edges, n_nodes, vb: TreeScore, log_partition_prior):
        return cls(
            membership=membership,
            n_groups=int(membership.max()) + 1,
            score=float(vb.elbo + log_partition_prior),
            log_clonal=vb.log_clonal,
            log_subclonal=vb.log_subclonal,
            subclonal_probability=vb.subclonal_probability,
            edges=edges,
            n_nodes=n_nodes,
            elbo=vb.elbo,
            reset_probabilities=vb.reset_probabilities,
            expected_events=vb.expected_events,
            messages=vb.messages,
        )
