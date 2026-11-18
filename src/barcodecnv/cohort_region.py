"""Small-state regional likelihoods retaining cross-barcode dependence.

These factors are for correctness checks of downstream coupled inference.
Their clone-state integrals are exact over the supplied Cartesian catalogue;
they are not an additive per-cluster objective or a partition-search algorithm.
"""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.special import logsumexp

from .data import owned


@dataclass(frozen=True)
class CoupledRegionPosterior:
    log_evidence: float
    groups: np.ndarray
    configurations: np.ndarray
    probabilities: np.ndarray
    state_count: int

    @property
    def group_probabilities(self):
        return np.array(
            [
                [
                    self.probabilities[self.configurations[:, g] == k].sum()
                    for k in range(self.state_count)
                ]
                for g in range(len(self.groups))
            ]
        )


@dataclass(frozen=True)
class CoupledRegionLikelihood:
    """One likelihood for each full barcode CN configuration on a common span."""

    log_likelihoods: np.ndarray
    configurations: np.ndarray
    prior: np.ndarray

    def __post_init__(self):
        ll = owned(self.log_likelihoods, float)
        config = owned(self.configurations, int, ndim=2)
        prior = owned(self.prior, float)
        if (
            len(prior) < 2
            or not np.isfinite(prior).all()
            or np.any(prior < 0)
            or not np.isclose(prior.sum(), 1)
            or not config.shape[1]
            or len(ll) != len(config)
            or np.isnan(ll).any()
            or np.isposinf(ll).any()
            or not np.isfinite(ll).any()
            or np.any(config < 0)
            or np.any(config >= len(prior))
            or len(config) != len(prior) ** config.shape[1]
            or not np.array_equal(
                config,
                np.array(list(product(range(len(prior)), repeat=config.shape[1]))),
            )
        ):
            raise ValueError(
                "coupled region likelihood must cover the Cartesian barcode state catalogue"
            )
        for name, value in (
            ("log_likelihoods", ll),
            ("configurations", config),
            ("prior", prior),
        ):
            object.__setattr__(self, name, value)

    def _partition_weights(self, labels, root_divergence):
        """Integrate clone genotypes for one fixed partition of all barcodes.

        With root_divergence=None, clones independently draw from pi. Otherwise
        draw a cohort template k0~pi and clone states from (1-eta) I + eta pi,
        integrating k0 once. The template is not an identified historical root.
        State priors are paid once per clone, not once per member barcode.
        """
        labels = np.asarray(labels)
        if labels.shape != (self.configurations.shape[1],) or not np.issubdtype(
            labels.dtype, np.integer
        ):
            raise ValueError(
                "clone labels must give an integer group for every barcode"
            )
        groups, representative, inverse = np.unique(
            labels, return_index=True, return_inverse=True
        )
        configs = self.configurations
        clone_states = configs[:, representative]
        keep = np.all(configs == clone_states[:, inverse], axis=1)
        clone_states = clone_states[keep]
        if root_divergence is None:
            with np.errstate(divide="ignore"):
                lp = np.log(self.prior[clone_states]).sum(1)
        else:
            eta = root_divergence
            if (
                isinstance(eta, (bool, np.bool_))
                or np.ndim(eta) != 0
                or not np.isfinite(eta)
                or not 0 <= eta <= 1
            ):
                raise ValueError("root divergence must be a probability")
            kernel = (1 - eta) * np.eye(len(self.prior)) + eta * self.prior[None, :]
            with np.errstate(divide="ignore"):
                conditional = np.log(kernel)[:, clone_states].sum(-1)
                lp = logsumexp(np.log(self.prior)[:, None] + conditional, axis=0)
        joint = self.log_likelihoods[keep] + lp
        return groups, clone_states, joint

    def infer(self, labels, *, root_divergence=None):
        """Posterior clone states under the fixed partition and optional root prior."""
        groups, clone_states, joint = self._partition_weights(labels, root_divergence)
        evidence = float(logsumexp(joint))
        if not np.isfinite(evidence):
            raise ValueError(
                "observations have zero probability under this clone partition"
            )
        return CoupledRegionPosterior(
            evidence,
            owned(groups, int),
            owned(clone_states, int, ndim=2),
            owned(np.exp(joint - evidence), float),
            len(self.prior),
        )

    def log_evidence(self, labels, *, root_divergence=None):
        """Integrated likelihood; impossible partitions legitimately return -inf."""
        return float(logsumexp(self._partition_weights(labels, root_divergence)[2]))

    def heterogeneity_log_bf(self):
        """Separate per-barcode states versus one cohort state, both with pi priors.

        This is a local comparison conditional on the span and model parameters,
        not a posterior probability of distinct clones or a genome-wide score.
        """
        b = self.configurations.shape[1]
        return self.log_evidence(np.arange(b)) - self.log_evidence(np.zeros(b, int))
