"""Prepared phase prior and explicit user-supplied posterior chains."""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from ..core.numerics.logmath import compress_phase as compress_phase
from ..io.data import owned


def prior_phase_process(data, model):
    """Genetic-distance phase prior on the full observation grid.

    Phase advances on entry to a SNP, persists through gene-only markers, and
    restarts between chromosomes. This contains no posterior from these reads.
    """
    if np.any(np.diff(data.loci.marker) == 0):
        raise ValueError(
            "joint inference requires each SNP to occupy a distinct grid marker"
        )
    phase = np.full((len(data.grid) - 1, 2, 2), -np.inf)
    phase[:, 0, 0] = phase[:, 1, 1] = 0.0
    boundaries = np.array(
        [a != b for a, b in zip(data.grid.chrom[:-1], data.grid.chrom[1:])], dtype=bool
    )
    phase[boundaries] = -np.log(2.0)
    for locus, transition in enumerate(model.phase_transitions(data), 1):
        phase[data.loci.marker[locus] - 1] = transition
    return phase


@dataclass(frozen=True)
class PhasePathPosterior:
    log_marginals: np.ndarray
    log_transitions: np.ndarray

    def __post_init__(self):
        q = owned(self.log_marginals, float, ndim=2)
        tr = owned(self.log_transitions, float, ndim=3)
        if q.shape != (len(q), 2) or tr.shape != (max(0, len(q) - 1), 2, 2):
            raise ValueError("phase-path axes must match the prepared SNP axis")
        for values, axis in ((q, 1), (tr, (1, 2))):
            missing = np.isnan(values)
            if np.isposinf(values).any() or np.any(
                missing.any(axis) != missing.all(axis)
            ):
                raise ValueError("phase paths require complete rows or missing blocks")
        known = ~np.isnan(q).any(1)
        linked = ~np.isnan(tr).any((1, 2))
        if (
            not np.allclose(logsumexp(q[known], axis=1), 0, atol=1e-10)
            or not np.allclose(logsumexp(tr[linked], axis=2), 0, atol=1e-10)
            or np.any(linked & ~(known[:-1] & known[1:]))
        ):
            raise ValueError("phase-path probabilities must be normalized and covered")
        predicted = logsumexp(q[:-1][linked, :, None] + tr[linked], axis=1)
        if not np.allclose(predicted, q[1:][linked], atol=1e-9):
            raise ValueError("phase-path transitions disagree with SNP marginals")
        object.__setattr__(self, "log_marginals", q)
        object.__setattr__(self, "log_transitions", tr)

    @property
    def probabilities(self):
        return np.exp(self.log_marginals[:, 0])

    @classmethod
    def from_blocks(cls, locus_count, blocks):
        """Combine nonoverlapping (locus indices, HMMPosterior) discovery blocks."""
        q = np.full((locus_count, 2), np.nan)
        tr = np.full((max(0, locus_count - 1), 2, 2), np.nan)
        for loci, posterior in blocks:
            ix = owned(loci, int)
            if (
                not len(ix)
                or ix[0] < 0
                or ix[-1] >= locus_count
                or np.any(np.diff(ix) != 1)
                or not np.isnan(q[ix]).all()
                or posterior.probabilities.shape != (len(ix), 2)
            ):
                raise ValueError("phase blocks must cover disjoint contiguous SNPs")
            q[ix], tr[ix[:-1]] = posterior.markov_parameters()
        return cls(q, tr)

    def save(self, path):
        np.savez_compressed(
            path,
            schema=1,
            log_marginals=self.log_marginals,
            log_transitions=self.log_transitions,
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as saved:
            if saved["schema"].item() != 1:
                raise ValueError("unsupported phase-path schema")
            return cls(saved["log_marginals"], saved["log_transitions"])
