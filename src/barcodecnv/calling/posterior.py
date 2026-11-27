"""Common summaries of HMM state marginals, independent of evidence type."""

import numpy as np

from .model import class_probabilities, copy_number_probabilities


class PosteriorSummary:
    """Shared projections; concrete posterior types own their fitted parameters."""

    @property
    def probabilities(self):
        """Axes: group × genomic position × detailed oriented CN state."""
        return np.stack([p.probabilities for p in self.chains])

    @property
    def classes(self):
        """Axes: group × position × model.class_names (relative to baseline)."""
        return class_probabilities(self.probabilities, self.model)

    @property
    def copy_number_probabilities(self):
        """Absolute total-CN marginals; last axis follows model.copy_numbers."""
        return np.stack(
            [
                copy_number_probabilities(p.probabilities, self.model)
                for p in self.chains
            ]
        )

    @property
    def log_evidence(self):
        return np.array([p.log_evidence for p in self.chains])

    def sample_paths(self, draws=256, seed=None):
        """Zero-based state indices; axes draw × group × genomic position."""
        seeds = np.random.SeedSequence(seed).spawn(len(self.chains))
        return np.stack(
            [p.sample_paths(draws, s) for p, s in zip(self.chains, seeds)], axis=1
        )
