"""Optional CN-independent depth contamination; allele evidence is unchanged."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DepthOptions:
    outlier_probability: float = 0.05
    outlier_log_sd: float = 3.0
    likelihood_threads: int = 8

    def __post_init__(self):
        if (
            isinstance(self.likelihood_threads, bool)
            or not isinstance(self.likelihood_threads, int)
            or self.likelihood_threads < 1
        ):
            raise ValueError("likelihood_threads must be a positive integer")
        if (
            not np.isfinite(self.outlier_probability)
            or not 0 <= self.outlier_probability < 1
        ):
            raise ValueError("depth outlier probability must be in [0, 1)")
        if not np.isfinite(self.outlier_log_sd) or self.outlier_log_sd <= 0:
            raise ValueError("depth outlier log standard deviation must be positive")


@dataclass(frozen=True)
class BlockDepth:
    """Genome-wide RNA scores stored once per distinct fold."""

    values: np.ndarray
    state_to_fold: np.ndarray

    def expand(self, markers):
        return np.take(self.values[:, markers], self.state_to_fold, axis=2)


class DepthWorkspace:
    """Keep contamination fixed at reference exposure while calibrating inliers.

    Both its latent median and spread are independent of the fitted offset/noise;
    otherwise fitting the inlier baseline also changes which genes are outliers.
    """

    def __init__(self, data, model, options=DepthOptions()):
        self.data, self.model, self.options = data, model, options
        self._outlier = None

    def block_depth(self, parameters, *, variance=None):
        folds, inverse = np.unique(self.model.depth_folds, return_inverse=True)
        values = self.emissions(parameters, variance=variance, depth_folds=folds)
        return BlockDepth(values, inverse)

    def emissions(self, parameters, *, variance=None, depth_folds=None):
        from ..core.numerics.depth import poilog_logpmf
        from .model import depth_emissions

        if self.options.outlier_probability and self._outlier is None:
            genes = self.data.genes
            keep = (genes.expected > 0) & (genes.weight > 0)
            self._outlier = poilog_logpmf(
                genes.count[keep],
                genes.expected[keep],
                self.options.outlier_log_sd,
                threads=self.options.likelihood_threads,
            )
        return depth_emissions(
            self.data,
            parameters,
            self.model,
            outlier_probability=self.options.outlier_probability,
            likelihood_threads=self.options.likelihood_threads,
            outlier_log_likelihood=self._outlier,
            variance=variance,
            depth_folds=depth_folds,
        )
