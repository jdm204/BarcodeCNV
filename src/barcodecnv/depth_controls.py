"""Optional CN-independent depth contamination; allele evidence is unchanged."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DepthOptions:
    outlier_probability: float = 0.05
    outlier_log_sd: float = 3.0
    likelihood_threads: int = 8
    reference_error_sd: float = 0.0
    reference_outlier_probability: float = 0.0
    reference_outlier_log_sd: float = 3.0
    rescue_zero_reference: bool = False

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
        if not np.isfinite(self.reference_error_sd) or self.reference_error_sd < 0:
            raise ValueError("reference error standard deviation must be nonnegative")
        if (
            not np.isfinite(self.reference_outlier_probability)
            or not 0 <= self.reference_outlier_probability < 1
        ):
            raise ValueError("reference outlier probability must be in [0, 1)")
        if (
            not np.isfinite(self.reference_outlier_log_sd)
            or self.reference_outlier_log_sd <= 0
        ):
            raise ValueError(
                "reference outlier log standard deviation must be positive"
            )
        if not isinstance(self.rescue_zero_reference, bool):
            raise ValueError("rescue_zero_reference must be boolean")

    @classmethod
    def cohort_robust(
        cls,
        *,
        outlier_probability: float = 0.05,
        outlier_log_sd: float = 3.0,
        likelihood_threads: int = 8,
        reference_error_sd: float = 0.35,
        reference_outlier_probability: float = 0.05,
        reference_outlier_log_sd: float = 3.0,
        rescue_zero_reference: bool = True,
    ) -> "DepthOptions":
        """Opt into the experimental conditional cohort approximation.

        Despite this historical name, it is not a validated robust likelihood:
        it can overstate clonal evidence and miscall CN in small cohorts. Shared
        reference effects need joint state scoring; see RETHINK_TODO workstream 1.
        """
        return cls(
            outlier_probability=outlier_probability,
            outlier_log_sd=outlier_log_sd,
            likelihood_threads=likelihood_threads,
            reference_error_sd=reference_error_sd,
            reference_outlier_probability=reference_outlier_probability,
            reference_outlier_log_sd=reference_outlier_log_sd,
            rescue_zero_reference=rescue_zero_reference,
        )

    @property
    def uses_gene_shared_reference(self) -> bool:
        return (
            self.reference_error_sd > 0
            or self.reference_outlier_probability > 0
            or self.rescue_zero_reference
        )


class DepthWorkspace:
    """Keep contamination fixed at reference exposure while calibrating inliers.

    Both its latent median and spread are independent of the fitted offset/noise;
    otherwise fitting the inlier baseline also changes which genes are outliers.
    """

    def __init__(self, data, model, options=DepthOptions()):
        self.data, self.model, self.options = data, model, options
        self._outlier = None
        self._reference_cache = None

    def emissions(self, parameters):
        if self.options.uses_gene_shared_reference and not (
            len(self.data.group_ids) == 1
            and self.options.reference_error_sd == 0
            and self.options.reference_outlier_probability == 0
        ):
            from .reference_depth import ReferenceDepthCache, gene_shared_emissions

            if self._reference_cache is None:
                self._reference_cache = ReferenceDepthCache(self.data, self.options)
            return gene_shared_emissions(self._reference_cache, parameters, self.model)

        from .depth import poilog_logpmf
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
        )
