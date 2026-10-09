"""Model-owned inference workspaces sharing numerical optimizers and HMMs."""

from dataclasses import dataclass

import numpy as np

from .depth_controls import DepthWorkspace
from .fitting import (
    _fit_dispersion_objective,
    fit_phase_and_dispersion,
    infer_barcodes,
)
from .hmm import HMMEngine
from .posterior import PosteriorSummary


@dataclass(frozen=True)
class DepthParameters:
    alpha: float
    mu: float = 0.0

    def __post_init__(self):
        if not np.isfinite(self.alpha) or self.alpha < 0 or not np.isfinite(self.mu):
            raise ValueError("depth dispersion must be nonnegative and location finite")


@dataclass(frozen=True)
class TotalCNPosterior(PosteriorSummary):
    data: object
    model: object
    parameters: DepthParameters
    chains: tuple
    depth_options: object


@dataclass(frozen=True)
class ModelFit:
    posterior: object
    dispersion: object

    @property
    def classes(self):
        return self.posterior.classes


class TotalCNWorkspace:
    def __init__(self, data, model, depth_options):
        self.data, self.model, self.depth_options = data, model, depth_options
        self.depth = DepthWorkspace(data, model, depth_options)
        self.engine = HMMEngine(model.cn_transitions(data.grid), np.log(model.initial))

    def infer(self, parameters):
        return TotalCNPosterior(
            self.data,
            self.model,
            parameters,
            tuple(self.engine.infer(e) for e in self.depth.emissions(parameters)),
            self.depth_options,
        )

    def fit_parameters(self, *, options):
        """Calibrate the likelihood without computing unused posterior marginals."""
        g = self.data.genes
        keep = (g.count > 0) & (g.expected > 0)
        ratios = np.log(g.count[keep] / g.expected[keep])
        sigma = (
            0.5
            if len(ratios) < 2
            else max(0.05, 1.4826 * np.median(np.abs(ratios - np.median(ratios))))
        )
        initial = DepthParameters(float(np.expm1(sigma * sigma)))
        noise = _fit_dispersion_objective(
            initial,
            lambda p: sum(
                self.engine.infer(e, marginals=False) for e in self.depth.emissions(p)
            ),
            options,
        )
        if not noise.converged:
            raise RuntimeError("total-CN dispersion search did not converge")
        return noise

    def fit(self, *, options, pooled_data=None):
        noise = self.fit_parameters(options=options)
        return ModelFit(self.infer(noise.parameters), noise)


class HaplotypeWorkspace:
    def __init__(self, data, model, depth_options):
        self.data, self.model, self.depth_options = data, model, depth_options

    def fit_parameters(self, *, options):
        from .joint import fit_joint_depth

        noise = fit_joint_depth(
            self.data, self.model, options=options, depth_options=self.depth_options
        )
        if not noise.converged:
            raise RuntimeError("haplotype depth calibration did not converge")
        return noise

    def fit(self, *, options, pooled_data=None):
        if pooled_data is None:
            from .joint import infer_joint

            noise = self.fit_parameters(options=options)
            return ModelFit(
                infer_joint(
                    self.data,
                    self.model,
                    noise.parameters,
                    depth_options=self.depth_options,
                ),
                noise,
            )
        pooled = fit_phase_and_dispersion(
            pooled_data, self.model, options=options, depth_options=self.depth_options
        )
        return infer_barcodes(self.data, self.model, pooled, options=options)
