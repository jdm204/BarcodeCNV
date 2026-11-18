"""Continuous gene-shared reference updates for structured variational inference.

The multiplicative barcode tail here is centred on each candidate dosage. This
is an explicit model variant of JointDepthLikelihood(outlier_center="dosage"),
not an approximation to its cohort-centred outlier. Conditional on one shared
gene log scale, barcode factors separate. We retain the scale distribution and
its prior/entropy contribution, rather than exporting fitted barcode messages
as independently marginalized likelihoods.

For fixed barcode state probabilities, the optimal gene factor is proportional
to p(t) exp(sum_b E_q(C_b) log p(y_b | C_b,t)). Adaptive continuous quadrature
returns its expected log potentials and negative KL. Reference-free genes use
log(Y) + differential entropy against Lebesgue measure, as in the normalized
allocation model; the observations are not plugged into independent rates.
"""

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from .joint_reference import JointDepthLikelihood, _log_quadrature
from .model import nb_logpmf
from .reference_curve import GeneScaleCurve
from .reference_pln import reference_pln


@dataclass(frozen=True)
class GeneScalePosterior:
    gene: int
    nodes: np.ndarray
    weights: np.ndarray
    log_normalizer: float | None
    constant: float


@dataclass(frozen=True)
class ReferenceUpdate:
    expected_log_likelihood: np.ndarray
    constant: float
    genes: tuple


class SharedReferenceFactors:
    """Gene updates with supplied calibration and dosage-centred barcode tails."""

    def __init__(self, data, model, parameters, options, marker_indices):
        self.depth = JointDepthLikelihood(data, model, options, outlier_center="dosage")
        self.parameters = parameters
        self.marker_indices = np.asarray(marker_indices, int)
        self.local = {int(marker): i for i, marker in enumerate(self.marker_indices)}
        self.genes = tuple(
            g
            for g, marker in enumerate(self.depth.markers)
            if int(marker) in self.local
        )
        self._curves = {}

    def _scale_curve(self, gene, terms, centres, barcodes):
        if gene in self._curves:
            return self._curves[gene]
        budget = min(16 * 1024**2, (64 * 1024**2) // len(self.genes))
        curve = GeneScaleCurve(
            terms, centres, self.depth.model.depth_folds, barcodes, budget
        )
        self._curves[gene] = curve
        return curve

    def _terms(self, gene):
        work, parameters = self.depth, self.parameters
        active, exposure, referenced = work._observations(gene)
        y = work.counts[active, gene]
        total = int(y.sum())
        if not len(y) or (not referenced and (total == 0 or len(y) == 1)):
            return active, None, None, referenced, total
        # Reference-free t is log total scale at unit fold. An arbitrary
        # library-size unit and fitted global offset have no absolute meaning.
        baseline = (
            exposure * np.exp(parameters.mu)
            if referenced
            else exposure / exposure.sum()
        )
        folds, states = np.unique(work.model.depth_folds, return_inverse=True)
        log_rate = np.log(baseline)[:, None] + np.log(folds)[None, :]
        options = work.options
        sigma = float(np.sqrt(np.log1p(parameters.alpha)))

        def terms(t):
            log_mean = np.asarray(t)[..., None, None] + log_rate
            if work.model.depth_family == "nb":
                value = nb_logpmf(y[:, None], np.exp(log_mean), parameters.alpha)
            else:
                value = reference_pln(
                    y[:, None], log_mean, sigma, threads=options.likelihood_threads
                )
            if options.outlier_probability:
                tail = reference_pln(
                    y[:, None],
                    log_mean,
                    options.outlier_log_sd,
                    threads=options.likelihood_threads,
                )
                value = np.logaddexp(
                    np.log1p(-options.outlier_probability) + value,
                    np.log(options.outlier_probability) + tail,
                )
            return value[..., states]

        centres = (np.log(y[:, None] + 0.5) - log_rate).ravel()
        return active, terms, centres, referenced, total

    def gene_update(self, gene, probabilities):
        """Optimize one continuous reference factor, not barcode CN states."""
        work = self.depth
        p = np.asarray(probabilities, float)
        shape = (work.shape[0], len(work.model.states))
        if (
            p.shape != shape
            or np.any(~np.isfinite(p))
            or np.any(p < 0)
            or not np.allclose(p.sum(1), 1)
        ):
            raise ValueError(
                "one normalized state distribution is required per barcode"
            )
        active, terms, centres, referenced, total = self._terms(gene)
        expected = np.zeros(shape)
        if terms is None:
            return expected, GeneScalePosterior(
                gene, np.empty(0), np.empty(0), 0.0, 0.0
            )
        weights = p[active]

        options = work.options
        eps, sd = options.reference_outlier_probability, options.reference_error_sd
        point = referenced and sd == 0
        if referenced and not point:
            location = -(sd**2) / 2
            centres = np.r_[centres, location + sd * np.array([-8, 0, 8])]
        if referenced and eps:
            centres = np.r_[
                centres, options.reference_outlier_log_sd * np.array([-8, 0, 8])
            ]

        def log_prior(t):
            t = np.asarray(t)
            if not referenced:
                return np.zeros_like(t)
            tail_sd = options.reference_outlier_log_sd
            tail = -0.5 * (t / tail_sd) ** 2 - np.log(tail_sd * np.sqrt(2 * np.pi))
            if point:
                return np.log(eps) + tail
            inlier = -0.5 * ((t + sd**2 / 2) / sd) ** 2 - np.log(
                sd * np.sqrt(2 * np.pi)
            )
            if not eps:
                return inlier
            return np.logaddexp(np.log1p(-eps) + inlier, np.log(eps) + tail)

        if not point or eps:
            curve = self._scale_curve(gene, terms, centres, len(weights))
            average, moments = curve.functions(weights)
            nodes, node_weights, log_z, mean = _log_quadrature(
                lambda t: average(t) + log_prior(t), centres, moments
            )
        else:
            nodes, node_weights, log_z, mean = (
                np.empty(0),
                np.empty(0),
                -np.inf,
                np.zeros_like(weights),
            )
        if point:
            point_terms = terms(0.0)
            point_score = np.log1p(-eps) + float(np.sum(weights * point_terms))
            combined = float(np.logaddexp(log_z, point_score))
            masses = np.exp(np.array([log_z, point_score]) - combined)
            mean = masses[0] * mean + masses[1] * point_terms
            nodes = np.r_[nodes, 0.0]
            node_weights = np.r_[masses[0] * node_weights, masses[1]]
            log_z = combined
        # Optimal q(t) obeys E[log p(t) - log q(t)] = log Z - E[log L].
        # This uses continuous entropy, not entropy of the quadrature weights.
        log_z += 0 if referenced else np.log(total)
        constant = log_z - float(np.sum(weights * mean))
        expected[active] = mean
        return expected, GeneScalePosterior(gene, nodes, node_weights, log_z, constant)

    def initial(self, strategy="reference"):
        """Start referenced genes from an unfitted inlier reference distribution.

        Fitting scales against the state prior first can absorb a real CNA and
        trap subsequent conditional boundary search. This valid initial q(t)
        pays its KL to the full gene-mixture prior, then ordinary coordinate
        updates optimize it. No observations are reused as prior evidence.
        """
        work, options = self.depth, self.depth.options
        if strategy not in {"reference", "cohort", "relative_median"}:
            raise ValueError("unknown shared-reference initialization")
        expected = np.zeros(
            (work.shape[0], len(self.marker_indices), len(work.model.states))
        )
        posteriors = []
        p = np.broadcast_to(work.model.initial, (work.shape[0], len(work.model.states)))
        for gene in self.genes:
            active, terms, _, referenced, _ = self._terms(gene)
            marker = self.local[int(work.markers[gene])]
            if strategy == "cohort" or not referenced or terms is None:
                mean, posterior = self.gene_update(gene, p)
                if (
                    strategy == "relative_median"
                    and not referenced
                    and terms is not None
                ):
                    # A scale-shifted starting distribution is still a valid
                    # reference-free q(t), with unchanged differential entropy.
                    # The exposure-weighted lower median avoids a cohort-mean
                    # initialization swallowing a real relative dosage contrast.
                    _, exposure, _ = work._observations(gene)
                    rates = (work.counts[active, gene] + 0.5) / exposure
                    order = np.argsort(rates, kind="stable")
                    chosen = np.searchsorted(
                        np.cumsum(exposure[order]), exposure.sum() / 2
                    )
                    centre = np.log(rates[order[chosen]] * exposure.sum())
                    nodes = (
                        posterior.nodes + centre - posterior.weights @ posterior.nodes
                    )
                    mean[active] = np.einsum(
                        "q,qbk->bk", posterior.weights, terms(nodes)
                    )
                    posterior = GeneScalePosterior(
                        gene, nodes, posterior.weights, None, posterior.constant
                    )
                expected[:, marker] += mean
                posteriors.append(posterior)
                continue
            sd, eps = options.reference_error_sd, options.reference_outlier_probability
            if sd == 0:
                nodes, weights, mean = np.array([0.0]), np.array([1.0]), terms(0.0)
                constant = float(np.log1p(-eps))
            else:
                location = -(sd**2) / 2

                def log_q(t, location=location, sd=sd):
                    return norm.logpdf(t, location, sd)

                def moments(t, log_q=log_q, eps=eps, terms=terms):
                    inlier = log_q(t)
                    log_prior = (
                        np.logaddexp(
                            np.log1p(-eps) + inlier,
                            np.log(eps)
                            + norm.logpdf(t, 0, options.reference_outlier_log_sd),
                        )
                        if eps
                        else inlier
                    )
                    return np.column_stack(
                        (terms(t).reshape(len(t), -1), log_prior - inlier)
                    )

                nodes, weights, _, values = _log_quadrature(
                    log_q, location + sd * np.array([-8, 0, 8]), moments
                )
                mean, constant = (
                    values[:-1].reshape(int(active.sum()), -1),
                    float(values[-1]),
                )
            expected[active, marker] += mean
            posteriors.append(GeneScalePosterior(gene, nodes, weights, None, constant))
        return ReferenceUpdate(
            expected, float(sum(p.constant for p in posteriors)), tuple(posteriors)
        )

    def update(self, probabilities, cuts):
        """Coordinate update for all genes from segment CN marginals."""
        p = np.asarray(probabilities)
        shape = (self.depth.shape[0], len(cuts) - 1, len(self.depth.model.states))
        if p.shape != shape:
            raise ValueError(
                "CN probabilities disagree with barcode/segment/state axes"
            )
        expected = np.zeros((shape[0], len(self.marker_indices), shape[2]))
        posterior = []
        for gene in self.genes:
            marker = self.local[int(self.depth.markers[gene])]
            segment = np.searchsorted(cuts, marker, side="right") - 1
            mean, result = self.gene_update(gene, p[:, segment])
            expected[:, marker] += mean
            posterior.append(result)
        return ReferenceUpdate(
            expected, float(sum(g.constant for g in posterior)), tuple(posterior)
        )
