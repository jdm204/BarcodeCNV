"""CN × phase HMMs conditioned on shared discovery phase paths.

Posterior phase transitions replace the genetic-distance prior where available.
The conditional path integration is exact, but discovery's fitted AFs and model
are empirical-Bayes estimates, not an exact joint fit across all barcodes.
Legacy marginal-only discoveries retain independent transfer. Unresolved loci
retain the genetic-distance process; CN states remain barcode-specific.
"""

from dataclasses import dataclass

import numpy as np

from .calibration import fit_offset_and_noise
from .data import owned
from .depth_controls import DepthOptions, DepthWorkspace
from .fitting import CNPosterior, FitOptions, _fit_dispersion_objective
from .hmm import HMMEngine
from .model import CNVModel, allele_terms, estimate_parameters


@dataclass(frozen=True)
class JointChain:
    joint: object
    state_count: int

    @property
    def probabilities(self):
        return self.joint.probabilities.reshape(-1, self.state_count, 2).sum(axis=2)

    @property
    def log_evidence(self):
        return self.joint.log_evidence

    def sample_paths(self, draws=256, seed=None):
        return self.joint.sample_paths(draws, seed) // 2


class JointWorkspace:
    def __init__(
        self,
        data,
        model,
        parameters,
        *,
        depth_options=DepthOptions(),
        shared_phase=None,
        phase_paths=None,
    ):
        if np.any(np.diff(data.loci.marker) == 0):
            raise ValueError(
                "joint inference requires each SNP to occupy a distinct grid marker"
            )
        self.data, self.model = data, model
        self.depth_options = depth_options
        self.depth = DepthWorkspace(data, model, depth_options)
        n = len(data.grid)
        phase = np.full((n - 1, 2, 2), -np.inf)
        phase[:, 0, 0] = phase[:, 1, 1] = 0.0
        boundaries = np.array(
            [a != b for a, b in zip(data.grid.chrom[:-1], data.grid.chrom[1:])],
            dtype=bool,
        )
        phase[boundaries] = np.log(0.5)
        # A phase step occurs on entry to the next SNP; gene-only positions
        # simply carry phase forward. No artificial SNP is introduced.
        for locus, transition in enumerate(model.phase_transitions(data), 1):
            phase[data.loci.marker[locus] - 1] = transition
        self.shared_phase = None
        self.shared_loci = np.zeros(len(data.loci), dtype=bool)
        self.shared_potential = np.empty((0, 2))
        self.phase_paths = phase_paths
        self.phase_initial = np.full((n, 2), -np.log(2.0))
        if phase_paths is not None:
            from .phase_paths import PhasePathPosterior

            if not isinstance(phase_paths, PhasePathPosterior) or len(
                phase_paths.log_marginals
            ) != len(data.loci):
                raise ValueError("phase paths must match the prepared SNP axis")
            q = phase_paths.log_marginals
            if shared_phase is not None and not np.allclose(
                shared_phase, phase_paths.probabilities, atol=1e-10, equal_nan=True
            ):
                raise ValueError("shared phase disagrees with phase-path marginals")
            self.shared_phase = phase_paths.probabilities
            self.shared_loci = ~np.isnan(q).any(1)
            self.shared_potential = np.zeros((self.shared_loci.sum(), 2))
            linked = ~np.isnan(phase_paths.log_transitions).any((1, 2))
            chrom = np.asarray(data.grid.chrom)[data.loci.marker]
            if np.any(linked & (chrom[:-1] != chrom[1:])):
                raise ValueError("phase paths cannot link different chromosomes")
            loci = np.flatnonzero(self.shared_loci & (data.loci.marker > 0))
            # Reset at block starts, then replace within-block transitions by
            # the learned conditional kernel. Never multiply the old prior in.
            phase[data.loci.marker[loci] - 1] = q[loci, None, :]
            phase[data.loci.marker[1:][linked] - 1] = phase_paths.log_transitions[
                linked
            ]
            initial = np.full(2, -np.log(2.0))
            if len(data.loci) and data.loci.marker[0] == 0 and self.shared_loci[0]:
                initial = q[0]
            # Zero-emission filtering supplies the correct prior at *any* grid
            # cut, including cuts within a phase block or between two SNPs.
            self.phase_initial = (
                HMMEngine(phase, initial).infer(np.zeros((n, 2)))._filtered
            )
        elif shared_phase is not None:
            q = owned(shared_phase, float)
            if (
                q.shape != (len(data.loci),)
                or np.isinf(q).any()
                or np.any((q < 0) | (q > 1))
            ):
                raise ValueError(
                    "shared phase must give a probability per allele locus"
                )
            self.shared_phase = q
            self.shared_loci = np.isfinite(q)
            markers = data.loci.marker[self.shared_loci]
            # Reset on entry: a discovery posterior marginal already includes
            # phase smoothing; multiplying by the old transition would count
            # that prior again. The unary 2*q below cancels this uniform reset,
            # also at the first marker of any independently called region.
            phase[markers[markers > 0] - 1] = -np.log(2.0)
            with np.errstate(divide="ignore"):
                self.shared_potential = np.log(2.0) + np.stack(
                    (np.log(q[self.shared_loci]), np.log1p(-q[self.shared_loci])),
                    axis=1,
                )
        self.phase_transitions = phase
        self._engine = None
        self.factorized = type(model).cn_transitions is CNVModel.cn_transitions
        positions = (data.grid.start.astype(float) + data.grid.end) / 2
        distances = np.diff(positions)
        distances[boundaries] = np.inf
        self.log_stay = -distances / model.correlation_length_bp
        with np.errstate(divide="ignore"):
            self.log_reset = np.log(-np.expm1(self.log_stay))
        self.terms = allele_terms(data, model, parameters)
        self.indices = [
            np.flatnonzero(data.alleles.group == b) for b in range(len(data.group_ids))
        ]

    @property
    def engine(self):
        # Calibration needs only the factorized forward score; avoid allocating
        # a dense transition tensor unless marginals or a custom prior need it.
        if self._engine is None:
            k = len(self.model.states)
            cn = self.model.cn_transitions(self.data.grid)
            transitions = (
                cn[:, :, None, :, None] + self.phase_transitions[:, None, :, None, :]
            ).reshape(len(self.data.grid) - 1, 2 * k, 2 * k)
            self._engine = HMMEngine(
                transitions,
                (np.log(self.model.initial)[:, None] + self.phase_initial[0]).ravel(),
            )
        return self._engine

    def emissions(self, parameters):
        """Yield each group's position × CN × phase count log likelihoods."""
        data, model = self.data, self.model
        depth = self.depth.emissions(parameters)
        for b, indices in enumerate(self.indices):
            emission = np.repeat(depth[b, :, :, None], 2, axis=2)
            markers = data.loci.marker[data.alleles.locus[indices]]
            np.add.at(emission, markers, self.terms[indices])
            if model.phase_locus_weight:
                pop = np.clip(data.loci.population_phase, 1e-6, 1 - 1e-6)
                missing = ~self.shared_loci
                emission[data.loci.marker[missing]] += (
                    model.phase_locus_weight
                    * np.stack((np.log(pop[missing]), np.log1p(-pop[missing])), axis=1)[
                        :, None, :
                    ]
                )
            emission[data.loci.marker[self.shared_loci]] += self.shared_potential[
                :, None, :
            ]
            yield emission

    def infer(self, parameters, *, marginals=True):
        data, model = self.data, self.model
        chains, phase, scores = [], [], []
        for emission in self.emissions(parameters):
            if not marginals and self.factorized:
                from .joint_forward import log_evidence

                score = log_evidence(
                    emission,
                    self.log_stay,
                    self.log_reset,
                    self.phase_transitions,
                    np.log(model.initial),
                    self.phase_initial[0],
                )
                if not np.isfinite(score):
                    raise ValueError(
                        "observations have zero or nonfinite probability under this HMM"
                    )
                scores.append(score)
                continue
            result = self.engine.infer(
                emission.reshape(len(data.grid), 2 * len(model.states)),
                marginals=marginals,
            )
            if marginals:
                chains.append(JointChain(result, len(model.states)))
                phase.append(
                    result.probabilities[data.loci.marker]
                    .reshape(-1, len(model.states), 2)
                    .sum(1)[:, 0]
                )
            else:
                scores.append(result)
        if not marginals:
            return float(sum(scores))
        return CNPosterior(
            data,
            model,
            parameters,
            owned(phase, float, ndim=2),
            tuple(chains),
            self.depth_options,
        )


def infer_joint(
    data,
    model,
    parameters,
    *,
    depth_options=DepthOptions(),
    shared_phase=None,
    phase_paths=None,
):
    return JointWorkspace(
        data,
        model,
        parameters,
        depth_options=depth_options,
        shared_phase=shared_phase,
        phase_paths=phase_paths,
    ).infer(parameters)


def fit_joint_depth(
    data,
    model,
    *,
    options=FitOptions(),
    depth_options=DepthOptions(),
    shared_phase=None,
    phase_paths=None,
):
    """Fit baseline offset and noise, or noise alone when explicitly requested."""
    initial = estimate_parameters(data)
    workspace = JointWorkspace(
        data,
        model,
        initial,
        depth_options=depth_options,
        shared_phase=shared_phase,
        phase_paths=phase_paths,
    )

    def score(parameters):
        return workspace.infer(parameters, marginals=False)

    if options.joint_depth_calibration == "noise_only":
        return _fit_dispersion_objective(initial, score, options)
    genes = data.genes
    observations = int(np.count_nonzero((genes.expected > 0) & (genes.weight > 0)))
    checkpoint = None
    if options.calibration_checkpoint is not None:
        from .calibration_checkpoint import ObjectiveCheckpoint, fingerprint

        checkpoint = ObjectiveCheckpoint(
            options.calibration_checkpoint,
            fingerprint(
                data,
                model,
                initial,
                depth_options,
                options,
                "shared_discovery_paths_v1"
                if phase_paths is not None
                else "shared_discovery_marginals_v1",
                phase_paths if phase_paths is not None else workspace.shared_phase,
            ),
        )
    return fit_offset_and_noise(
        initial, score, options, observations=observations, checkpoint=checkpoint
    )
