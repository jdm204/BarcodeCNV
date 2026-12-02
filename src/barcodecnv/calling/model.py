"""Julia CNVModel1 catalogue/priors with selectable NB or PLN depth emissions."""

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass

import numpy as np
from scipy.special import expit, logit
from scipy.stats import betabinom, nbinom, poisson

from ..io.data import PreparedCounts


@dataclass(frozen=True)
class State:
    label: str
    h1: int
    h2: int
    fold: float
    broad: int

    @property
    def total_cn(self):
        return self.h1 + self.h2


STATES = tuple(
    State(label, a, b, fold, broad)
    for label, major, minor, fold, broad in (
        ("diploid", 1, 1, 1.0, 0),
        ("del", 1, 0, 0.5, 2),
        ("loh", 2, 0, 1.0, 3),
        ("gain", 2, 1, 1.5, 1),
        ("amp", 5, 1, 3.0, 1),
        ("bdel", 0, 0, 0.05, 2),
    )
    for a, b in (
        ((major, minor),) if major == minor else ((major, minor), (minor, major))
    )
)
CLASS_NAMES = ("diploid", "gain", "loss", "cnloh")


def _relative_class(total, minor, ploidy):
    if total != ploidy:
        return 2 if total < ploidy else 1
    if minor == 0:
        return 3
    return 4 if ploidy == 4 and minor != 2 else 0


@dataclass(frozen=True)
class CNVModel(ABC):
    """Statistical model configuration; provisioning belongs to evidence/resources."""

    correlation_length_bp: float = 30e6
    baseline_probability: float = 0.8
    depth_family: str = "pln"
    baseline_ploidy: int = 2

    @property
    @abstractmethod
    def states(self): ...

    @property
    @abstractmethod
    def initial(self): ...

    @property
    @abstractmethod
    def evidence_kind(self): ...

    @property
    @abstractmethod
    def class_names(self): ...

    @property
    @abstractmethod
    def class_labels(self): ...

    @property
    @abstractmethod
    def state_classes(self): ...

    @abstractmethod
    def compile(self, data, *, depth_options): ...

    def metadata(self):
        return {"type": type(self).__name__, **asdict(self)}

    @property
    def copy_numbers(self):
        return tuple(sorted({s.total_cn for s in self.states}))

    @property
    def depth_folds(self):
        return np.array(
            [max(s.total_cn, 0.1) / self.baseline_ploidy for s in self.states]
        )

    def cn_transitions(self, grid):
        positions = (grid.start.astype(float) + grid.end) / 2
        distances = np.diff(positions)
        boundary = np.array(
            [a != b for a, b in zip(grid.chrom[:-1], grid.chrom[1:])], dtype=bool
        )
        distances[boundary] = np.inf
        persistence = np.exp(-distances / self.correlation_length_bp)
        reset = -np.expm1(-distances / self.correlation_length_bp)
        transitions = (
            reset[:, None, None]
            * np.broadcast_to(
                self.initial, (len(distances), len(self.states), len(self.states))
            ).copy()
        )
        transitions += persistence[:, None, None] * np.eye(len(self.states))
        with np.errstate(divide="ignore"):
            return np.log(transitions)


@dataclass(frozen=True)
class HaplotypeCNModel(CNVModel):
    """Shared allele likelihood, phase process and reporting for dual models."""

    @property
    def evidence_kind(self):
        return "dual"

    def compile(self, data, *, depth_options):
        from .workspaces import HaplotypeWorkspace

        return HaplotypeWorkspace(data, self, depth_options)

    phase_switch_rate_per_cm: float = 1.0
    allele_concentration: float = 20.0
    allele_background: float = 0.1

    def __post_init__(self):
        if isinstance(
            self.baseline_ploidy, (bool, np.bool_)
        ) or self.baseline_ploidy not in (2, 3, 4):
            raise ValueError("baseline_ploidy must be 2, 3 or 4")
        if self.depth_family not in ("nb", "pln"):
            raise ValueError("depth_family must be nb or pln")
        if not all(
            np.isfinite(v) for k, v in vars(self).items() if k != "depth_family"
        ):
            raise ValueError("model parameters must be finite")
        if (
            self.correlation_length_bp <= 0
            or not 0 < self.baseline_probability < 1
            or min(self.allele_concentration, self.allele_background) <= 0
            or self.phase_switch_rate_per_cm < 0
        ):
            raise ValueError("invalid model parameters")

    @property
    def state_classes(self):
        """Baseline-relative class index for each absolute allele-copy state."""
        if self.baseline_ploidy == 2:
            return np.array([s.broad for s in self.states])
        return np.array(
            [
                _relative_class(s.total_cn, min(s.h1, s.h2), self.baseline_ploidy)
                for s in self.states
            ]
        )

    @property
    def class_names(self):
        classes = (
            CLASS_NAMES
            if self.baseline_ploidy == 2
            else ("baseline", "gain", "loss", "cnloh")
        )
        return classes + (("cnimbalance",) if self.baseline_ploidy == 4 else ())

    @property
    def class_labels(self):
        labels = (
            "Diploid"
            if self.baseline_ploidy == 2
            else f"Baseline (CN{self.baseline_ploidy})",
            "Gain",
            "Loss",
            "CN-LOH",
        )
        return labels + (("CN-neutral imbalance",) if self.baseline_ploidy == 4 else ())

    def phase_transitions(self, data):
        loc = data.loci
        if loc.physical_transitions is not None:
            if not np.isclose(self.phase_switch_rate_per_cm, 1.0):
                raise ValueError(
                    "physical phase transitions require default phase_switch_rate_per_cm=1.0"
                )
            return loc.physical_transitions
        distance = np.diff(loc.genetic_cm)
        boundary = np.array(
            [
                data.grid.chrom[a] != data.grid.chrom[b]
                for a, b in zip(loc.marker[:-1], loc.marker[1:])
            ],
            dtype=bool,
        )
        distance[boundary] = 0
        switch = -np.expm1(-2 * self.phase_switch_rate_per_cm * distance) / 2
        switch[boundary] = 0.5
        tr = np.empty((len(switch), 2, 2))
        tr[:, 0, 0] = tr[:, 1, 1] = 1 - switch
        tr[:, 0, 1] = tr[:, 1, 0] = switch
        with np.errstate(divide="ignore"):
            return np.log(tr)


@dataclass(frozen=True)
class HaplotypeCNModel1(HaplotypeCNModel):
    """Small allele-copy catalogue and configuration priors for each baseline.

    At 2N the catalogue contains diploid 1+1, losses 1+0/0+0, CN-LOH 2+0, and
    gains 2+1/5+1. At 3N it contains baseline 2+1, losses 1+1/2+0/1+0/0+0,
    triploid CN-LOH 3+0, and gains 2+2/3+1/5+1. At 4N it contains baseline 2+2,
    losses 2+1/1+1/0+0, CN-LOH 4+0, neutral imbalance 3+1, and gains 3+2/5+1,
    including both orientations of unequal allele counts.
    """

    catalogue_version: int = 2

    def __post_init__(self):
        super().__post_init__()
        if self.catalogue_version not in (1, 2):
            raise ValueError("HaplotypeCNModel1 catalogue_version must be 1 or 2")

    @property
    def states(self):
        """Allele-copy catalogue used by this model."""
        if self.baseline_ploidy == 2 or (
            self.baseline_ploidy == 3 and self.catalogue_version == 1
        ):
            return STATES
        if self.baseline_ploidy == 3:
            pairs = (
                (2, 1),
                (1, 1),
                (2, 0),
                (1, 0),
                (3, 0),
                (2, 2),
                (3, 1),
                (5, 1),
                (0, 0),
            )
            return tuple(
                State(
                    f"cn{major + minor}_{major}_{minor}",
                    a,
                    b,
                    max(major + minor, 0.1) / 3,
                    _relative_class(major + minor, minor, 3),
                )
                for major, minor in pairs
                for a, b in (
                    ((major, minor),)
                    if major == minor
                    else ((major, minor), (minor, major))
                )
            )
        return tuple(
            State(
                f"cn{major + minor}_{major}_{minor}",
                a,
                b,
                max(major + minor, 0.1) / 4,
                _relative_class(major + minor, minor, 4),
            )
            for major, minor in (
                (2, 2),
                (2, 1),
                (1, 1),
                (4, 0),
                (3, 1),
                (3, 2),
                (5, 1),
                (0, 0),
            )
            for a, b in (
                ((major, minor),)
                if major == minor
                else ((major, minor), (minor, major))
            )
        )

    @property
    def initial(self):
        baseline = (int(np.ceil(self.baseline_ploidy / 2)), self.baseline_ploidy // 2)
        pairs = [(max(s.h1, s.h2), min(s.h1, s.h2)) for s in self.states]
        alternatives = len(set(pairs) - {baseline})
        return np.array(
            [
                (
                    self.baseline_probability
                    if pair == baseline
                    else (1 - self.baseline_probability) / alternatives
                )
                / (1 if s.h1 == s.h2 else 2)
                for s, pair in zip(self.states, pairs)
            ]
        )


@dataclass(frozen=True)
class HaplotypeCNModelLarge(HaplotypeCNModel):
    """All allele configurations at CN0–6 (28 oriented states).

    The balanced baseline configuration receives baseline_probability. Remaining
    mass is uniform over total-CN buckets with alternative configurations, then
    over unordered allele configurations within each bucket, then orientations.
    Thus adding configurations does not favour high CN through multiplicity.
    This is an optional catalogue, not an automatically calibrated model.
    """

    @property
    def states(self):
        # Keep legacy State.fold/broad descriptors for existing 2N/3N saved
        # catalogues. Emissions always use the baseline-relative depth_folds.
        reporting_ploidy = 4 if self.baseline_ploidy == 4 else 2
        return tuple(
            State(
                f"cn{total}_{major}_{minor}",
                a,
                b,
                max(total, 0.1) / reporting_ploidy,
                _relative_class(total, minor, reporting_ploidy),
            )
            for total in range(7)
            for minor in range(total // 2 + 1)
            for major in (total - minor,)
            for a, b in (
                ((major, minor),)
                if major == minor
                else ((major, minor), (minor, major))
            )
        )

    @property
    def initial(self):
        baseline = (int(np.ceil(self.baseline_ploidy / 2)), self.baseline_ploidy // 2)
        pairs = [(max(s.h1, s.h2), min(s.h1, s.h2)) for s in self.states]
        alternatives = set(pairs) - {baseline}
        totals = {sum(pair) for pair in alternatives}
        probabilities = []
        for pair in pairs:
            if pair == baseline:
                mass = self.baseline_probability
            else:
                configurations = sum(sum(p) == sum(pair) for p in alternatives)
                mass = (1 - self.baseline_probability) / len(totals) / configurations
            probabilities.append(mass / (1 if pair[0] == pair[1] else 2))
        return np.array(probabilities)


@dataclass(frozen=True)
class Parameters:
    alpha: float
    mu: float = 0.0
    allele_logit_bias: float = 0.0

    def __post_init__(self):
        if not all(np.isfinite(v) for v in vars(self).values()) or self.alpha < 0:
            raise ValueError("dispersion must be nonnegative and all parameters finite")


def estimate_parameters(data: PreparedCounts):
    """Julia heuristic initialization only; fitted dispersion is a separate step."""
    g, a = data.genes, data.alleles
    keep = (g.count > 0) & (g.expected > 0)
    ratios = np.log(g.count[keep] / g.expected[keep])
    sigma = (
        0.5
        if len(ratios) < 2
        else max(0.05, 1.4826 * np.median(np.abs(ratios - np.median(ratios))))
    )
    w = np.asarray(a.het, dtype=np.float64)
    h1_sum = float(np.sum(w * a.h1))
    h2_sum = float(np.sum(w * a.h2))
    total = h1_sum + h2_sum
    fraction = 0.5 if total == 0 else np.clip(h1_sum / total, 0.45, 0.55)
    return Parameters(
        float(np.expm1(sigma * sigma)), allele_logit_bias=float(logit(fraction))
    )


def nb_logpmf(count, mean, alpha):
    """NB2 parameterization; alpha=0 is its exact Poisson limit."""
    if np.ndim(alpha) == 0:
        if alpha == 0:
            return poisson.logpmf(count, mean)
        return nbinom.logpmf(count, 1 / alpha, 1 / (1 + alpha * mean))
    alpha = np.asarray(alpha, dtype=float)
    if not np.any(alpha):
        return poisson.logpmf(count, mean)
    if np.all(alpha > 0):
        return nbinom.logpmf(count, 1 / alpha, 1 / (1 + alpha * mean))
    shape = np.broadcast(count, mean, alpha).shape
    count_b = np.broadcast_to(count, shape)
    mean_b = np.broadcast_to(mean, shape)
    alpha_b = np.broadcast_to(alpha, shape)
    out = np.empty(shape, dtype=float)
    zero = alpha_b == 0
    out[zero] = poisson.logpmf(count_b[zero], mean_b[zero])
    nz = ~zero
    a_nz = alpha_b[nz]
    m_nz = mean_b[nz]
    out[nz] = nbinom.logpmf(count_b[nz], 1 / a_nz, 1 / (1 + a_nz * m_nz))
    return out


def depth_emissions(
    data,
    parameters,
    model=HaplotypeCNModel1(),
    *,
    outlier_probability=0.0,
    outlier_log_likelihood=None,
    likelihood_threads=8,
):
    from ..prep.sex_chromosomes import haploid_depth_folds, is_haploid_sex_region

    g = data.genes
    # No usable reference means no depth evidence, matching the Julia adapter.
    keep = (g.expected > 0) & (g.weight > 0)
    keep_ix = np.flatnonzero(keep)
    karyotype = getattr(data, "sex_karyotype", None)
    has_hap = False
    is_hap = None
    if int(model.baseline_ploidy) == 2 and len(keep_ix) > 0:
        grid = data.grid
        # Fast-path: skip haploid sex-region checks entirely on all-autosomal inputs,
        # and classify each grid marker at most once rather than per (barcode, gene).
        grid_chroms = grid.chrom
        if any(c in ("chrX", "X", "chrY", "Y") for c in set(grid_chroms)):
            is_hap_marker = np.zeros(len(grid_chroms), dtype=bool)
            g_start = np.asarray(grid.start, dtype=np.float64)
            g_end = np.asarray(grid.end, dtype=np.float64)
            for m_i, c in enumerate(grid_chroms):
                if c in ("chrX", "X", "chrY", "Y"):
                    eff_k = (
                        karyotype
                        if karyotype is not None
                        else ("XY" if c in ("chrY", "Y") else None)
                    )
                    if is_haploid_sex_region(
                        str(c),
                        float(g_start[m_i]),
                        float(g_end[m_i]),
                        eff_k,
                        baseline_ploidy=2,
                    ):
                        is_hap_marker[m_i] = True
            if np.any(is_hap_marker):
                is_hap = is_hap_marker[g.marker[keep_ix]]
                has_hap = bool(np.any(is_hap))

    if outlier_probability:
        # A shared, CN-independent contamination distribution: an outlier
        # may explain the observation without preferring a copy-number state.
        if not 0 < outlier_probability < 1 or outlier_log_likelihood is None:
            raise ValueError(
                "outlier mixture requires a probability and count log likelihoods"
            )
        outlier_all = np.asarray(outlier_log_likelihood)
        if outlier_all.shape != (len(keep_ix),) or np.any(~np.isfinite(outlier_all)):
            raise ValueError("invalid outlier log likelihoods")
    else:
        outlier_all = None

    def _eval_subset(sub_pos, fold_vec):
        folds, inverse = np.unique(fold_vec, return_inverse=True)
        idx = keep_ix[sub_pos]
        out_sub = outlier_all[sub_pos] if outlier_all is not None else None
        vals = np.zeros((*data.shape, len(folds)))
        for j, fold in enumerate(folds):
            rate = g.expected[idx] * fold * np.exp(parameters.mu)
            if model.depth_family == "pln":
                from .depth import poilog_logpmf

                likelihood = poilog_logpmf(
                    g.count[idx],
                    rate,
                    np.sqrt(np.log1p(parameters.alpha)),
                    threads=likelihood_threads,
                )
            else:
                likelihood = nb_logpmf(g.count[idx], rate, parameters.alpha)
            if outlier_probability:
                likelihood = np.logaddexp(
                    np.log1p(-outlier_probability) + likelihood,
                    np.log(outlier_probability) + out_sub,
                )
            np.add.at(
                vals[:, :, j],
                (g.group[idx], g.marker[idx]),
                g.weight[idx] * likelihood,
            )
        return vals[:, :, inverse]

    if not has_hap:
        return np.ascontiguousarray(
            _eval_subset(np.arange(len(keep_ix)), model.depth_folds)
        )
    dip_pos = np.flatnonzero(~is_hap)
    hap_pos = np.flatnonzero(is_hap)
    total = (
        _eval_subset(dip_pos, model.depth_folds)
        if len(dip_pos)
        else np.zeros((*data.shape, len(model.states)))
    )
    hap_folds = haploid_depth_folds(
        model.depth_folds, baseline_ploidy=int(model.baseline_ploidy)
    )
    total += _eval_subset(hap_pos, hap_folds)
    return np.ascontiguousarray(total)


def allele_terms(data, model, parameters):
    """Record × state × orientation log likelihoods, weighted by heterozygosity."""
    a = data.alleles
    fraction = np.array(
        [
            0.5
            if s.label == "bdel"
            else (s.h1 + model.allele_background)
            / (s.h1 + s.h2 + 2 * model.allele_background)
            for s in model.states
        ]
    )
    fraction = np.clip(
        expit(logit(fraction) + parameters.allele_logit_bias), 1e-6, 1 - 1e-6
    )
    aa, bb = (
        fraction * model.allele_concentration,
        (1 - fraction) * model.allele_concentration,
    )
    terms = np.empty((len(a.h1), len(model.states), 2))
    for i, counts in enumerate((a.h1, a.h2)):
        terms[:, :, i] = a.het[:, None] * betabinom.logpmf(
            counts[:, None], (a.h1 + a.h2)[:, None], aa, bb
        )
    return terms


def allele_emissions(data, terms, phase):
    q = np.asarray(phase, dtype=float)
    if (
        q.shape != (len(data.loci),)
        or np.any(~np.isfinite(q))
        or np.any((q < 0) | (q > 1))
    ):
        raise ValueError("phase must cover every prepared SNP locus with a probability")
    a = data.alleles
    values = q[a.locus, None] * terms[:, :, 0] + (1 - q[a.locus, None]) * terms[:, :, 1]
    out = np.zeros((*data.shape, terms.shape[1]))
    np.add.at(out, (a.group, data.loci.marker[a.locus]), values)
    return out


def class_probabilities(probabilities, model=HaplotypeCNModel1()):
    return np.stack(
        [
            probabilities[..., model.state_classes == c].sum(axis=-1)
            for c in range(len(model.class_names))
        ],
        axis=-1,
    )


COPY_NUMBERS = HaplotypeCNModel1().copy_numbers


def copy_number_probabilities(probabilities, model=HaplotypeCNModel1()):
    """Absolute total-CN marginals, with the last axis labelled by model.copy_numbers."""
    return np.stack(
        [
            probabilities[..., [s.total_cn == cn for s in model.states]].sum(axis=-1)
            for cn in model.copy_numbers
        ],
        axis=-1,
    )
