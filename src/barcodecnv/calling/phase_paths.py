"""Owned posterior phase chains on the prepared SNP axis.

NaN rows mark unassessed loci/links. Adjacent discovery windows remain separate
chains; transitions are conditional on the discovery observations and fitted AFs.
"""

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.special import logsumexp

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


@njit(cache=True)
def compress_phase(transitions, active):
    out = np.empty((max(len(active) - 1, 0), 2, 2))
    for j in range(len(active) - 1):
        v = np.full((2, 2), -np.inf)
        v[0, 0] = 0.0
        v[1, 1] = 0.0
        for t in range(active[j], active[j + 1]):
            w = np.empty((2, 2))
            for a in range(2):
                for b in range(2):
                    w[a, b] = np.logaddexp(
                        v[a, 0] + transitions[t, 0, b], v[a, 1] + transitions[t, 1, b]
                    )
            v = w
        out[j] = v
    return out


_PHASE_AF_GRID = np.linspace(0.01, 0.99, 51)
_PHASE_AF_GRID.flags.writeable = False
_PHASE_BALANCED_INDEX = len(_PHASE_AF_GRID) // 2


def _phase_emissions(h1_w, h2_w, het_w, conc, q_grid):
    from scipy.stats import betabinom

    n_w = h1_w + h2_w
    q_arr = np.asarray(q_grid, dtype=np.float64)
    out = np.zeros((*h1_w.shape, len(q_arr), 2), dtype=np.float64)
    nz_l, nz_b = np.nonzero((n_w > 0) & (het_w[:, None] != 0.0))
    if not len(nz_l):
        return out
    h1_nz = h1_w[nz_l, nz_b, None]
    n_nz = n_w[nz_l, nz_b, None]
    w_nz = het_w[nz_l, None]
    a = conc * q_arr[None, :]
    b = conc * (1.0 - q_arr[None, :])
    ll0 = w_nz * betabinom.logpmf(h1_nz, n_nz, a, b)
    out[nz_l, nz_b, :, 0] = ll0
    if np.allclose(q_arr + q_arr[::-1], 1.0, rtol=0.0, atol=1e-14):
        out[nz_l, nz_b, :, 1] = ll0[:, ::-1]
    else:
        h2_nz = h2_w[nz_l, nz_b, None]
        out[nz_l, nz_b, :, 1] = w_nz * betabinom.logpmf(h2_nz, n_nz, a, b)
    return out


def _fit_window_phase_spike(
    e,
    eng,
    q_grid,
    q_logit,
    *,
    prior_sd: float,
    spike_penalty: float,
    max_iterations: int,
    rng,
):
    """Spike-at-0.50 coordinate-ascent phase fit for one window.

    Returns ``(post, idx)`` if at least one barcode moves off ``q = 0.50``
    above ``spike_penalty``, else ``(None, None)``.
    """
    from scipy.special import expit, logit

    _, n_groups, _k, _ = e.shape
    bar = np.arange(n_groups)
    k_bal = _PHASE_BALANCED_INDEX

    # Spike at q = 0.50 (zero penalty) vs slab penalty for moving off balanced.
    penalty = -0.5 * (q_logit / prior_sd) ** 2 - spike_penalty
    penalty[k_bal] = 0.0

    common = e.sum(axis=1)
    scores = np.array(
        [eng.infer(common[:, k], marginals=False) for k in range(k_bal + 1)]
    )
    k0 = int(np.argmax(scores))
    q0 = q_grid[k0]
    starts = [
        np.full(n_groups, k_bal),
        np.full(n_groups, 10),
        np.argmin(
            np.abs(
                q_grid[None, :]
                - expit(logit(q0) + rng.normal(0.0, 0.8, n_groups))[:, None]
            ),
            axis=1,
        ),
    ]
    if k0 != k_bal:
        starts.insert(0, np.full(n_groups, k0))

    best = None
    for start in starts:
        idx = start.copy()
        for _ in range(max_iterations):
            if np.all(idx == k_bal):
                # Symmetric emissions at q = 0.50 carry no phase information.
                post = eng.infer(e[:, bar, idx].sum(axis=1))
                break
            post = eng.infer(e[:, bar, idx].sum(axis=1))
            expected = (
                np.einsum("lbkh,lh->bk", e, post.probabilities) + penalty[None, :]
            )
            new = expected.argmax(axis=1)
            if np.array_equal(idx, new):
                break
            idx = new
        post = eng.infer(e[:, bar, idx].sum(axis=1))
        obj = float(post.log_evidence) + float(penalty[idx].sum())
        if best is None or obj > best[0]:
            best = (obj, post, idx)

    if best is None or np.all(best[2] == k_bal):
        return None, None
    return best[1], best[2]


def _cv_heldout_phase_passes(
    post_train, idx_train, e_test, tr_w, init_phase, *, min_cv_gain: float
) -> bool:
    """Out-of-sample CV check for a learned window phase chain.

    Requires the learned ``(phase_chain, allele_freqs)`` from the training half
    to beat the balanced diploid null (``q = 0.50``) by at least ``min_cv_gain``
    nats on the held-out half, and never perform worse than the unbiased
    Beagle + read-backed phase transition prior at the same ``allele_freqs``.
    """
    from .hmm import HMMEngine

    n_groups = e_test.shape[1]
    bar = np.arange(n_groups)
    em_test = e_test[:, bar, idx_train].sum(axis=1)
    q_tr, log_tr = post_train.markov_parameters()
    ll_learned = float(HMMEngine(log_tr, q_tr[0]).infer(em_test, marginals=False))
    ll_null = float(e_test[:, :, _PHASE_BALANCED_INDEX, 0].sum())
    if (ll_learned - ll_null) < min_cv_gain:
        return False
    ll_prior = float(HMMEngine(tr_w, init_phase).infer(em_test, marginals=False))
    return (ll_learned - ll_prior) >= 0.0


def _split_molecules_half(h1_w, h2_w, rng):
    """Partition observed (h1, h2) molecules into two disjoint 50/50 halves."""
    h1_int = np.rint(h1_w).astype(np.int64)
    h2_int = np.rint(h2_w).astype(np.int64)
    tot = h1_int + h2_int
    n_a = tot // 2 + rng.binomial(1, 0.5, size=tot.shape) * (tot % 2)
    h1_a = np.zeros_like(h1_int)
    pos = tot > 0
    if np.any(pos):
        h1_a[pos] = rng.hypergeometric(h1_int[pos], h2_int[pos], n_a[pos])
    h2_a = n_a - h1_a
    h1_b = h1_int - h1_a
    h2_b = h2_int - h2_a
    return (
        h1_a.astype(np.float64),
        h2_a.astype(np.float64),
        h1_b.astype(np.float64),
        h2_b.astype(np.float64),
    )


def _arm_aligned_windows(p_c, chrom, *, window_bp: int, cent_map: dict):
    """Yield index slices for centromere-aligned 5 Mb windows on one chromosome."""
    if not len(p_c):
        return
    end_max = int(p_c[-1])
    if chrom in cent_map:
        c_lo, c_hi = cent_map[chrom]
        arms = [(0, min(c_lo, end_max + 1)), (c_hi, end_max + 1)]
    else:
        arms = [(0, end_max + 1)]
    for arm_lo, arm_hi in arms:
        if arm_lo >= arm_hi:
            continue
        w_start = arm_lo
        while w_start < arm_hi:
            w_end = min(w_start + window_bp, arm_hi)
            mask = (p_c >= w_start) & (p_c < w_end)
            if np.any(mask):
                yield np.flatnonzero(mask)
            w_start = w_end


def infer_shared_phase_paths(
    prepared,
    model,
    *,
    window_bp: int = 5_000_000,
    prior_sd: float = 1.5,
    spike_penalty: float = 3.5,
    min_cv_gain: float = 3.0,
    max_iterations: int = 60,
    seed: int = 41001,
    return_stats: bool = False,
):
    """Reference-free allele-only cohort shared-phase HMM on arm-aligned 5 Mb windows.

    Uses a spike-at-0.50 prior on per-barcode allele frequencies and gates each
    window with a 50/50 molecule-split cross-validation Bayes factor against
    the unbiased Beagle + read-backed phase transition prior. Windows that do
    not replicate out-of-sample (balanced diploid regions) are omitted (left as
    ``NaN`` so downstream inference retains the unbiased prior transitions).
    """
    from scipy.special import logit

    from ..io.loading import chromosome as normalize_chromosome
    from .genome_partitions import HG38_CENTROMERES
    from .hmm import HMMEngine

    bundle = prepared.bundle
    data = bundle.prepared()
    n_loci = len(data.loci.marker)
    n_groups = len(data.group_ids)
    empty_stats = dict(
        windows_total=0,
        windows_kept=0,
        loci_covered=0,
        loci_total=int(n_loci),
    )
    if n_loci < 3 or n_groups == 0 or len(data.alleles.locus) == 0:
        return (None, empty_stats) if return_stats else None

    h1 = np.zeros((n_loci, n_groups), dtype=np.float64)
    h2 = np.zeros((n_loci, n_groups), dtype=np.float64)
    a = data.alleles
    np.add.at(h1, (a.locus, a.group), a.h1)
    np.add.at(h2, (a.locus, a.group), a.h2)
    if float((h1 + h2).sum()) <= 0:
        return (None, empty_stats) if return_stats else None

    from ..prep.sex_chromosomes import mask_sex_nonpar_het

    het = mask_sex_nonpar_het(bundle.het, data.grid.chrom, data.loci)
    full_tr = model.phase_transitions(data)
    chroms = np.asarray(data.grid.chrom)[data.loci.marker]
    pos = np.asarray(data.loci.position)
    conc = float(model.allele_concentration)
    q_grid = _PHASE_AF_GRID
    q_logit = logit(q_grid)
    init_phase = np.log(np.array([0.5, 0.5]))
    cent_map = {normalize_chromosome(c): (lo, hi) for c, lo, hi in HG38_CENTROMERES}
    rng = np.random.default_rng(seed)

    blocks = []
    windows_total = 0
    for chrom in dict.fromkeys(chroms):
        c_ix = np.flatnonzero(chroms == chrom)
        if len(c_ix) < 3:
            continue
        p_c = pos[c_ix]
        norm_chrom = normalize_chromosome(chrom)
        for local_ix in _arm_aligned_windows(
            p_c, norm_chrom, window_bp=window_bp, cent_map=cent_map
        ):
            ix = c_ix[local_ix]
            if len(ix) < 3:
                continue
            h1_w = h1[ix]
            h2_w = h2[ix]
            if float((h1_w + h2_w).sum()) <= 0:
                continue
            het_w = het[ix]
            if float(het_w.sum()) <= 0:
                continue
            windows_total += 1
            tr_w = full_tr[ix[:-1]]
            eng = HMMEngine(tr_w, init_phase)

            # Fast pre-check on full window under spike-at-0.50 prior.
            e_full = _phase_emissions(h1_w, h2_w, het_w, conc, q_grid)
            post_full, _ = _fit_window_phase_spike(
                e_full,
                eng,
                q_grid,
                q_logit,
                prior_sd=prior_sd,
                spike_penalty=spike_penalty,
                max_iterations=max_iterations,
                rng=rng,
            )
            if post_full is None:
                continue

            # 50/50 molecule-split cross-validation gate against prior transitions.
            if min_cv_gain > 0:
                h1_a, h2_a, h1_b, h2_b = _split_molecules_half(h1_w, h2_w, rng)
                if float((h1_a + h2_a).sum()) <= 0 or float((h1_b + h2_b).sum()) <= 0:
                    continue
                e_a = _phase_emissions(h1_a, h2_a, het_w, conc, q_grid)
                e_b = _phase_emissions(h1_b, h2_b, het_w, conc, q_grid)
                post_a, idx_a = _fit_window_phase_spike(
                    e_a,
                    eng,
                    q_grid,
                    q_logit,
                    prior_sd=prior_sd,
                    spike_penalty=spike_penalty,
                    max_iterations=max_iterations,
                    rng=rng,
                )
                if post_a is None:
                    continue
                if not _cv_heldout_phase_passes(
                    post_a, idx_a, e_b, tr_w, init_phase, min_cv_gain=min_cv_gain
                ):
                    continue
                post_b, idx_b = _fit_window_phase_spike(
                    e_b,
                    eng,
                    q_grid,
                    q_logit,
                    prior_sd=prior_sd,
                    spike_penalty=spike_penalty,
                    max_iterations=max_iterations,
                    rng=rng,
                )
                if post_b is None:
                    continue
                if not _cv_heldout_phase_passes(
                    post_b, idx_b, e_a, tr_w, init_phase, min_cv_gain=min_cv_gain
                ):
                    continue

            blocks.append((ix, post_full))

    if not blocks:
        stats = dict(
            windows_total=int(windows_total),
            windows_kept=0,
            loci_covered=0,
            loci_total=int(n_loci),
        )
        return (None, stats) if return_stats else None

    result = PhasePathPosterior.from_blocks(n_loci, blocks)
    covered = int(np.isfinite(result.probabilities).sum())
    stats = dict(
        windows_total=int(windows_total),
        windows_kept=int(len(blocks)),
        loci_covered=covered,
        loci_total=int(n_loci),
    )
    return (result, stats) if return_stats else result
