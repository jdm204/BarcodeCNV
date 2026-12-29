"""Evaluate joint RNA and allele evidence on fixed and refined offset grids."""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import expit, logit, logsumexp
from scipy.stats import betabinom

from . import quadrature_rules
from .segment_evidence_kernels import eval_spline_rna_on_nodes, slice_rna_spline


def rna_grid(
    folds, ploidy, candidates, offsets, drift, *, exact, haploid_folds, offset_bound
):
    """Cover all log dosages at every candidate ploidy and nuisance offset."""
    ploidy = float(ploidy)
    shifts = [float(np.log(ploidy / float(p))) for p in (candidates or (ploidy,))]
    if haploid_folds is not None:
        folds = np.concatenate((folds, haploid_folds))
    if exact:
        return np.unique(np.concatenate([folds + shift for shift in shifts]))
    if offset_bound is None:
        left, right = float(offsets.min()), float(offsets.max())
    else:
        left, right = -float(offset_bound), float(offset_bound)
    lo = float(folds.min() + min(shifts) + left + drift.min() - 0.1)
    hi = float(folds.max() + max(shifts) + right + drift.max() + 0.1)
    return np.linspace(lo, hi, 2 * max(11, int(np.ceil((hi - lo) / 0.18))) + 1)


def marginalize_orientations(scores, groups, prior):
    """Condition the orientation prior on each unordered state.

    The last axis indexes oriented states. Leading dimensions can include
    leave-one-unit-out replicates as well as barcodes.
    """
    result = np.empty((*scores.shape[:-1], len(groups)))
    for i, ids in enumerate(groups):
        weights = prior[ids]
        mass = weights.sum()
        weights = weights / mass if mass else np.ones(len(ids)) / len(ids)
        with np.errstate(divide="ignore"):
            result[..., i] = logsumexp(scores[..., ids] + np.log(weights), axis=-1)
    return result


def minimum_omission_support(scores, active, groups, baseline):
    """Weakest pooled log-BF after omitting each observed allele unit in turn.

    No independent corroboration remains when at most one unit is active.
    """
    result = np.zeros((len(groups), scores.shape[-1]))
    for i, members in enumerate(groups):
        if not len(members):
            continue
        units = np.flatnonzero(active[members].any(axis=0))
        if len(units) > 1:
            pooled = scores[members][:, units, :].sum(axis=0)
            result[i] = (pooled - pooled[:, baseline : baseline + 1]).min(axis=0)
    return result


def ase_terms(h1, h2, het, p_grid, concentration, allele_logit_bias):
    frac = np.clip(expit(logit(p_grid) + allele_logit_bias), 1e-6, 1.0 - 1e-6)
    aa = frac * concentration
    bb = (1.0 - frac) * concentration
    tot = h1 + h2
    terms = np.empty((len(tot), len(p_grid), 2), dtype=np.float64)
    terms[:, :, 0] = het[:, None] * betabinom.logpmf(h1[:, None], tot[:, None], aa, bb)
    terms[:, :, 1] = het[:, None] * betabinom.logpmf(h2[:, None], tot[:, None], aa, bb)
    return terms


@dataclass(frozen=True)
class Dosage:
    """Distinct RNA folds and their expansion back to CN states."""

    log_folds: np.ndarray
    inverse: np.ndarray
    zero_cn: np.ndarray | None


@dataclass(frozen=True)
class SegmentGrid:
    """Evaluate arrays in offset, barcode, segment, state order."""

    alleles: np.ndarray
    dosage: Dosage
    haploid: Dosage | None
    haploid_mask: np.ndarray | None
    ploidy_ratio: float
    xi: np.ndarray
    exact: np.ndarray | None
    spline: CubicSpline | None
    drift: np.ndarray
    drift_log_weights: np.ndarray
    offsets: np.ndarray
    ref_sd: float
    ref_bound: float | None
    ref_nodes: int
    threads: int = 1

    @property
    def selective(self):
        return (
            self.exact is None
            and self.spline is not None
            and self.ref_sd > 0
            and self.ref_bound is not None
            and self.ref_nodes > 1
            and self.alleles.shape[1] > 0
            and quadrature_rules.fine_reference_node_count(
                self.ref_nodes, self.ref_bound
            )
            > self.ref_nodes
        )

    def drift_weights(self, segments):
        w = self.drift_log_weights
        return w if w.ndim == 1 else w[:, segments]

    def _rna(self, nodes, dosage, segments):
        shift = float(np.log(self.ploidy_ratio))
        if self.exact is not None:
            if len(nodes) != 1 or nodes[0] != 0:
                raise ValueError("exact RNA requires a single zero reference offset")
            # Exact RNA has a single reference node. Resolve nearest folds, ties upward.
            targets = dosage.log_folds + shift
            idx = np.clip(np.searchsorted(self.xi, targets), 0, len(self.xi) - 1)
            prev = np.maximum(idx - 1, 0)
            idx = np.where(
                np.abs(self.xi[prev] - targets) < np.abs(self.xi[idx] - targets),
                prev,
                idx,
            )
            return self.exact[:, segments][:, :, idx][None, ...]
        spline = slice_rna_spline(self.spline, segments)
        return eval_spline_rna_on_nodes(
            spline,
            nodes,
            dosage.log_folds,
            shift,
            self.drift,
            self.drift_weights(segments),
            self.xi[0],
            self.xi[-1],
            self.alleles.shape[0],
            self.alleles[:, segments].shape[1],
            zero_cn_mask=dosage.zero_cn,
            threads=self.threads,
        )

    def evaluate(self, nodes, start=0, stop=None):
        segments = slice(start, stop)
        rna = self._rna(nodes, self.dosage, segments)
        raw = rna[..., self.dosage.inverse] + self.alleles[None, :, segments, :]
        if self.haploid is not None and self.haploid_mask is not None:
            local = np.flatnonzero(self.haploid_mask[segments])
            if len(local):
                hap = self._rna(nodes, self.haploid, start + local)
                raw[:, :, local, :] = (
                    hap[..., self.haploid.inverse]
                    + self.alleles[None, :, start + local, :]
                )
        return raw

    def fine_chunks(self, chunk_size=16):
        if not self.selective:
            return
        nodes, weights = quadrature_rules.uniform_reference_grid(
            self.ref_sd,
            float(self.ref_bound),
            quadrature_rules.fine_reference_node_count(self.ref_nodes, self.ref_bound),
        )
        n = self.alleles.shape[1]
        for start in range(0, n, int(chunk_size)):
            stop = min(n, start + int(chunk_size))
            yield start, stop, self.evaluate(nodes, start, stop), nodes, weights

    def refine(self, state_prior):
        """Marginalize each barcode before compressing the cohort grid."""
        shape = (self.ref_nodes, self.alleles.shape[1])
        raw = np.empty((self.ref_nodes, *self.alleles.shape))
        weights = np.empty(shape)
        nodes = np.empty(shape)
        marginal = np.empty(self.alleles.shape)
        for start, stop, values, mu, lw in self.fine_chunks():
            ix = slice(start, stop)
            m = logsumexp(values + lw[:, None, None, None], axis=0)
            marginal[:, ix] = m - m.max(axis=-1, keepdims=True)
            raw[:, :, ix], weights[:, ix], nodes[:, ix] = (
                quadrature_rules.select_segment_reference_nodes(
                    values,
                    mu,
                    lw,
                    self.ref_sd,
                    float(self.ref_bound),
                    state_prior,
                    self.ref_nodes,
                )
            )
        return raw, weights, nodes, marginal

    @staticmethod
    def normalize(raw):
        shift = raw.max(axis=(0, 3), keepdims=True)
        return raw - shift, shift.squeeze(axis=(0, 3))
