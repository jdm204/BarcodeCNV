"""Experimental clone CN × phase chain on a fixed, masked genomic axis."""

import time

import numpy as np
from numba import njit

from .joint_forward import log_evidence


def interval_mask(length, intervals):
    mask = np.zeros(length, dtype=bool)
    for a, z in intervals:
        if not 0 <= a < z <= length:
            raise ValueError("invalid interval")
        mask[a:z] = True
    return mask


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


class AxisScore:
    def __init__(
        self,
        emissions,
        chromosomes,
        positions,
        phase,
        phase_initial,
        prior,
        length_bp,
        mask=None,
    ):
        raw = np.asarray(emissions, float)
        ch = np.asarray(chromosomes)
        pos = np.asarray(positions, float)
        phase = np.asarray(phase, float)
        pi = np.asarray(phase_initial, float)
        prior = np.asarray(prior, float)
        if raw.ndim != 4 or raw.shape[-1] != 2:
            raise ValueError("expected barcode × marker × CN × phase")
        b, n, k, _ = raw.shape
        if (
            n == 0
            or pos.shape != (n,)
            or ch.shape != (n,)
            or phase.shape != (n - 1, 2, 2)
            or pi.shape != (n, 2)
            or prior.shape != (k,)
        ):
            raise ValueError("inconsistent axes")
        if not np.isfinite(length_bp) or length_bp <= 0:
            raise ValueError("invalid length")
        if not np.isfinite(pos).all() or np.any(np.diff(pos)[ch[1:] == ch[:-1]] < 0):
            raise ValueError("invalid positions")
        if np.any(prior <= 0) or not np.isclose(prior.sum(), 1):
            raise ValueError("invalid prior")
        if not np.allclose(
            np.logaddexp.reduce(phase, axis=2), 0, atol=1e-8
        ) or not np.allclose(np.logaddexp.reduce(pi, axis=1), 0, atol=1e-8):
            raise ValueError("phase kernels must be normalised")
        if not np.isfinite(raw).all():
            raise ValueError("requires finite emissions")
        mask = np.ones(n, bool) if mask is None else np.asarray(mask, bool)
        if mask.shape != (n,):
            raise ValueError("invalid mask")
        # Per-barcode constants cancel between partitions; drop only exact neutral sites.
        normal = raw - raw.max(axis=(2, 3), keepdims=True)
        active = np.flatnonzero(mask & np.any(normal != 0, axis=(0, 2, 3)))
        self.emissions = np.ascontiguousarray(normal[:, active])
        self.active = active
        self.log_prior = np.log(prior)
        self.phase = compress_phase(phase, active)
        self.phase_initial = pi[active[0]] if len(active) else np.log([0.5, 0.5])
        distance = np.diff(pos[active])
        distance[ch[active][1:] != ch[active][:-1]] = np.inf
        self.stay = -distance / length_bp
        with np.errstate(divide="ignore"):
            self.reset = np.log(-np.expm1(self.stay))
        self.evaluations = 0
        self.elapsed = 0.0

    def score_members(self, members):
        if not len(self.active):
            return 0.0
        start = time.monotonic()
        emission = np.zeros_like(self.emissions[0])
        for member in members:
            emission += self.emissions[member]
        value = float(
            log_evidence(
                emission,
                self.stay,
                self.reset,
                self.phase,
                self.log_prior,
                self.phase_initial,
            )
        )
        self.evaluations += 1
        self.elapsed += time.monotonic() - start
        return value
