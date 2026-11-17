"""Experimental shared gene effects for conditional, reciprocal local contrasts.

The same gene effect is integrated under the merged and separated hypotheses.
Cell halves validate a fixed proposed membership and span; discovery and
calibration remain full-data estimates. These scores are not calibrated tests.
Strong reciprocal proposals with inconsistent extents are also checked on
their intersection, chosen using both halves. Original proposals remain in
the diagnostics; a common span must independently pass every score check.
"""

import itertools
import logging
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.special import logsumexp

from .depth import poilog_logpmf

LOG = logging.getLogger("barcodecnv")


def bipartitions(members, maximum=12):
    members = tuple(sorted(map(int, members)))
    if len(members) < 2:
        return
    if len(members) > maximum:
        # Bounded fallback; the caller records this restriction.
        for member in members:
            yield (member,), tuple(v for v in members if v != member)
        return
    for count in range(len(members) - 1):
        for rest in itertools.combinations(members[1:], count):
            left = (members[0],) + rest
            yield left, tuple(v for v in members if v not in left)


def _supported(row, threshold):
    """Score checks shared by qualification and common-span eligibility."""
    return (
        (row["train_score"] > threshold)
        & (row["test_score"] > threshold)
        & (row["after3"] > threshold)
        & (row["after2"] >= 0)
        & (row["direction"] != 0)
        & (row["direction"] == row["test_direction"])
    )


def qualify(table, threshold, overlap):
    if table.empty:
        return []
    good = table[_supported(table, threshold)]
    accepted = []
    for r in good.itertuples():
        other = good[
            (good.train_half != r.train_half)
            & (good.comparison == r.comparison)
            & (good.candidate == r.candidate)
            & (good.left == r.left)
            & (good.right == r.right)
            & (good.direction == r.direction)
        ]
        if "span_source" in table:
            # A reconciled span needs its own reciprocal validation, not a
            # successful row measured over an original, different extent.
            other = other[other.span_source == r.span_source]
        for o in other.itertuples():
            intersection = max(0, min(r.end, o.end) - max(r.start, o.start))
            union = max(r.end, o.end) - min(r.start, o.start)
            if union > 0 and intersection / union >= overlap:
                accepted.append(r.Index)
                break
    return accepted


class SharedGeneEvidence:
    def __init__(self, calls, options):
        self.options = options
        self.calls = calls
        b = calls.discovery.prepared.bundle
        self.bundle = b
        self.folds, inverse = np.unique(calls.model.depth_folds, return_inverse=True)
        self.prior = np.bincount(inverse, weights=calls.model.initial)
        self.cn = np.array(
            [
                calls.model.states[np.flatnonzero(inverse == i)[0]].total_cn
                for i in range(len(self.folds))
            ]
        )
        self.k = len(self.folds)
        self.pairprior = np.log(np.outer(self.prior, self.prior)).ravel()
        self.position = (
            b.grid.start[b.gene_markers].astype(float) + b.grid.end[b.gene_markers]
        ) / 2
        n = int(np.ceil(7 * options.shared_gene_sd / options.integration_step))
        self.q = np.arange(-n, n + 1) * options.integration_step
        self.lw = -0.5 * (self.q / options.shared_gene_sd) ** 2
        self.lw -= logsumexp(self.lw)
        rng = np.random.default_rng(options.local_seed)
        self.halves = [[], []]
        self.eligible = []
        for j in range(len(b.barcodes)):
            ids = np.flatnonzero(b.membership == j)
            if len(ids) < 2:
                continue
            self.eligible.append(j)
            ids = rng.permutation(ids)
            self.halves[0].extend(ids[: len(ids) // 2])
            self.halves[1].extend(ids[len(ids) // 2 :])
        self.prepared = []
        for ids in self.halves:
            weights = np.zeros(len(b.cell_ids))
            weights[ids] = 1
            pool = csr_matrix(
                (weights, (np.arange(len(weights)), b.membership)),
                shape=(len(weights), len(b.barcodes)),
            )
            count = (b.expression @ pool).toarray()
            exposure = np.asarray(b.libraries @ pool).ravel()
            expected = b.reference_fractions[:, None] * exposure
            self.prepared.append((count, expected))

    def score(self, emission, positions, split=False):
        prior = np.outer(self.prior, self.prior).ravel() if split else self.prior
        f = np.log(prior) + emission[0]
        v = f.copy()
        back = []
        for i, distance in enumerate(np.diff(positions), 1):
            stay = np.exp(-distance / self.options.continuity_bp)
            transition = stay * np.eye(self.k) + (1 - stay) * self.prior[None, :]
            if split:
                transition = np.kron(transition, transition)
            with np.errstate(divide="ignore"):
                transition = np.log(transition)
            f = logsumexp(f[:, None] + transition, axis=0) + emission[i]
            z = v[:, None] + transition
            back.append(z.argmax(0))
            v = z.max(0) + emission[i]
        path = np.empty(len(positions), int)
        path[-1] = v.argmax()
        for i in range(len(positions) - 1, 0, -1):
            path[i - 1] = back[i - 1][path[i]]
        return float(logsumexp(f)), path

    def terms(self, indices, half):
        count, expected = (v[indices] for v in self.prepared[half])
        out = poilog_logpmf(
            count,
            expected,
            self.options.local_outlier_log_sd,
            threads=self.options.threads,
        )
        result = np.empty(
            (len(indices), len(self.bundle.barcodes), self.k, len(self.q))
        )
        sigma = np.sqrt(np.log1p(self.calls.parameters.alpha))
        p = self.options.local_outlier_probability
        for a in range(0, len(indices), 48):
            z = min(a + 48, len(indices))
            rate = (
                expected[a:z, :, None, None]
                * self.folds[None, None, :, None]
                * np.exp(self.calls.parameters.mu + self.q[None, None, None, :])
            )
            ll = poilog_logpmf(
                count[a:z, :, None, None], rate, sigma, threads=self.options.threads
            )
            result[a:z] = np.logaddexp(
                np.log1p(-p) + ll, np.log(p) + out[a:z, :, None, None]
            )
        return result

    def assemble(self, terms, left, right):
        """Integrate shared effects without a genes × k × k × q temporary.

        Factor the quadrature into row-scaled inner products. Negligible
        overlap falls back to log space, including impossible state pairs.
        Chunking bounds temporary memory independently of interval length.
        """
        k = terms.shape[2]
        merged = np.empty((len(terms), k))
        split = np.empty((len(terms), k * k))
        diagonal = np.arange(k)
        for start in range(0, len(terms), 32):
            end = min(start + 32, len(terms))
            chunk = terms[start:end]
            lhs = chunk[:, list(left)].sum(1)
            rhs = chunk[:, list(right)].sum(1)
            merged[start:end] = logsumexp(lhs + rhs + self.lw, axis=-1)
            aa, bb = lhs + self.lw / 2, rhs + self.lw / 2
            la, lb = aa.max(-1), bb.max(-1)
            with np.errstate(invalid="ignore", divide="ignore"):
                integral = np.einsum(
                    "gkq,glq->gkl",
                    np.exp(aa - la[:, :, None]),
                    np.exp(bb - lb[:, :, None]),
                    optimize=True,
                )
                value = np.log(integral) + la[:, :, None] + lb[:, None, :]
            fallback = (integral < 1e-200) | ~np.isfinite(integral)
            if fallback.any():
                gi, ki, li = np.nonzero(fallback)
                value[gi, ki, li] = logsumexp(
                    lhs[gi, ki] + rhs[gi, li] + self.lw, axis=-1
                )
            # Preserve exact equality so zero-effect genes retain their stable
            # influential-gene tie order in the downstream robustness checks.
            value[:, diagonal, diagonal] = merged[start:end]
            split[start:end] = value.reshape(end - start, -1)
        return merged, split

    def contrast(self, m, s, positions):
        mz, mp = self.score(m, positions)
        sz, sp = self.score(s, positions, True)
        state = int((s.sum(0) + self.pairprior).argmax())
        direction = int(np.sign(self.cn[state // self.k] - self.cn[state % self.k]))
        return sz - mz, mp, sp, direction

    def _validate_span(self, emissions, positions, names, train, training=None):
        """Validate one fixed span; rank influential genes in training only."""
        m, s = emissions[train]
        if training is None:
            training = self.contrast(m, s, positions)
        value, mp, sp, direction = training
        order = np.argsort(
            -(s[np.arange(len(s)), sp] - m[np.arange(len(m)), mp]),
            kind="stable",
        )[:3]
        mt, st = emissions[1 - train]
        test, _, _, test_direction = self.contrast(mt, st, positions)
        row = dict(
            start=float(positions[0]),
            end=float(positions[-1]),
            genes=len(positions),
            train_score=value,
            test_score=test,
            direction=direction,
            test_direction=test_direction,
            top_genes=names[order].tolist(),
        )
        for n in [1, 2, 3]:
            mm, ss = mt.copy(), st.copy()
            mm[order[:n]] = 0
            ss[order[:n]] = 0
            row[f"after{n}"] = (
                self.score(ss, positions, True)[0] - self.score(mm, positions)[0]
            )
        return row

    def screen(self, intervals, comparisons):
        """comparisons maps a stable ID to explicit candidate bipartitions."""
        rows = []
        b = self.bundle
        for rid, (a, z) in enumerate(intervals):
            ix = np.flatnonzero(
                (b.gene_markers >= a)
                & (b.gene_markers < z)
                & (b.reference_fractions > 0)
            )
            ix = ix[np.argsort(self.position[ix], kind="stable")]
            if not len(ix):
                continue
            pos = self.position[ix]
            names = np.asarray(b.gene_ids)[ix]
            vs = [self.terms(ix, half) for half in [0, 1]]
            bins = np.floor(pos / self.options.proposal_window_bp).astype(int)
            tiles = [
                (
                    int(np.flatnonzero(bins == v)[0]),
                    int(np.flatnonzero(bins == v)[-1] + 1),
                )
                for v in dict.fromkeys(bins)
            ]

            # Integration is independent for each gene. Reuse its result across
            # tiles, the full interval, joined spans and held-out diagnostics.
            # Keep only a few winning proposals, not every tested bipartition.
            @lru_cache(maxsize=16)
            def assembled(half, left, right, terms=vs):
                return self.assemble(terms[half], left, right)

            proposed = {}
            for train in [0, 1]:
                for key, pairs in comparisons.items():
                    proposals, training_windows = [], []
                    windows = tiles + [(0, len(pos))]
                    winners = [None] * len(windows)
                    for left, right in pairs:
                        merged, split = assembled(train, tuple(left), tuple(right))
                        for w, (lo, hi) in enumerate(windows):
                            m, s = merged[lo:hi], split[lo:hi]
                            value = float(
                                logsumexp(s.sum(0) + self.pairprior)
                                - logsumexp(m.sum(0) + np.log(self.prior))
                            )
                            if winners[w] is None or value > winners[w][0]:
                                winners[w] = (value, left, right)
                    for (lo, hi), best in zip(windows, winners):
                        if best is None:
                            continue
                        value, left, right = best
                        if value > 0:
                            proposals.append((lo, hi, left, right))
                        if (lo, hi) in tiles:
                            training_windows.append((lo, hi, left, right, value))
                    runs = []
                    for lo, hi, left, right, value in training_windows:
                        if value <= 0:
                            continue
                        if runs and runs[-1][1] == lo and runs[-1][2:] == (left, right):
                            runs[-1] = (runs[-1][0], hi, left, right)
                        else:
                            runs.append((lo, hi, left, right))
                    proposals += runs
                    best = {}
                    for lo, hi, left, right in dict.fromkeys(proposals):
                        m, s = (
                            v[lo:hi]
                            for v in assembled(train, tuple(left), tuple(right))
                        )
                        value, mp, sp, direction = self.contrast(m, s, pos[lo:hi])
                        pair = (left, right)
                        if pair not in best or value > best[pair][0]:
                            best[pair] = (value, lo, hi, mp, sp, direction)
                    for (left, right), (
                        value,
                        lo,
                        hi,
                        mp,
                        sp,
                        direction,
                    ) in best.items():
                        if value <= 0:
                            continue
                        emissions = [
                            tuple(
                                v[lo:hi]
                                for v in assembled(h, tuple(left), tuple(right))
                            )
                            for h in (0, 1)
                        ]
                        row = dict(
                            candidate=rid,
                            comparison=key,
                            train_half=train,
                            chromosome=str(b.grid.chrom[a]),
                            left=left,
                            right=right,
                            span_source="proposal",
                            proposed_start=float(pos[lo]),
                            proposed_end=float(pos[hi - 1]),
                            **self._validate_span(
                                emissions,
                                pos[lo:hi],
                                names[lo:hi],
                                train,
                                (value, mp, sp, direction),
                            ),
                        )
                        rows.append(row)
                        proposed.setdefault((key, tuple(left), tuple(right)), {})[
                            train
                        ] = (lo, hi, row)
            for (_, left, right), halves in proposed.items():
                if len(halves) != 2:
                    continue
                lo0, hi0, r0 = halves[0]
                lo1, hi1, r1 = halves[1]
                # Only extent disagreement can trigger this fallback. Do not
                # rescue weak, non-robust or direction-inconsistent proposals
                # by searching for a smaller, more favourable span.
                if not (
                    _supported(r0, self.options.local_threshold)
                    and _supported(r1, self.options.local_threshold)
                    and r0["direction"] == r1["direction"]
                ):
                    continue
                lo, hi = max(lo0, lo1), min(hi0, hi1)
                if hi <= lo or pos[hi - 1] <= pos[lo]:
                    continue
                union = max(r0["end"], r1["end"]) - min(r0["start"], r1["start"])
                if (pos[hi - 1] - pos[lo]) / union >= self.options.local_overlap:
                    continue
                emissions = [
                    tuple(v[lo:hi] for v in assembled(h, left, right)) for h in (0, 1)
                ]
                for train in (0, 1):
                    rows.append(
                        dict(
                            halves[train][2],
                            span_source="intersection",
                            **self._validate_span(
                                emissions, pos[lo:hi], names[lo:hi], train
                            ),
                        )
                    )
            assembled.cache_clear()
            LOG.info(
                "Local contrast screen: candidate %s/%s, %s proposals",
                rid + 1,
                len(intervals),
                len(rows),
            )
        return pd.DataFrame(rows)
