"""Experimental one-step refinement of a fitted dual tree."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np

from ..core.numerics import phase_splits as kernel
from ..core.numerics.shared_phase import PhaseTree
from . import clone_tree as ct
from .shared_phase import _score_segment


def _weights(e, r):
    return e.mu_log_w[:, r] if e.mu_log_w.ndim == 2 else e.mu_log_w


def _proposal(e, members, prior, pool):
    """Propose the best local two-node alternative to one unsplit clone."""
    c = e.channels
    balanced = c.state_groups[c.state_labels.index("1+1")][0]
    loh = c.state_groups[c.state_labels.index("2+0")][0]
    lookup = np.full(e.ll_grid.shape[1], -1)
    lookup[members] = np.arange(len(members))

    def scan(record):
        b = lookup[record.barcode]
        live = b >= 0
        if not live.any():
            return []
        em, odds = kernel.balanced_background(record, balanced)
        d = np.zeros((len(members), len(record.transitions), 2))
        d[b[live], record.locus[live]] = em[live, loh]
        out = []
        for start in (False, True):
            side = kernel.carrier_sweep(
                d, record.transitions, record.starts, record.ends, odds, start
            )
            side ^= side[0]
            if side.any():
                out.append(tuple(np.flatnonzero(side)))
        return out

    candidates = sorted({v for row in pool.map(scan, c.phase_records) for v in row})
    if not candidates:
        return None
    sides = np.full((len(candidates), len(lookup)), -1, np.int8)
    sides[:, members] = 0
    for i, key in enumerate(candidates):
        sides[i, members[list(key)]] = 1
    model = PhaseTree.build(e.state_prior, c.state_groups, [], np.empty(0), 0)
    pairs = kernel.oriented_pairs(model)

    def score(r):
        record = c.phase_records[r]
        em, odds = kernel.balanced_background(record, balanced)
        rna = e.ll_grid[:, members, r] - c.grid.alleles[members, r]
        matrix = rna.transpose(1, 0, 2).reshape(len(members), -1)
        right = (sides[:, members] @ matrix).reshape(len(sides), len(rna), -1)
        both = np.stack([rna.sum(1) - right, right], axis=1)
        return kernel.local_reset(
            sides,
            both,
            _weights(e, r),
            model.log_prior,
            model.mapping,
            pairs,
            record.transitions,
            record.starts,
            record.ends,
            odds,
            record.barcode,
            record.locus,
            em,
        )

    ratios = np.stack(list(pool.map(score, range(len(c.phase_records)))))
    gain = kernel.integrated_reset(ratios, prior) + kernel.split_prior(
        len(members), (sides == 1).sum(1), prior
    )
    best = gain.argmax()
    return np.flatnonzero(sides[best] == 1) if gain[best] > 0 else None


def _compare(e, fit, options, home, members, pool):
    """Attach an observed leaf without altering the old tree or its rates."""
    k = fit["k"]
    parent, child, root = fit["bp"][:3] if k > 1 else ([], [], 0)
    edges = np.column_stack((parent, child)).astype(int)
    # Insert before latent nodes. Process the new leaf before its parent.
    edges += edges >= k
    model = PhaseTree.build(
        e.state_prior,
        e.channels.state_groups,
        np.vstack(([home, k], edges)),
        np.r_[0.5, fit["eps"] if k > 1 else []],
        root + int(root >= k),
    )
    z = fit["z"].copy()
    z[members] = k

    def score(r):
        # A whole proposed side travels together as one pooled barcode.
        # Keep the original per-unit outlier likelihood across all members.
        rec = e.channels.phase_records[r]
        sums = rec.pooled(z)
        i, locus = np.nonzero(np.any(sums != 0, axis=(2, 3)))
        rec = replace(rec, barcode=i, locus=locus, emissions=sums[i, locus])
        grid = np.stack([e.ll_grid[:, z == u, r].sum(1) for u in range(k + 1)], 1)
        af = np.stack([e.channels.grid.alleles[z == u, r].sum(0) for u in range(k + 1)])
        return _score_segment(
            model,
            rec,
            np.arange(k + 1),
            k + 1,
            grid,
            af,
            _weights(e, r),
            np.random.SeedSequence([options.seed, r]),
            placements=True,
        )

    results = list(pool.map(score, range(len(e.channels.phase_records))))
    return kernel.branch_gains(results, np.bincount(z), home, options.prior)


def refine_partition(evidence, fit, options):
    """Check one proposal per group and add at most one branch per fit."""
    c = evidence.channels
    if not c.phase_records or not {"1+1", "2+0"}.issubset(c.state_labels):
        return fit
    z = fit["z"]
    best = None
    with ThreadPoolExecutor(max_workers=options.threads) as pool:
        for home in range(fit["k"]):
            members = np.flatnonzero(z == home)
            if len(members) < 2:
                continue
            side = _proposal(evidence, members, options.prior, pool)
            if side is None:
                continue
            sides = (side, np.setdiff1d(members, side))
            gains, moves = zip(
                *(_compare(evidence, fit, options, home, v, pool) for v in sides)
            )
            gain = max(gains)
            if gain > max(moves) and (best is None or gain > best[0]):
                best = (gain, home, sides[np.argmax(gains)])
    if best is None:
        return fit
    _, home, side = best
    new_z = z.copy()
    new_z[side] = fit["k"]
    edges, n = ct._attach_new_leaf(fit["edges"], fit["k"], home)
    search = ct.make_search(
        evidence.ll_grid, evidence.mu_log_w, evidence.state_prior, options
    )
    return ct._summarize_tree(search, new_z, edges, n)
