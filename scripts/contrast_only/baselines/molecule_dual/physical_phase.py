"""Condition donor-map switch probabilities on the within-read relative allele patterns.
Exact binary variable elimination within each linked span. Export adjacent posterior
transitions, the Markov projection consumed by the existing genomic caller.
"""

import json
from collections import defaultdict
from itertools import product
from pathlib import Path

import h5py
import numpy as np
from scipy.special import logsumexp

OUT = Path(__file__).resolve().parent
ERR = 0.01


def eliminate(prior, factors):
    # Overall haplotype label is symmetric. Anchor the first phase bit at zero.
    ends = defaultdict(list)
    last = np.arange(len(prior) + 1)
    for pattern, count in factors:
        end = pattern[-1][0]
        ends[end].append((pattern, count))
        for site, _ in pattern:
            last[site] = max(last[site], end)
    live = [0]
    alpha = np.array([0.0, -np.inf])
    trace = []
    for j, tr in enumerate(prior, 1):
        size = 1 << len(live)
        old = np.repeat(np.arange(size), 2)
        new = np.tile([0, 1], size)
        indices = {s: i for i, s in enumerate(live)}
        bit_values = {site: (old >> index) & 1 for site, index in indices.items()}
        bit_values[j] = new
        flip = bit_values[j - 1] ^ new
        potentials = tr[flip].copy()
        for pattern, count in ends[j]:
            mismatches = sum(bit_values[s] ^ parity for s, parity in pattern)
            matches = len(pattern) - mismatches
            r = np.log(ERR)
            q = np.log1p(-ERR)
            potentials += count * np.logaddexp(
                r * mismatches + q * matches, q * mismatches + r * matches
            )
        retained = [s for s in live if last[s] > j] + [j]
        dest = sum(bit_values[s] << i for i, s in enumerate(retained))
        previous = alpha[old] + potentials
        alpha = np.full(1 << len(retained), -np.inf)
        np.logaddexp.at(alpha, dest, previous)
        norm = logsumexp(alpha)
        if not np.isfinite(norm):
            raise ValueError("no supported phase configuration")
        alpha -= norm
        trace.append((old, dest, previous - norm, potentials - norm, flip, size))
        live = retained
    beta = np.zeros_like(alpha)
    posterior = np.zeros((len(prior), 2))
    for j in reversed(range(len(trace))):
        old, dest, forward, potential, flip, size = trace[j]
        logjoint = forward + beta[dest]
        posterior[j] = [logsumexp(logjoint[flip == bit]) for bit in (0, 1)]
        posterior[j] -= logsumexp(posterior[j])
        preceding = np.full(size, -np.inf)
        np.logaddexp.at(preceding, old, potential + beta[dest])
        beta = preceding - logsumexp(preceding)
    return posterior, max((x[-1].bit_length() - 1 for x in trace), default=0)


def verify():
    switch = np.array([0.003, 0.02, 0.4, 0.01])
    prior = np.log(np.stack((1 - switch, switch), axis=1))
    factors = [(((0, 0), (2, 0), (4, 1)), 3), (((1, 0), (3, 1)), 1)]
    y, _ = eliminate(prior, factors)
    bits = np.array(list(product([0, 1], repeat=5)))
    flips = bits[:, 1:] ^ bits[:, :-1]
    logw = prior[np.arange(4), flips].sum(axis=1)
    for pat, n in factors:
        m = sum(bits[:, s] ^ a for s, a in pat)
        logw += n * np.log(
            (1 - ERR) ** (len(pat) - m) * ERR**m
            + ERR ** (len(pat) - m) * (1 - ERR) ** m
        )
    exact = [
        np.exp(logsumexp(logw[flips[:, i] == 1]) - logsumexp(logw)) for i in range(4)
    ]
    np.testing.assert_allclose(np.exp(y[:, 1]), exact, atol=1e-12)


def main():
    verify()
    with h5py.File(OUT / "molecule-input.h5") as f:
        cm = f["snps/genetic_cm"][:]
        chrom = f["grid/chrom"].asstr()[:][f["snps/marker"][:]]
    same = chrom[:-1] == chrom[1:]
    switch = -np.expm1(-2 * np.where(same, np.diff(cm), 0.0)) / 2
    switch[~same] = 0.5
    with np.errstate(divide="ignore"):
        prior = np.stack((np.log1p(-switch), np.log(switch)), axis=1)
    posterior = prior.copy()
    factors = []
    for line in (OUT / "physical-factors.jsonl").read_text().splitlines():
        pat, n = json.loads(line)
        assert chrom[pat[0][0]] == chrom[pat[-1][0]]
        factors.append((pat, n))
    blocks = []
    for pat, n in sorted(factors, key=lambda row: row[0][0][0]):
        left, right = pat[0][0], pat[-1][0]
        if not blocks or left > blocks[-1][1]:
            blocks.append([left, right, []])
        blocks[-1][1] = max(blocks[-1][1], right)
        blocks[-1][2].append((pat, n))
    width = 0
    for left, right, within in blocks:
        local = [([(s - left, a) for s, a in pat], n) for pat, n in within]
        posterior[left:right], w = eliminate(prior[left:right], local)
        width = max(width, w)
    # Keep log probabilities for heavily supported or contradicted switches.
    mat = np.stack((posterior, posterior[:, ::-1]), axis=1)
    np.testing.assert_allclose(logsumexp(mat, axis=2), 0, atol=1e-9)
    np.save(OUT / "physical-transitions.npy", mat)
    ps = np.exp(posterior[:, 1])
    report = dict(
        blocks=len(blocks),
        patterns=len(factors),
        molecules=sum(n for _, n in factors),
        max_frontier=width,
        touched_links=sum(right - left for left, right, _ in blocks),
        change_above_1pp=int(sum(abs(ps - switch) > 0.01)),
        switches_below_to_above_half=int(sum((switch < 0.5) & (ps > 0.5))),
        error_probability=ERR,
    )
    (OUT / "physical-phase-audit.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    main()
