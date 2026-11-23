"""Integrate the existing per-gene ASE likelihood on saved phase chains and fixed cuts."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from numba import njit
from run import ARCHIVES, write_json
from scipy.special import logsumexp

from barcodecnv import api
from barcodecnv.gene_ase import GeneASEFactors, locus_hosts
from barcodecnv.model import allele_terms
from barcodecnv.phase_paths import compress_phase


@njit(cache=True)
def block_transfer(emissions, phase):
    # Log kernel from the phase just before this gene to its final phase.
    n, k, _ = emissions.shape
    matrix = np.full((k, 2, 2), -np.inf)
    for s in range(k):
        matrix[s, 0, 0] = 0.0
        matrix[s, 1, 1] = 0.0
    for i in range(n):
        for s in range(k):
            for a in range(2):
                u, v = matrix[s, a, 0], matrix[s, a, 1]
                matrix[s, a, 0] = (
                    np.logaddexp(u + phase[i, 0, 0], v + phase[i, 1, 0])
                    + emissions[i, s, 0]
                )
                matrix[s, a, 1] = (
                    np.logaddexp(u + phase[i, 0, 1], v + phase[i, 1, 1])
                    + emissions[i, s, 1]
                )
    return matrix


@njit(cache=True)
def advance(message, kernel):
    out = message.copy()
    for j in range(len(message)):
        for b in range(2):
            out[j, b] = np.logaddexp(
                message[j, 0] + kernel[j, 0, b], message[j, 1] + kernel[j, 1, b]
            )
    return out


def integrated(inlier, alternative, hosts, transitions, initial, probability):
    # A host's indicator and outlier ratio are shared across its sites.
    # Marginalizing its kernel BEFORE advancing retains phase across gene boundaries.
    k = inlier.shape[1]
    base = np.tile(initial, (k, 1))
    mix = base.copy()
    starts = np.r_[0, 1 + np.flatnonzero(hosts[1:] != hosts[:-1]), len(hosts)]
    gene_runs = hosts[starts[:-1]]
    observed = gene_runs[gene_runs >= 0]
    if len(set(observed)) != len(observed):
        raise ValueError(
            "A host has interleaved evidence; interval factorization is invalid"
        )
    for a, z in zip(starts[:-1], starts[1:]):
        kernel = block_transfer(inlier[a:z], transitions[a:z])
        base = advance(base, kernel)
        if hosts[a] >= 0 and probability:
            outlier = block_transfer(alternative[a:z], transitions[a:z])
            mean = logsumexp(outlier, axis=0) - np.log(len(outlier))
            kernel = np.logaddexp(
                np.log1p(-probability) + kernel, np.log(probability) + mean
            )
        mix = advance(mix, kernel)
    return logsumexp(base, axis=1), logsumexp(mix, axis=1)


def adjusted(archive, annotation, out, bins):
    start = perf_counter()
    calls = api.load_result(archive / "result")
    data = calls.prepared.bundle.prepared()
    rec = data.alleles
    coords = (
        pd.read_csv(
            annotation,
            sep="\t",
            usecols=["gene", "gene_start", "gene_end", "chromosome"],
        )
        .rename(columns={"gene_start": "start", "gene_end": "end"})
        .drop_duplicates()
    )
    coords["position"] = (coords.start + coords.end) // 2
    ix = np.arange(len(data.grid))
    hosts, host_names = locus_hosts(data, ix, coords)
    terms = allele_terms(data, calls.model, calls.parameters)
    prob = 0.03
    factors = GeneASEFactors(
        data, calls.model, calls.parameters, ix, terms, hosts, prob, bins
    )
    good = (rec.h1 + rec.h2 > 0) & (rec.het > 0)
    host = hosts[rec.locus]
    in_host = good & (host >= 0)
    alt = np.zeros((len(host), bins, 2))
    alt[in_host] = factors.alternative
    marker = data.loci.marker[rec.locus]
    phase = np.load(archive / "phase-transitions.npy")
    initial = np.load(archive / "phase-initial.npy")
    reference = np.load(archive / "segment-state-log-likelihoods.npy")
    corrected = reference.copy()
    keys = [(max(v.h1, v.h2), min(v.h1, v.h2)) for v in calls.model.states]
    cn = np.array([sum(key) for key in keys])
    errors = []
    for b in range(len(calls.barcodes)):
        ids = np.flatnonzero(good & (rec.group == b))
        ids = ids[np.argsort(marker[ids], kind="stable")]
        positions = marker[ids]
        for j, seg in enumerate(calls.segments.itertuples()):
            a, z = seg.marker_indices[0], seg.marker_indices[-1] + 1
            rows = ids[np.searchsorted(positions, a) : np.searchsorted(positions, z)]
            if not len(rows):
                pure = reference[b, j]
            else:
                transitions = compress_phase(
                    phase[a : z - 1], np.r_[a, marker[rows]] - a
                )
                old, new = integrated(
                    terms[rows], alt[rows], host[rows], transitions, initial[a], prob
                )
                corrected[b, j] += new - old
                pure = reference[b, j] - old
            # Removing the reconstructed allelic channel must leave identical likelihoods
            # for all state orientations/compositions with the same total dosage.
            errors.append(max(np.ptp(pure[cn == v]) for v in np.unique(cn)))

    def collapse(x):
        vals = []
        for key in dict.fromkeys(keys):
            idx = [j for j, v in enumerate(keys) if v == key]
            prior = calls.model.initial[idx]
            vals.append(logsumexp(x[:, :, idx] + np.log(prior / prior.sum()), axis=-1))
        ll = np.stack(vals, axis=-1)
        return ll - ll.max(-1, keepdims=True)

    err = float(max(errors))
    np.testing.assert_allclose(err, 0, atol=2e-6)
    np.testing.assert_allclose(
        collapse(reference),
        np.load(archive / "region-evidence.npz")["likelihoods"],
        rtol=0,
        atol=2e-6,
    )
    np.savez_compressed(
        out / "ase-region-evidence.npz",
        likelihoods=collapse(corrected),
        barcodes=np.asarray(calls.barcodes),
        segments=calls.segments.segment_id.to_numpy(dtype=str),
        states=np.asarray([f"{a}+{b}" for a, b in dict.fromkeys(keys)]),
    )
    write_json(
        out / "ase-kernels.json",
        dict(
            bins=bins,
            elapsed_seconds=perf_counter() - start,
            probability=prob,
            host_groups=len(host_names),
            barcode_host_units=len(factors.units),
            equal_total_cn_reconstruction_error=err,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["rbl1-dual", "watermelon-dual"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--results", type=Path, default=Path("benchmarks/results"))
    parser.add_argument("--bins", type=int, default=32)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    adjusted(
        args.results / ARCHIVES[args.dataset],
        args.results
        / "baseline-gates-20261119"
        / f"{args.dataset}-calls/genes-by-region.tsv.gz",
        args.out,
        args.bins,
    )
