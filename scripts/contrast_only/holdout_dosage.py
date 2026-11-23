"""Predict RNA on whole held-out gain candidates under three response models.

All models have the same marginal log-uniform RNA-fold prior on [1, 1.5].
Use a Gaussian copula random intercept for partial pooling: each event's
latent standard normal is sqrt(rho)*shared + sqrt(1-rho)*private. Mapping
its normal CDF linearly to log fold preserves the marginal prior. Integrate
both the shared intercept and rho. No training data from a test interval
enter the attenuation model or the calibration of its training examples.
Boundaries and historical clone/state assignments remain frozen.
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from marginal_read_phase import REGIONS, gene_islands, rna_terms
from scipy.special import logsumexp, ndtr, ndtri


def normalized(log_weights):
    return np.exp(log_weights - logsumexp(log_weights))


def predictive_weights(training, weights, order):
    """Return normalized predictive masses on the event quadrature grid."""
    log_weights = np.log(weights)
    common = log_weights + sum(training, np.zeros_like(weights))
    answer = {"independent": weights, "common": normalized(common)}
    # Integrate conditional event masses in probability bins to remain stable
    # near rho=1. Repeating at double resolution checks the approximation.
    edges = ndtri(np.r_[0, np.minimum(np.cumsum(weights)[:-1], 1), 1])
    nodes, w = np.polynomial.legendre.leggauss(2 * order)
    shared = ndtri((nodes + 1) / 2)
    rho, wr = np.polynomial.legendre.leggauss(order // 2)
    rho = (rho + 1) / 2
    kernels = []
    posterior = []
    for r, pr in zip(rho, wr / 2):
        limits = (edges[None, :] - np.sqrt(r) * shared[:, None]) / np.sqrt(1 - r)
        prob = np.diff(ndtr(limits), axis=1)
        log_mass = np.log(w / 2) + np.log(pr)
        for curve in training:
            log_mass += (
                np.log(np.maximum(prob @ np.exp(curve - curve.max()), 1e-300))
                + curve.max()
            )
        kernels.append(prob)
        posterior.append(log_mass)
    posterior = np.asarray(posterior)
    for name, hyperprior in {
        "varying": np.ones_like(rho),
        "favor_less_sharing": 2 * (1 - rho),
        "favor_more_sharing": 2 * rho,
    }.items():
        mass = normalized(posterior + np.log(hyperprior)[:, None])
        answer[name] = np.einsum("ij,ijk->k", mass, np.asarray(kernels))
    for mass in answer.values():
        np.testing.assert_allclose(mass.sum(), 1, atol=1e-10)
    if not training:
        np.testing.assert_allclose(answer["varying"], weights, atol=3e-6)
    return answer


def score(curve, weights):
    with np.errstate(divide="ignore"):
        return logsumexp(curve + np.log(weights), axis=-1)


def run(root, output, order):
    archive = root / "rbl1-genome-include-dual-20261117/result"
    review = root / "marginal-read-phase-20261120"
    previous = (
        pd.read_csv(review / "comparison.tsv", sep="\t")
        .query("linked")
        .set_index("chromosome")
    )
    anchors = pd.read_csv(
        root / "rbl1-hf-dosage-audit/measurements.tsv", sep="\t"
    ).query('gain_caller_state=="2+1" and control_caller_state=="1+1"')
    membership = pd.read_csv(
        root / "rbl1-preferred-region-union-20261116/preferred_barcode_partition.tsv",
        sep="\t",
    ).set_index("lineage_barcode")
    segments = pd.read_csv(archive / "segments.tsv", sep="\t").set_index("segment_id")
    islands = gene_islands(
        pd.read_csv(
            root / "baseline-gates-20261119/rbl1-dual-calls/genes-by-region.tsv.gz",
            sep="\t",
        )
    )
    anchor_ids = list(anchors.chr)
    curves = {}
    deletions = {}
    sets = []
    with h5py.File(archive / "prepared.h5") as f:
        barcodes = membership.loc[f["cells/barcode"].asstr()[:]].reset_index()
        cells = f["cells/id"].asstr()[:]
        for a in anchors.itertuples():
            use = barcodes.barcode_alias != "B07"
            sets.append(
                (
                    a.region,
                    a.chr,
                    (barcodes.clone == a.gain) & use,
                    (barcodes.clone == a.control) & use,
                )
            )
        for seg, chrom, focal, peers in REGIONS:
            sets.append(
                (
                    seg,
                    chrom,
                    barcodes.barcode_alias == focal,
                    barcodes.barcode_alias.isin(peers),
                )
            )
        limits = {}
        for seg, chrom, *_ in sets:
            ix = np.fromstring(
                segments.loc[seg, "marker_indices"].strip("(),"), sep=",", dtype=int
            )
            limits[chrom] = ix[0], ix[-1]
        for _, chrom, carriers, peers in sets:
            groups = dict(zip(cells, np.where(carriers, 0, np.where(peers, 1, 2))))
            # Training curves also serve as leave-one-anchor-out outcomes.
            # Previously reviewed targets retain exactly their archived nuisance fit.
            terms, lw, _ = rna_terms(
                f,
                chrom,
                limits[chrom],
                groups,
                islands[chrom],
                calibration_exclusions=limits.values() if chrom in anchor_ids else (),
                order=order,
            )
            total = sum(terms.values(), np.zeros(order + 1))
            curves[chrom] = total[1:]
            if chrom not in anchor_ids:
                np.testing.assert_allclose(
                    total[0], previous.loc[chrom, "rna_log_lr"], atol=0.001
                )
                np.testing.assert_allclose(
                    logsumexp(total[1:] + lw),
                    previous.loc[chrom, "flexible_rna"],
                    atol=0.001,
                )
                omit = pd.read_csv(review / f"{chrom}-True-omissions.tsv", sep="\t")
                deltas = np.array([total - terms[u] for u in omit.unit])
                deletions[chrom] = (omit.allele_log_lr.to_numpy(), deltas[:, 1:])
    weights = np.exp(lw)
    predictive_weights([], weights, order)
    rows = []
    for chrom in curves:
        is_anchor = chrom in anchor_ids
        trainers = [a for a in anchor_ids if a != chrom]
        conditions = {"all_calibrators": trainers}
        if not is_anchor:
            conditions["broad_only"] = [a for a in trainers if a != "chr11"]
        for condition, others in conditions.items():
            for method, mass in predictive_weights(
                [curves[a] for a in others], weights, order
            ).items():
                rna = score(curves[chrom], mass)
                row = dict(
                    chromosome=chrom,
                    role="heldout_anchor" if is_anchor else "review",
                    training=",".join(others),
                    condition=condition,
                    method=method,
                    rna_log_lr=rna,
                )
                if not is_anchor:
                    af, deleted = deletions[chrom]
                    row.update(
                        allele_log_lr=previous.loc[chrom, "allele_log_lr"],
                        joint_log_lr=rna + previous.loc[chrom, "allele_log_lr"],
                        worst_deletion_joint=np.min(af + score(deleted, mass)),
                    )
                rows.append(row)
    output.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(rows)
    out.to_csv(output / f"scores-{order}.tsv", sep="\t", index=False)
    print(
        out.query(
            'condition=="all_calibrators" and method in ["independent","common","varying"]'
        )
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--order", type=int, default=96)
    args = parser.parse_args()
    run(args.root, args.out, args.order)
