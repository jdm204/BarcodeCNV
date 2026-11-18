"""Fixed clonal 1+1 vs 2+1 across the same 121 barcodes and uncut chr21 span.

Integrate the donor-wide phase path and the separate barcode/host ASE alternatives.
Enumerate phases only within blocks linked by a multi-SNP host. Between blocks
propagate the two donor phase endpoint states. Copy state priors are excluded.
"""

import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from barcodecnv import DepthOptions, api
from barcodecnv.cohort_reference import SharedReferenceCohortEvidence
from barcodecnv.gene_ase import locus_hosts
from barcodecnv.hmm import HMMEngine
from barcodecnv.model import Parameters, allele_terms
from barcodecnv.software_identity import software_identity


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def phase_likelihood(work, state):
    data, model = work.reference.depth.data, work.reference.depth.model
    terms = allele_terms(data, model, work.reference.parameters)
    a = data.alleles
    states = np.broadcast_to(state, (len(data.group_ids),))
    observed = np.unique(data.loci.marker[a.locus])
    markers = np.searchsorted(work.marker_indices, observed)
    rec_pos = np.searchsorted(observed, data.loci.marker[a.locus])
    obs = np.zeros((len(markers), 2))
    np.add.at(obs, rec_pos, terms[np.arange(len(a.group)), states[a.group]])
    # Compress genetic-distance transitions exactly across unobserved markers.
    kernels = np.exp(work.phases[0].transitions)
    prior = np.exp(work.initial)
    for kernel in kernels[: markers[0]]:
        prior = prior @ kernel
    tr = []
    for first, stop in zip(markers, markers[1:]):
        joint = np.eye(2)
        for kernel in kernels[first:stop]:
            joint = joint @ kernel
        tr.append(joint)
    with np.errstate(divide="ignore"):
        tr = np.log(np.asarray(tr))
        prior = np.log(prior)
    pure = HMMEngine(tr, prior).infer(obs, marginals=False)
    ase = work.ase
    pos = np.searchsorted(markers, ase.marker)
    boundary = np.ones(len(markers) + 1, bool)
    for u in range(len(ase.units)):
        sites = pos[ase.unit == u]
        boundary[sites.min() + 1 : sites.max() + 1] = False
    endpoints = np.flatnonzero(boundary)
    assert max(np.diff(endpoints)) <= 14
    left = prior
    for start, stop in zip(endpoints, endpoints[1:]):
        width = stop - start
        paths = (np.arange(2**width)[:, None] >> np.arange(width)) & 1
        ll = left[paths[:, 0]] + obs[np.arange(start, stop), paths].sum(1)
        for i in range(width - 1):
            ll += tr[start + i, paths[:, i], paths[:, i + 1]]
        for u in np.unique(ase.unit[(pos >= start) & (pos < stop)]):
            rows = np.flatnonzero(ase.unit == u)
            local_phase = paths[:, pos[rows] - start]
            inlier = ase.inlier[rows, states[ase.barcode[rows]]][
                np.arange(len(rows)), local_phase
            ].sum(1)
            alternatives = np.moveaxis(ase.alternative[rows], 1, 2)[
                np.arange(len(rows)), local_phase
            ].sum(1)
            ll += (
                logsumexp(
                    np.column_stack((inlier, alternatives)) + np.log(ase.prior), axis=1
                )
                - inlier
            )
        left = np.array([logsumexp(ll[paths[:, -1] == i]) for i in range(2)])
        if stop < len(markers):
            left = logsumexp(left[:, None] + tr[stop - 1], axis=0)
    return dict(
        inlier=pure, with_ase=logsumexp(left), max_block=int(max(np.diff(endpoints)))
    )


def main():
    out = Path(__file__).resolve().parent
    domain = (
        out.parents[2] / "genome-cohort-20261118/watermelon-native-pair-discovery/N024"
    )
    meta = json.loads((domain / "summary.json").read_text())
    inputs = dict(meta["input_sha256"])
    for k, v in inputs.items():
        assert digest(k) == v
    b = api.load_prepared(next(k for k in inputs if k.endswith("/prepared.h5"))).bundle
    with (Path(meta["input_run"]) / "worker-meta.pkl").open("rb") as f:
        model = pickle.load(f)["model"]
    with np.load(domain / "posterior.npz") as saved:
        ix = saved["marker_indices"]
        assert list(saved["cuts"]) == [0, len(ix)]
    data = b.prepared()
    hosts, _ = locus_hosts(data, ix, next(k for k in inputs if k.endswith(".gtf.gz")))
    work = SharedReferenceCohortEvidence.from_data(
        data,
        model,
        Parameters(**meta["calibration"]),
        DepthOptions(**meta["depth_options"]),
        marker_indices=ix,
        allele_hosts=hosts,
        ase_probability=meta["ase_probability"],
        ase_bins=meta["ase_bins"],
    )
    states = [
        next(i for i, s in enumerate(model.states) if (s.h1, s.h2) == pair)
        for pair in [(1, 1), (2, 1)]
    ]
    alleles = [phase_likelihood(work, i) for i in states]
    other = next(i for i, s in enumerate(model.states) if (s.h1, s.h2) == (1, 2))
    mirror = phase_likelihood(work, other)
    for key in ("inlier", "with_ase"):
        alleles[1][key] = np.logaddexp(alleles[1][key], mirror[key]) - np.log(2)
    run = Path(meta["input_run"])
    labels = pd.read_csv(
        run / "event_filters-clone_profile/groups-labelled.tsv", sep="\t"
    )
    target = labels.loc[labels.barcode_alias == "W7-113", "barcode"].item()
    focal = b.barcodes.index(target)
    configs = np.full((2, len(b.barcodes)), states[0])
    configs[:, focal] = [states[1], other]
    exposure = np.bincount(b.membership, weights=b.libraries)
    focal_alleles = [phase_likelihood(work, v)["with_ase"] for v in configs]
    focal_allele_ratio = logsumexp(focal_alleles) - np.log(2) - alleles[0]["with_ase"]
    # The old joint tables contain depth + the same ordinary allele terms.
    # Subtract their state contrast in both orientations before summing depth.
    source = np.load(run / "site-emissions.npy", mmap_mode="r")
    with np.load(run / "inputs/D024.npz") as archive:
        np.testing.assert_array_equal(ix, archive["ix"])
    archived = source[:, ix, states[1], :] - source[:, ix, states[0], :]
    ordinary = work.emission[:, :, states[1], :] - work.emission[:, :, states[0], :]
    old_depth = archived - ordinary
    np.testing.assert_allclose(
        old_depth[:, :, 0], old_depth[:, :, 1], atol=1e-8, rtol=0
    )
    archived_depth_ratio = old_depth[:, :, 0].sum()
    gains = [i for i, s in enumerate(model.states) if sorted((s.h1, s.h2)) == [1, 2]]
    prior_odds = model.initial[gains].sum() / model.initial[states[0]]
    with np.load(run / "blocks/D024/arrays.npz") as old:
        np.testing.assert_array_equal(old["ix"], ix)
        local, posterior = old["local"][:, 0], old["posterior"][:, 0]
    law = model.initial[gains] / model.initial[gains].sum()
    local_ratio = logsumexp(local[:, gains] + np.log(law), axis=1) - local[:, states[0]]
    post_ratio = np.log(posterior[:, gains].sum(axis=1) / posterior[:, states[0]])
    np.testing.assert_allclose(
        local_ratio + np.log(prior_odds), post_ratio, atol=1e-8, rtol=0
    )
    inputs[str(run / "blocks/D024/arrays.npz")] = digest(run / "blocks/D024/arrays.npz")
    inputs[str(run / "inputs/D024.npz")] = digest(run / "inputs/D024.npz")
    reference = work.reference
    depth = reference.depth
    cols = []
    counts = depth.data.alleles
    gene_ids = np.unique(depth.data.genes.gene)
    assert np.all(np.diff(depth.markers[list(reference.genes)]) >= 0)
    for g in reference.genes:
        ll = []
        for state in states:
            p = np.zeros((len(b.barcodes), len(model.states)))
            p[:, state] = 1
            _, factor = reference.gene_update(g, p)
            ll.append(factor.log_normalizer)
        p[:] = 0
        p[np.arange(len(b.barcodes)), configs[0]] = 1
        _, focal_factor = reference.gene_update(g, p)
        cols.append(
            dict(
                gene=b.gene_ids[gene_ids[g]],
                observed=int(depth.counts[:, g].sum()),
                expected=depth.expected[:, g].sum() * np.exp(reference.parameters.mu),
                depth_logratio=ll[1] - ll[0],
                focal_depth_logratio=focal_factor.log_normalizer - ll[0],
                focal_observed=depth.counts[focal, g],
                focal_baseline_expected=depth.expected[focal, g]
                * np.exp(reference.parameters.mu),
            )
        )
    t = pd.DataFrame(cols)
    t.to_csv(out / "genes.tsv", sep="\t", index=False)
    ratio = t.depth_logratio.sum()
    a = alleles[1]["with_ase"] - alleles[0]["with_ase"]
    info = dict(
        description="Log likelihood ratios for a common 2+1 vs 1+1 configuration; positive favours 2+1. Both shared homolog orientations are marginalized with equal weight.",
        focal_barcode=target,
        focal_gene_reads=int(t.focal_observed.sum()),
        focal_gene_reads_per_library=t.focal_observed.sum() / exposure[focal],
        other_gene_reads_per_library=(t.observed.sum() - t.focal_observed.sum())
        / (exposure.sum() - exposure[focal]),
        focal_depth_by_four_equal_gene_blocks=[
            float(block.sum())
            for block in np.array_split(t.focal_depth_logratio.to_numpy(), 4)
        ],
        focal_reads=int((counts.h1 + counts.h2)[counts.group == focal].sum()),
        focal_private_depth_logratio=t.focal_depth_logratio.sum(),
        focal_private_allele_logratio=focal_allele_ratio,
        focal_private_combined_logratio=t.focal_depth_logratio.sum()
        + focal_allele_ratio,
        focal_without_five_most_supportive_genes=t.focal_depth_logratio.sum()
        - t.focal_depth_logratio.nlargest(5).sum(),
        focal_genes_favouring_extra_copy=int((t.focal_depth_logratio > 0).sum()),
        baseline_ploidy=int(model.baseline_ploidy),
        archived_prior_odds_triploid_over_diploid=prior_odds,
        archived_median_barcode_log_likelihood_ratio=float(np.median(local_ratio)),
        archived_median_barcode_log_posterior_odds=float(np.median(post_ratio)),
        archived_independent_depth_logratio=archived_depth_ratio,
        genes=len(t),
        barcodes=len(b.barcodes),
        sites=len(np.unique(counts.locus)),
        reads=int((counts.h1 + counts.h2).sum()),
        genes_favouring_gain=int((t.depth_logratio > 0).sum()),
        pooled_depth_ratio=t.observed.sum() / t.expected.sum(),
        depth_logratio=ratio,
        depth_without_strongest_gain=ratio - t.depth_logratio.max(),
        depth_without_strongest_diploid=ratio - t.depth_logratio.min(),
        allele_logratio_without_ase=alleles[1]["inlier"] - alleles[0]["inlier"],
        allele_logratio_with_ase=a,
        combined_logratio=ratio + a,
        largest_phase_block=alleles[0]["max_block"],
        input_sha256=inputs,
        fit_sha256=digest(domain / "posterior.npz"),
        software=software_identity(),
    )
    (out / "summary.json").write_text(json.dumps(info, indent=2) + "\n")
    print(
        {k: v for k, v in info.items() if k not in ("software", "input_sha256")},
        flush=True,
    )


if __name__ == "__main__":
    main()
