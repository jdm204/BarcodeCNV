"""Assess how much a frozen regional clone distinction depends on each allele host.

The tested barcode partition is supplied independently of the score. For each
annotated gene, omit all allele observations in its genomic span. RNA counts,
CN priors, cut positions, and the supplied phase transition law stay fixed.
Overlapping gene spans are separate sensitivity tests.
"""

import argparse
import ast
import json
import pickle
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.special import expit, logit, logsumexp
from scipy.stats import betabinom

from barcodecnv import api
from barcodecnv.loading import read_gene_coordinates
from barcodecnv.model import Parameters, allele_terms
from barcodecnv.region_states import _phase_scores


def split_score(ll, membership, prior, state):
    """Compare a shared unordered copy state per group to one across groups."""
    codes = tuple(dict.fromkeys(state))
    mass = np.array([prior[state == s].sum() for s in codes])
    per_barcode = np.stack(
        [
            logsumexp(ll[:, state == s] + np.log(prior[state == s] / m), axis=1)
            for s, m in zip(codes, mass)
        ],
        axis=1,
    )
    scores = np.array(
        [
            np.log(mass) + per_barcode[membership == k].sum(0)
            for k in np.unique(membership)
        ]
    )
    full = np.log(mass) + per_barcode.sum(0)
    return float(logsumexp(scores, axis=1).sum() - logsumexp(full)), "|".join(
        codes[i] for i in scores.argmax(1)
    )


def audit(run, segment_id, labels, annotation, ase_host=None, bins=32):
    meta = json.loads((run / "prepared.json").read_text())
    bundle = api.load_prepared(Path(meta["source"]) / "discovery/prepared.h5").bundle
    data = bundle.prepared()
    with (run / "worker-meta.pkl").open("rb") as stream:
        frozen = pickle.load(stream)
    if tuple(frozen["data"].group_ids) != tuple(bundle.barcodes):
        raise ValueError("Frozen barcode order differs from prepared order")
    for field in ("start", "end", "chrom"):
        np.testing.assert_array_equal(
            getattr(frozen["data"].grid, field), getattr(bundle.grid, field)
        )
    model = frozen["model"]
    block = segment_id.split(".")[0]
    segment = (
        pd.read_csv(run / "blocks" / block / "segments.tsv", sep="\t")
        .set_index("segment_id")
        .loc[segment_id]
    )
    ix = ast.literal_eval(segment.marker_indices)
    lo, hi = ix[0], ix[-1] + 1
    labels = labels.set_index("barcode")
    if (
        not labels.index.is_unique
        or not set(labels.index).issubset(bundle.barcodes)
        or labels.label.isna().any()
        or labels.label.nunique() < 2
    ):
        raise ValueError("Supply at least two nonempty, known barcode groups")
    barcodes = [i for i, b in enumerate(bundle.barcodes) if b in labels.index]
    membership = labels.loc[[bundle.barcodes[i] for i in barcodes], "label"].to_numpy()
    raw = np.load(run / "site-emissions.npy", mmap_mode="r")[barcodes, lo:hi]
    phase = np.load(run / "phase-transitions.npy", mmap_mode="r")[lo : hi - 1]
    initial = np.load(run / "phase-initial.npy", mmap_mode="r")[lo]
    records = data.alleles
    marker = data.loci.marker[records.locus]
    rec = np.flatnonzero(
        np.isin(records.group, barcodes)
        & (marker >= lo)
        & (marker < hi)
        & (records.h1 + records.h2 > 0)
        & (records.het > 0)
    )
    params = Parameters(**meta["parameters"])
    terms = allele_terms(
        SimpleNamespace(
            alleles=SimpleNamespace(
                h1=records.h1[rec], h2=records.h2[rec], het=records.het[rec]
            )
        ),
        model,
        params,
    )
    pos = data.loci.position[records.locus[rec]]
    offset = marker[rec] - lo
    group = np.searchsorted(barcodes, records.group[rec])
    prior = np.asarray(model.initial)
    state = np.array([f"{max(s.h1, s.h2)}+{min(s.h1, s.h2)}" for s in model.states])
    baseline = np.stack([_phase_scores(x, phase, initial) for x in raw])
    score, states = split_score(baseline, membership, prior, state)
    rows = []
    # Probability and midpoint ratio prior from the existing cohort-model trial.
    # An indicator is drawn separately for each barcode but shared over all
    # measured sites of the named gene in this region.
    ase_probability = 0.03
    if bins < 2:
        raise ValueError("The allele ratio grid needs at least two points")

    def omit(name, symbol, mask):
        ll = baseline.copy()
        test_ase = ase_host is not None and ase_host in (name, symbol)
        if test_ase:
            mixed = baseline.copy()
            ratio = expit(
                logit((np.arange(bins) + 0.5) / bins) + params.allele_logit_bias
            )
            ac = ratio * model.allele_concentration
            bc = (1 - ratio) * model.allele_concentration

        for b in np.unique(group[mask]):
            selected = mask & (group == b)
            emission = raw[b].copy()
            np.subtract.at(emission, offset[selected], terms[selected])
            if name == "all alleles":
                np.testing.assert_allclose(
                    emission[..., 0], emission[..., 1], atol=1e-8, rtol=0
                )
            ll[b] = _phase_scores(emission, phase, initial)
            if test_ase:
                idx = rec[selected]
                depth = records.h1[idx] + records.h2[idx]
                alt = np.stack(
                    [
                        betabinom.logpmf(reads[idx, None], depth[:, None], ac, bc)
                        for reads in (records.h1, records.h2)
                    ],
                    axis=2,
                )
                alt *= records.het[idx, None, None]
                values = []
                for point in range(bins):
                    proposal = emission.copy()
                    np.add.at(proposal, offset[selected], alt[:, point, None, :])
                    values.append(_phase_scores(proposal, phase, initial))
                marginal = logsumexp(values, axis=0) - np.log(bins)
                mixed[b] = np.logaddexp(
                    np.log1p(-ase_probability) + baseline[b],
                    np.log(ase_probability) + marginal,
                )

        other, modes = split_score(ll, membership, prior, state)
        rows.append(
            dict(
                omission=name,
                symbol=symbol,
                sites=len(np.unique(pos[mask])),
                barcodes=len(np.unique(group[mask])),
                split_score=other,
                loss=score - other,
                modes=modes,
            )
        )

        if test_ase:
            adjusted, modes = split_score(mixed, membership, prior, state)
            rows.append(
                dict(
                    omission="ASE alternative",
                    symbol=symbol,
                    sites=len(np.unique(pos[mask])),
                    barcodes=len(np.unique(group[mask])),
                    split_score=adjusted,
                    loss=score - adjusted,
                    modes=modes,
                    ase_probability=ase_probability,
                    ratio_bins=bins,
                )
            )

    rows.append(
        dict(
            omission="none",
            symbol="",
            sites=0,
            barcodes=0,
            split_score=score,
            loss=0.0,
            modes=states,
        )
    )
    omit("all alleles", "", np.ones(len(rec), bool))
    spans = annotation[
        (annotation.chromosome == segment.chromosome)
        & (annotation.start <= data.grid.end[hi - 1])
        & (annotation.end >= data.grid.start[lo])
    ]
    for s in spans.itertuples():
        mask = (pos >= s.start) & (pos <= s.end)
        if mask.any():
            omit(s.gene, s.gene_name, mask)
    if (
        ase_host is not None
        and sum(row["omission"] == "ASE alternative" for row in rows) != 1
    ):
        raise ValueError("Expected exactly one assayed gene matching --ase-host")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument("segment")
    ap.add_argument("labels", type=Path)
    ap.add_argument("annotation", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument(
        "--ase-host",
        help="also integrate a host-specific ASE alternative for this gene",
    )
    ap.add_argument("--bins", type=int, default=32)
    args = ap.parse_args()
    started = perf_counter()
    result = audit(
        args.run,
        args.segment,
        pd.read_csv(args.labels, sep="\t", dtype=str),
        read_gene_coordinates(args.annotation),
        args.ase_host,
        args.bins,
    )
    result.to_csv(args.out, sep="\t", index=False, mode="x")
    print(
        args.segment,
        len(result) - 2,
        "assayed gene spans",
        round(perf_counter() - started, 2),
        "seconds",
        flush=True,
    )
