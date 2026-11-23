"""Train regional phase and predicted direction on one cell half; test on the other."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
from barcodecnv.discovery_data import DiscoveryData
from barcodecnv.discovery_phase import emissions, fit
from scipy.sparse import csr_matrix
from validate_joint_omission import shuffles

from barcodecnv.bundle import read_bundle
from barcodecnv.hmm import HMMEngine


def weights_by_window(h, d, site_windows, is_train, focal):
    """A window has an arbitrary phase sign. Predict the held-out sign from training cells."""
    weight = np.zeros(h.shape[1])
    for win in np.unique(site_windows):
        k = site_windows == win
        ht, dt = h[is_train][:, k], d[is_train][:, k]
        avg = ht.sum(0) / np.maximum(1, dt.sum(0))
        diff = (ht - dt * avg)[focal[is_train]].sum()
        weight[k] = np.sign(diff)
    return weight


def one_sided(scores, focal, strata, perms):
    total = scores.sum(1)[:, None]
    active = np.any(scores != 0, axis=0)
    omitted = np.column_stack([total, total - scores[:, active]])
    for cells in strata:
        omitted[cells] -= omitted[cells].mean(0)
    stat = focal @ omitted
    count = np.ones(len(stat))
    for j in range(0, len(perms), 512):
        count += (perms[j : j + 512] @ omitted >= stat - 1e-9 * (1 + abs(stat))).sum(0)
    p = count / (len(perms) + 1)
    return p[0], p.max(), stat[0]


def main(root, results, reps):
    start = perf_counter()
    archive = results / "rbl1-genome-include-dual-20261117"
    source = (
        Path(json.loads((archive / "prepared.json").read_text())["source"])
        / "discovery"
    )
    opts = json.loads((source / "discovery.json").read_text())["metadata"]["options"]
    data = DiscoveryData(
        SimpleNamespace(kind="dual", bundle=read_bundle(source / "prepared.h5")),
        opts["seed"],
    )
    with h5py.File(source / "prepared.h5") as f:
        alt_h1 = f["allele_evidence/derived/h1_is_alt"][:]
    train_counts = [data.pool(data.weights(g), alleles=True) for g in data.halves]
    fold = np.ones(len(data.bundle.cell_ids), int)
    fold[np.concatenate(data.halves[0])] = 0
    regions = pd.read_csv(archive / "result/segments.tsv", sep="\t").set_index(
        "segment_id"
    )
    windows = pd.read_csv(source / "windows.tsv", sep="\t")
    plan = pd.read_csv(root / "joint-omission.tsv", sep="\t").query(
        "method=='baseline_refinement'"
    )
    c = np.load(root / "unphased/cells.npz")
    bc, lib = c["barcodes"], c["library"]
    ids = sorted(set(bc))
    np.testing.assert_array_equal(
        bc, np.array(data.bundle.barcodes)[data.bundle.membership]
    )
    records = []
    for seg, rows in plan.groupby("segment"):
        span = regions.loc[seg]
        with np.load(root / "unphased" / (seg + ".npz")) as s:
            h0, d0, pos, u, expr = [
                s[k] for k in ["hap", "depth", "positions", "site_units", "expression"]
            ]
        on_chr = np.flatnonzero(data.locus_chrom == span.chromosome)
        local = on_chr[np.searchsorted(data.bundle.loci.position[on_chr], pos)]
        np.testing.assert_array_equal(data.bundle.loci.position[local], pos)
        for train, (h1, h2) in enumerate(train_counts):
            posterior = np.full(len(alt_h1), np.nan)
            window = np.full(len(alt_h1), -1)
            for w in windows[
                (windows.chrom == span.chromosome)
                & (windows.start <= pos.max())
                & (windows.end > pos.min())
            ].itertuples():
                ix = np.flatnonzero(
                    (data.locus_chrom == w.chrom)
                    & (data.locus_position >= w.start)
                    & (data.locus_position < w.end)
                )
                if len(ix) < opts["min_loci"]:
                    continue
                tr = data.phase_transitions(ix)
                e = emissions(
                    h1[ix], h2[ix], data.bundle.het[ix], opts["allele_concentration"]
                )
                _, alt, _ = fit(
                    e,
                    tr,
                    seed=opts["seed"],
                    prior_sd=opts["allele_prior_sd"],
                    max_iterations=opts["phase_iterations"],
                )
                posterior[ix] = (
                    HMMEngine(tr, np.log([0.5, 0.5]))
                    .infer(e[:, np.arange(len(alt)), alt].sum(1))
                    .probabilities[:, 0]
                )
                window[ix] = w.Index
            q = posterior[local]
            keep = abs(q - 0.5) >= 0.4
            d = d0[:, keep]
            h = np.where(
                alt_h1[local][keep] == (q[keep] >= 0.5), d - h0[:, keep], h0[:, keep]
            )
            unit_map = csr_matrix(
                (np.ones(keep.sum()), (u[keep], np.arange(keep.sum()))),
                shape=(expr.shape[1], keep.sum()),
            )
            for row in rows.itertuples():
                peer = row.others.split(",")
                all_cells = np.flatnonzero(np.isin(bc, [row.first, *peer]))
                is_train = fold[all_cells] == train
                focal = bc[all_cells] == row.first
                held = all_cells[~is_train]
                lab = focal[~is_train].astype(float)
                strata = np.array_split(
                    np.argsort(lib[held], kind="stable"),
                    max(1, min(8, len(held) // 12)),
                )
                rng = np.random.default_rng(
                    [7401, train, ids.index(row.first), *(ids.index(i) for i in peer)]
                )
                perm = shuffles(strata, lab, reps, rng)
                orient = weights_by_window(
                    h[all_cells], d[all_cells], window[local][keep], is_train, focal
                )
                residual = h[held] - d[held] * (
                    h[held].sum(0) / np.maximum(1, d[held].sum(0))
                )
                scores = (unit_map @ (residual * orient).T).T
                training = all_cells[is_train]
                r_train = expr[training] - lib[training, None] * (
                    expr[training].sum(0) / lib[training].sum()
                )
                rna_dir = np.sign(r_train[focal[is_train]].sum())
                rna = rna_dir * (
                    expr[held] - lib[held, None] * (expr[held].sum(0) / lib[held].sum())
                )
                # Learn the channel weights on the training cells only. Center
                # within depth strata and use their whole-cell 2D covariance.
                htr, dtr = h[training], d[training]
                tr_af = (htr - dtr * (htr.sum(0) / np.maximum(1, dtr.sum(0)))) @ orient
                tr = np.column_stack([r_train.sum(1) * rna_dir, tr_af])
                train_groups = np.array_split(
                    np.argsort(lib[training], kind="stable"),
                    max(1, min(8, len(training) // 12)),
                )
                for g in train_groups:
                    tr[g] -= tr[g].mean(0)
                scale = np.maximum(np.sqrt((tr**2).sum(0)), 1e-10)
                scaled = tr / scale
                weights = (
                    np.linalg.pinv(scaled.T @ scaled, hermitian=True)
                    @ scaled[focal[is_train]].sum(0)
                    / scale
                )
                combined = weights[0] * rna + weights[1] * scores
                for channel, score in [
                    ("HF", scores),
                    ("RNA", rna),
                    ("joint", combined),
                ]:
                    p, worst, stat = one_sided(score, lab, strata, perm)
                    records.append(
                        dict(
                            segment=seg,
                            focal=row.focal,
                            comparators=row.comparators,
                            training_half=train,
                            channel=channel,
                            p_full=p,
                            p_worst=worst,
                            heldout_score=stat,
                            heldout_focal_cells=int(lab.sum()),
                            heldout_peer_cells=int(len(lab) - lab.sum()),
                        )
                    )
    pd.DataFrame(records).to_csv(root / "split-phase.tsv", sep="\t", index=False)
    print(f"Finished in {perf_counter() - start:.1f} s")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--results", type=Path, default=Path("benchmarks/results"))
    p.add_argument("--permutations", type=int, default=65535)
    args = p.parse_args()
    main(args.out, args.results, args.permutations)
