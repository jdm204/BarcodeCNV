"""Replay archived phase inference excluding every barcode in the proposed parent group."""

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
from validate_joint_omission import designs, shuffles, test_design, unit_scores

from barcodecnv.bundle import read_bundle
from barcodecnv.hmm import HMMEngine


def windowwise_test(channels, strata, perm, focal):
    """Let each phase window choose its own orientation; calibrate the sum of squares by relabelling whole cells."""
    active = np.logical_or.reduce([np.any(m != 0, axis=0) for m in channels])
    scores = []
    for m in channels:
        total = m.sum(1)[:, None]
        v = np.column_stack([total, total - m[:, active]])
        var = np.zeros(v.shape[1])
        for cells in strata:
            n = len(cells)
            k = focal[cells].sum()
            v[cells] -= v[cells].mean(0)
            if n > 1:
                var += k * (n - k) / (n * (n - 1)) * (v[cells] ** 2).sum(0)
        np.divide(v, np.sqrt(np.maximum(1e-18, var)), out=v)
        v[:, var < 1e-18] = 0
        scores.append(v)
    obs = sum((focal @ s) ** 2 for s in scores)
    count = np.ones(len(obs))
    for off in range(0, len(perm), 256):
        sample = perm[off : off + 256]
        stat = sum((sample @ s) ** 2 for s in scores)
        count += (stat >= obs - 1e-9 * (1 + abs(obs))).sum(0)
    return count / (len(perm) + 1)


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
    original = np.load(source / "shared_phase.npy")
    regions = pd.read_csv(archive / "result/segments.tsv", sep="\t").set_index(
        "segment_id"
    )
    windows = pd.read_csv(source / "windows.tsv", sep="\t")
    plan = pd.read_csv(root / "joint-omission.tsv", sep="\t").query(
        "method=='baseline_refinement'"
    )
    h1, h2 = data.pool(data.weights(data.members), alleles=True)
    with h5py.File(source / "prepared.h5") as f:
        h1_alt = f["allele_evidence/derived/h1_is_alt"][:]
    c = np.load(root / "unphased/cells.npz")
    bc = c["barcodes"]
    lib = c["library"]
    ids = sorted(set(bc))
    np.testing.assert_array_equal(
        bc, np.array(data.bundle.barcodes)[data.bundle.membership]
    )
    output = []
    for seg, rows in plan.groupby("segment"):
        span = regions.loc[seg]
        with np.load(root / "unphased" / (seg + ".npz")) as f:
            counts, depth, x, positions, units = [
                f[k] for k in ("hap", "depth", "expression", "positions", "site_units")
            ]
        # Several refinements may nominate the same region from different parents.
        for parent in {
            tuple(sorted([r.first, *r.others.split(",")])) for r in rows.itertuples()
        }:
            other = np.flatnonzero(~np.isin(data.barcodes, parent))
            q_out = np.full_like(original, np.nan)
            blinded = np.full_like(original, np.nan)
            window_ids = np.full(len(original), -1)
            inside = np.isin(data.barcodes, parent)
            for w in windows[
                (windows.chrom == span.chromosome)
                & (windows.start <= positions.max())
                & (windows.end > positions.min())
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
                pooled = emissions(
                    h1[ix][:, inside].sum(1, keepdims=True),
                    h2[ix][:, inside].sum(1, keepdims=True),
                    data.bundle.het[ix],
                    opts["allele_concentration"],
                )
                window_ids[ix] = w.Index
                for source_name, partial in [
                    ("original", e),
                    ("omit", e[:, other]),
                    ("blinded", np.concatenate([e[:, other], pooled], axis=1)),
                ]:
                    _, alt, _ = fit(
                        partial,
                        tr,
                        seed=opts["seed"],
                        prior_sd=opts["allele_prior_sd"],
                        max_iterations=opts["phase_iterations"],
                    )
                    q = (
                        HMMEngine(tr, np.log([0.5, 0.5]))
                        .infer(partial[:, np.arange(partial.shape[1]), alt].sum(1))
                        .probabilities[:, 0]
                    )
                    if source_name == "original":
                        np.testing.assert_allclose(q, original[ix], atol=1e-7, rtol=0)
                    elif source_name == "omit":
                        q_out[ix] = q
                    else:
                        blinded[ix] = q
            on_chr = np.flatnonzero(data.locus_chrom == span.chromosome)
            ix = on_chr[np.searchsorted(data.bundle.loci.position[on_chr], positions)]
            np.testing.assert_array_equal(data.bundle.loci.position[ix], positions)
            for row in rows.itertuples():
                group = tuple(sorted([row.first, *row.others.split(",")]))
                if group != parent:
                    continue
                take = np.flatnonzero(np.isin(bc, parent))
                focal = (bc[take] == row.first).astype(float)
                strata = np.array_split(
                    np.argsort(lib[take], kind="stable"),
                    max(1, min(8, len(take) // 12)),
                )
                rng = np.random.default_rng(
                    [
                        7401,
                        ids.index(row.first),
                        *(ids.index(k) for k in row.others.split(",")),
                    ]
                )
                perm = shuffles(strata, focal, reps, rng)
                for name, q in [
                    ("original", original[ix]),
                    ("other_clones_only", q_out[ix]),
                    ("parent_pooled", blinded[ix]),
                ]:
                    keep = np.abs(q - 0.5) >= 0.4
                    d = depth[take][:, keep]
                    alt_first = h1_alt[ix][keep] == (q[keep] >= 0.5)
                    h = np.where(
                        alt_first, d - counts[take][:, keep], counts[take][:, keep]
                    )
                    xs, hs = unit_scores(x[take], h, d, units[keep], lib[take])
                    a, b, w, active = designs(xs, hs, focal, strata)
                    allele_w = np.zeros_like(w)
                    allele_w[:, 1, 1] = 1
                    tests = {
                        key: test_design(a, b, weight, perm, focal)
                        for key, weight in [("joint", w), ("HF", allele_w)]
                    }
                    if name == "parent_pooled":
                        hf_windows = []
                        for win in np.unique(window_ids[ix][keep]):
                            subset = window_ids[ix][keep] == win
                            _, hw = unit_scores(
                                x[take],
                                h[:, subset],
                                d[:, subset],
                                units[keep][subset],
                                lib[take],
                            )
                            hf_windows.append(hw)
                        tests["windowwise_joint"] = windowwise_test(
                            [xs, *hf_windows], strata, perm, focal
                        )
                    for channel, p in tests.items():
                        f = focal.astype(bool)
                        output.append(
                            dict(
                                segment=seg,
                                focal=row.focal,
                                peers=row.comparators,
                                phase=name,
                                channel=channel,
                                p_full=p[0],
                                p_worst=p.max(),
                                sites=int(keep.sum()),
                                h1_focal=h[f].sum(),
                                depth_focal=d[f].sum(),
                                h1_peers=h[~f].sum(),
                                depth_peers=d[~f].sum(),
                            )
                        )
    pd.DataFrame(output).to_csv(root / "external-phase.tsv", sep="\t", index=False)
    print(f"Finished the controlled phase refits in {perf_counter() - start:.1f} s")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--results", type=Path, default=Path("benchmarks/results"))
    p.add_argument("--permutations", type=int, default=65535)
    args = p.parse_args()
    main(args.out, args.results, args.permutations)
