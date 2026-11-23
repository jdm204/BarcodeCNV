"""Attribute direct constraints on the identical RBL1 dual segmentation and replicate across feature panels."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from evidence import _gene_islands, _panels
from regional_states import fit_region
from run import ARCHIVES, compare, write_json
from scipy.special import logsumexp
from try_regional_states import color, membership


def get_channels(archive, annotation):
    # Match the emission/calibration implementation which wrote the cached likelihoods.
    from barcodecnv import api

    calls = api.load_result(archive / "result")
    b = calls.prepared.bundle
    from barcodecnv.depth_controls import DepthOptions, DepthWorkspace
    from barcodecnv.phase_paths import compress_phase
    from barcodecnv.region_states import _phase_scores

    params = calls.metadata["depth_options"]
    depths = DepthWorkspace(
        b.prepared(),
        calls.model,
        DepthOptions(
            outlier_probability=params["outlier_probability"],
            outlier_log_sd=params["outlier_log_sd"],
            likelihood_threads=2,
        ),
    ).emissions(calls.parameters)
    raw = np.load(archive / "site-emissions.npy", mmap_mode="r")
    trans = np.load(archive / "phase-transitions.npy")
    initial = np.load(archive / "phase-initial.npy")
    x = np.load(archive / "region-evidence.npz")["likelihoods"].transpose(1, 0, 2)
    keys = [(max(s.h1, s.h2), min(s.h1, s.h2)) for s in calls.model.states]
    cats = list(dict.fromkeys(keys))
    ids = [np.array([i for i, k in enumerate(keys) if k == cat]) for cat in cats]
    total = np.array([sum(cat) for cat in cats])
    totals = np.unique(total)
    prior = calls.model.initial

    def collapse(v):
        vals = np.stack(
            [
                logsumexp(v[:, ix] + np.log(prior[ix] / prior[ix].sum()), axis=1)
                for ix in ids
            ],
            axis=1,
        )
        return vals - vals.max(1, keepdims=True)

    annotation = pd.read_csv(
        annotation, sep="\t", usecols=["chromosome", "gene_start", "gene_end"]
    )
    islands = _gene_islands(annotation)
    pos = (b.grid.start + b.grid.end) // 2
    mass = np.zeros(len(pos))
    np.add.at(mass, b.gene_markers, np.asarray(b.expression.sum(axis=1)).ravel())
    np.add.at(mass, b.loci.marker, np.asarray((b.h1 + b.h2).sum(axis=1)).ravel())
    panels = [[], []]
    counts = []
    alleles = []
    rebuild_error = 0.0
    for r, seg in enumerate(calls.segments.itertuples()):
        a, z = seg.marker_indices[0], seg.marker_indices[-1] + 1
        depth = collapse(depths[:, a:z].sum(1))
        counts.append(depth[:, [np.flatnonzero(total == v)[0] for v in totals]])
        allele = x[r] - depth
        alleles.append(allele - allele.max(1, keepdims=True))
        ix = np.arange(a, z)
        panel = _panels(
            pos[ix],
            mass[ix],
            islands.get(seg.chromosome, (np.array([], int), np.array([], int))),
        )
        for h in (0, 1, 2):
            active = ix if h == 2 else ix[panel == h]
            if not len(active):
                panels[h].append(np.zeros_like(x[r]))
                continue
            phase = (
                trans[a : z - 1]
                if h == 2
                else compress_phase(trans[a : z - 1], active - a)
            )
            joint = np.stack(
                [
                    _phase_scores(
                        np.ascontiguousarray(v[active]), phase, initial[active[0]]
                    )
                    for v in raw
                ]
            )
            if h == 2:
                # Also check that removing expression before integrating phase agrees
                # with factoring it out afterwards, including overlapping SNP/gene markers.
                check = collapse(
                    np.stack(
                        [
                            _phase_scores(
                                np.ascontiguousarray(v[a:z] - dep[a:z, :, None]),
                                phase,
                                initial[a],
                            )
                            for v, dep in zip(raw, depths)
                        ]
                    )
                )
                rebuild_error = max(
                    rebuild_error,
                    np.max(np.abs(collapse(joint) - x[r])),
                    np.max(np.abs(check - alleles[-1])),
                )
            else:
                panels[h].append(collapse(joint))
    np.testing.assert_allclose(rebuild_error, 0, rtol=0, atol=2e-6)
    return (
        np.stack(counts),
        np.stack(alleles),
        np.stack(panels[0]),
        np.stack(panels[1]),
    ), rebuild_error


def credible(m):
    order = np.argsort(-m, axis=-1)
    sorted_p = np.take_along_axis(m, order, axis=-1)
    included = np.cumsum(sorted_p, axis=-1) - sorted_p < 0.95
    return np.take_along_axis(included, np.argsort(order, axis=-1), axis=-1) & (
        m.sum(-1, keepdims=True) > 0
    )


def main(results, out, draws):
    archive = results / ARCHIVES["rbl1-dual"]
    channels, error = get_channels(
        archive,
        results / "baseline-gates-20261119/rbl1-dual-calls/genes-by-region.tsv.gz",
    )
    raw = np.load(out / "direct-posterior.npz")
    bc = raw["barcodes"]
    review = (
        pd.read_csv(
            results
            / "rbl1-preferred-region-union-20261116/preferred_barcode_partition.tsv",
            sep="\t",
        )
        .set_index("lineage_barcode")
        .clone.loc[bc]
        .rename("reference")
    )
    truth = review.to_numpy()[:, None] != review.to_numpy()
    edges = {"full": raw["edges"]}
    hpds = []
    for mode, y in zip(("depth", "allele", "panel_A", "panel_B"), channels):
        fitted = [
            fit_region(x, draws=draws, seed=11000 + 10 * j) for j, x in enumerate(y)
        ]
        edges[mode] = np.stack([item[3] for item in fitted])
        if mode.startswith("panel"):
            hpds.append(credible(np.stack([v[1] for v in fitted])))
    edges["both_panels"] = edges["full"] & edges["panel_A"] & edges["panel_B"]
    s, t = hpds
    consistent = (s & t).any(-1)
    merged = s | t
    distinguish = ~(merged[:, :, None, :] & merged[:, None, :, :]).any(-1)
    edges["state_consistent"] = (
        edges["both_panels"]
        & consistent[:, :, None]
        & consistent[:, None, :]
        & distinguish
    )
    summaries = {}
    for name, e in edges.items():
        graph = e.any(0)
        fit = color(graph)
        g = membership(fit)
        summaries[name] = dict(
            regions=int(e.any((1, 2)).sum()),
            edges=int(np.triu(graph, 1).sum()),
            correct_edges=int(np.triu(graph & truth, 1).sum()),
            wrong_edges=int(np.triu(graph & ~truth, 1).sum()),
            groups=fit["minimum"],
            placements=compare(pd.DataFrame(dict(barcode=bc, group=g)), review),
        )
    wrong = edges["full"] & ~truth
    attr = {}
    for mode in ("depth", "allele", "both_panels", "state_consistent"):
        same = (wrong & edges[mode]).any(0)
        attr[mode] = int(np.triu(same, 1).sum())
    np.savez_compressed(out / "channel-edges.npz", **edges)
    write_json(
        out / "channels.json",
        dict(
            fits=summaries,
            same_region_reproduction_of_wrong_pairs=attr,
            max_reconstruction_error=error,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--results", type=Path, default=Path("benchmarks/results"))
    p.add_argument("--draws", type=int, default=512)
    a = p.parse_args()
    main(a.results, a.out, a.draws)
