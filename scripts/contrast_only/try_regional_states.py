"""Run regional copy-state mixtures on frozen joint cuts and report directly supported contrasts."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from partition import partition
from regional_states import fit_region
from run import ARCHIVES, compare, write_json

from barcodecnv import api


def color(edges, seconds=3):
    n = len(edges)
    # Each row encodes a star. No edge is introduced between its neighbors.
    sides = []
    for i in range(n):
        neighbors = np.flatnonzero(edges[i, i + 1 :]) + i + 1
        if len(neighbors):
            row = np.zeros(n, int)
            row[i] = -1
            row[neighbors] = 1
            sides.append(row)
    return partition(sides, n, seconds=seconds)


def membership(fit):
    return np.array([v[0] if len(v) == 1 else 0 for v in fit["possible"]])


def save_variant(
    name, stats, barcodes, labels, segments, out, reference, benchmark, alias, prior_fit
):
    occ, marg, diff, edge, chain = stats
    graph_start = perf_counter()
    fit = color(edge.any(axis=0))
    graph_seconds = perf_counter() - graph_start
    g = membership(fit)
    assignments = pd.DataFrame(
        dict(
            barcode=barcodes, group=g, possible=[json.dumps(v) for v in fit["possible"]]
        )
    )
    assignments.to_csv(out / f"{name}-groups.tsv", sep="\t", index=False)
    regions = []
    contrasts = []
    calls = []
    upper = np.triu(np.ones((len(g), len(g)), bool), 1)
    truth = reference.to_numpy()[:, None] != reference.to_numpy()
    for i, r in enumerate(segments.itertuples()):
        p = occ[i]
        supported = edge[i] & upper
        regions.append(
            dict(
                segment=r.segment_id,
                chromosome=r.chromosome,
                start=r.start,
                end=r.end,
                informative=int((marg[i].sum(1) > 0).sum()),
                modal_occupied=int(p.argmax()),
                probability_one=p[1],
                probability_two=p[2],
                probability_three_or_more=p[3:].sum(),
                separated_pairs=int(supported.sum()),
                chain_max_pair_disagreement=chain[i],
            )
        )
        for a, b in zip(*np.where(supported)):
            contrasts.append(
                dict(
                    segment=r.segment_id,
                    chromosome=r.chromosome,
                    start=r.start,
                    end=r.end,
                    first=barcodes[a],
                    second=barcodes[b],
                    first_alias=alias[a],
                    second_alias=alias[b],
                    probability_different=diff[i, a, b],
                    same_reference_group=not truth[a, b],
                )
            )
        for b, probs in enumerate(marg[i]):
            if probs.sum() > 0:
                order = np.argsort(-probs, kind="stable")
                size = np.searchsorted(probs[order].cumsum(), 0.95) + 1
                credible = [labels[k] for k in order[:size]]
                top = labels[order[0]]
                support = probs[order[0]]
            else:
                credible = []
                top = None
                support = None
            calls.append(
                dict(
                    segment=r.segment_id,
                    barcode=barcodes[b],
                    alias=alias[b],
                    modal_state=top,
                    probability_modal=support,
                    credible_states_95=json.dumps(credible),
                )
            )
    report = pd.DataFrame(regions)
    report.to_csv(out / f"{name}-regions.tsv", sep="\t", index=False)
    pd.DataFrame(
        contrasts,
        columns=[
            "segment",
            "chromosome",
            "start",
            "end",
            "first",
            "second",
            "first_alias",
            "second_alias",
            "probability_different",
            "same_reference_group",
        ],
    ).to_csv(out / f"{name}-contrasts.tsv", sep="\t", index=False)
    pd.DataFrame(calls).to_csv(out / f"{name}-states.tsv", sep="\t", index=False)
    np.savez_compressed(
        out / f"{name}-posterior.npz",
        occupied=occ,
        state_probability=marg,
        pair_different=diff,
        edges=edge,
        barcodes=np.asarray(barcodes),
        states=np.asarray(labels),
        segments=segments.segment_id.to_numpy(dtype=str),
    )
    union = edge.any(0) & upper
    return dict(
        groups=fit["minimum"],
        graph_seconds=graph_seconds,
        upper=fit["upper"],
        certified=fit["certified"],
        placements_certified=fit["complete"],
        placed=int(np.count_nonzero(g)),
        barcodes=len(g),
        informative_regions=int((report.separated_pairs > 0).sum()),
        modal_occupancy_counts=report.modal_occupied.value_counts().to_dict(),
        distinct_edges=int(union.sum()),
        within_reference_edges=int((union & ~truth).sum()),
        cross_reference_edges=int((union & truth).sum()),
        possible_cross_reference_edges=int((truth & upper).sum()),
        reference=compare(assignments, reference),
        frozen_control=compare(assignments, benchmark),
        regions_chain_diff_gt_point1=int((chain > 0.1).sum()),
        vs_previous_fast=prior_fit,
    )


def fit_cohort(dataset, source, out, draws, seed, likelihoods=None):
    start = perf_counter()
    archive = source / ARCHIVES[dataset]
    out.mkdir(parents=True, exist_ok=True)
    calls = api.load_result(archive / "result")
    barcodes = list(calls.barcodes)
    labels = list(
        dict.fromkeys(
            f"{max(s.h1, s.h2)}+{min(s.h1, s.h2)}"
            if calls.kind == "dual"
            else str(s.total_cn)
            for s in calls.model.states
        )
    )
    with np.load(likelihoods or archive / "region-evidence.npz") as saved:
        if likelihoods is not None:
            for key, axis in (
                ("barcodes", barcodes),
                ("states", labels),
                ("segments", calls.segments.segment_id.to_numpy()),
            ):
                np.testing.assert_array_equal(saved[key], axis)
        x = saved["likelihoods"].transpose(1, 0, 2)
    seg = calls.segments.reset_index(drop=True)
    assert x.shape == (len(seg), len(barcodes), len(labels))

    def fit_all(groups, offset):
        rows = [
            fit_region(
                local, groups.get(chrom), draws=draws, seed=seed + offset + 10 * i
            )
            for i, (local, chrom) in enumerate(zip(x, seg.chromosome))
        ]
        return tuple(np.stack(arr) for arr in zip(*rows))

    direct = fit_all({}, 0)
    t = perf_counter()
    external = {}
    for chrom in seg.chromosome.unique():
        mask = seg.chromosome.to_numpy() != chrom
        fit = (
            color(direct[3][mask].any(0))
            if mask.any()
            else color(np.zeros((len(barcodes), len(barcodes)), bool))
        )
        external[chrom] = membership(fit)
    feedback = fit_all(external, 20000)
    end = perf_counter()
    pd.DataFrame(external, index=pd.Index(barcodes, name="barcode")).to_csv(
        out / "groups-with-chromosome-excluded.tsv", sep="\t"
    )
    # Only now read historical groupings for assessment.
    gates = source / "baseline-gates-20261119"
    base = json.loads((gates / f"{dataset}-archive.json").read_text())
    refdir = archive / (base["selector"] + "-" + base["method"])
    benchmark = (
        pd.read_csv(refdir / "groups.tsv", sep="\t")
        .set_index("barcode")
        .group.loc[barcodes]
        .rename("reference")
    )
    if dataset.startswith("rbl1"):
        ref = (
            pd.read_csv(
                source
                / "rbl1-preferred-region-union-20261116/preferred_barcode_partition.tsv",
                sep="\t",
            )
            .set_index("lineage_barcode")
            .loc[barcodes]
        )
        reference = ref.clone.rename("reference")
        alias = ref.barcode_alias.to_list()
    else:
        reference = (
            pd.read_csv(base["review_comparator"]["file"], sep="\t")
            .set_index("barcode")
            .group.loc[barcodes]
            .rename("reference")
        )
        alias = [f"W{i:03d}" for i in range(1, len(barcodes) + 1)]
    old = json.loads(
        (
            source / "contrast-only-20261119/replicated" / dataset / "summary.json"
        ).read_text()
    )
    prior = dict(
        groups=old["minimum_groups"],
        placed=old["comparisons"]["frozen_baseline"]["resolved"],
        regions=old["varying_segments"],
    )
    common = (barcodes, labels, seg, out, reference, benchmark, alias, prior)
    direct_report = save_variant("direct", direct, *common)
    pooled_report = save_variant("peer", feedback, *common)
    # Also audit the procedural variant in which supported direct edges persist.
    union = color((direct[3] | feedback[3]).any(0))
    union_g = pd.DataFrame(dict(barcode=barcodes, group=membership(union)))
    union_g.to_csv(out / "persistent-groups.tsv", sep="\t", index=False)
    result = dict(
        dataset=dataset,
        seed=seed,
        draws_per_chain=draws,
        likelihood_source=str(likelihoods or archive / "region-evidence.npz"),
        posterior_threshold=0.99,
        peer_escape_probability=0.1,
        direct_seconds=t - start,
        direct_fit_and_group_seconds=t - start + direct_report["graph_seconds"],
        frozen_control_group_seconds=base["group_seconds"],
        complete_elapsed_seconds=perf_counter() - start,
        peer_seconds=end - t,
        direct=direct_report,
        peer=pooled_report,
        persistent=dict(
            minimum=union["minimum"], reference=compare(union_g, reference)
        ),
        direct_edges_retained_by_peer=int(
            np.triu(direct[3].any(0) & feedback[3].any(0), 1).sum()
        ),
        chromosomes_with_peer_groups=sum(bool(np.any(v)) for v in external.values()),
    )
    write_json(out / "summary.json", result)
    print(
        json.dumps(
            {
                k: result["direct"][k]
                for k in (
                    "groups",
                    "placed",
                    "distinct_edges",
                    "within_reference_edges",
                )
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=ARCHIVES)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--results", default=Path("benchmarks/results"), type=Path)
    p.add_argument("--draws", type=int, default=512)
    p.add_argument("--seed", type=int, default=7311)
    p.add_argument(
        "--likelihoods",
        type=Path,
        help="Axis-labeled alternative likelihood archive for a matched sensitivity test",
    )
    a = p.parse_args()
    fit_cohort(a.dataset, a.results, a.out, a.draws, a.seed, a.likelihoods)
