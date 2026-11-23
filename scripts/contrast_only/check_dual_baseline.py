"""Replay the RBL1 genomic-profile and strict state-set constraints controls."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
from check_gene_omissions import _gene_islands, color
from check_gene_omissions import main as replay_omissions
from regional_states import fit_region
from scipy.special import logsumexp, ndtri

from barcodecnv import api
from barcodecnv.bundle import read_bundle
from barcodecnv.loading import read_gene_coordinates
from barcodecnv.model import Parameters, allele_terms
from barcodecnv.region_states import _phase_scores

BASELINE = Path(__file__).parent / "baselines/rbl1_molecule"
LOG_TEN = np.log(10.0)
PAIR_KEYS = ["region", "barcode1", "barcode2"]


def allele_scores(data, model, parameters, first, end, phase, initial, state_labels):
    """Integrate haplotype orientation for each barcode and unordered state."""
    calls = data.alleles
    markers = data.loci.marker[calls.locus]
    selected = (markers >= first) & (markers < end)
    local = SimpleNamespace(
        h1=calls.h1[selected], h2=calls.h2[selected], het=calls.het[selected]
    )
    group = calls.group[selected]
    terms = allele_terms(SimpleNamespace(alleles=local), model, parameters)
    prior = np.asarray(model.initial)
    scores = []
    for i in range(len(data.group_ids)):
        take = group == i
        emissions = np.zeros((end - first, len(model.states), 2))
        np.add.at(emissions, markers[selected][take] - first, terms[take])
        values = _phase_scores(emissions, phase[first : end - 1], initial[first])
        row = {}
        for label in np.unique(state_labels):
            use = state_labels == label
            row[label] = logsumexp(values[use], b=prior[use] / prior[use].sum())
        scores.append(row)
    return scores


def unit_ids(positions, intervals):
    starts, ends = intervals
    idx = np.searchsorted(starts, positions, side="right") - 1
    inside = (idx >= 0) & (positions <= ends[np.maximum(0, idx)])
    return 2 * idx + ~inside


def expression_windows(bundle, counts, segments, idx, islands, marker_indices):
    row = segments.iloc[idx]
    markers = bundle.gene_markers
    active = (np.asarray(bundle.grid.chrom)[markers] == row.chromosome) & (
        counts.sum(axis=1) > 0
    )
    positions = bundle.grid.start[markers[active]]
    ids, starts, inverse = np.unique(
        unit_ids(positions, islands), return_index=True, return_inverse=True
    )
    totals = np.zeros((len(ids), counts.shape[1]))
    np.add.at(totals, inverse, counts[active])
    low = positions[starts] - 1
    high = (
        positions[np.r_[starts[1:] - 1, len(positions) - 1]] - 1
        if len(positions)
        else low
    )

    def contained(span):
        return np.flatnonzero((low >= span.start) & (high < span.end))

    inside = contained(row)
    covered = unit_ids(
        bundle.grid.start[marker_indices[0] : marker_indices[-1] + 1], islands
    )
    flanks = {}
    for side, step in [("left", -1), ("right", 1)]:
        neighbor = idx + step
        if (
            len(inside)
            and 0 <= neighbor < len(segments)
            and segments.iloc[neighbor].block == row.block
        ):
            adjacent = contained(segments.iloc[neighbor])
            adjacent = adjacent[~np.isin(ids[adjacent], covered)]
            flank = adjacent[-len(inside) :] if step < 0 else adjacent[: len(inside)]
            flanks[side] = totals[flank]
    return totals[inside], flanks


def set_score(counts, high, low):
    totals = counts.sum(axis=0)

    def difference(values):
        logs = np.log(values + 0.5)
        return logs[..., high].mean(axis=-1) - logs[..., low].mean(axis=-1)

    return difference(totals), (len(counts) - 1) * np.var(difference(totals - counts))


def copies(state):
    return sum(map(int, state.split("+")))


def score_candidates(run, omission_out, annotation):
    proposals = pd.read_csv(omission_out / "contrast-scores.tsv", sep="\t")
    strict = proposals[proposals.two > LOG_TEN]
    bundle = read_bundle(run / "result/prepared.h5")
    data = bundle.prepared()
    aliases = (
        pd.read_csv(
            run / "membership-comparison.tsv", sep="\t", usecols=["barcode", "alias"]
        )
        .set_index("barcode")
        .loc[list(bundle.barcodes), "alias"]
        .tolist()
    )
    assert tuple(bundle.barcodes) == tuple(
        pd.read_csv(run / "groups.tsv", sep="\t").barcode
    )
    counts = data.genes.count.reshape(len(aliases), -1).T
    segments = pd.read_csv(run / "result/segments.tsv", sep="\t")
    saved = np.load(run / "region-evidence.npz")["likelihoods"]
    phase = np.load(run / "phase-transitions.npy", mmap_mode="r")
    initial = np.load(run / "phase-initial.npy", mmap_mode="r")
    cfg = json.loads((run / "settings.json").read_text())
    model = api.HaplotypeCNModelLarge(
        **{k: v for k, v in cfg["model"].items() if k != "type"}
    )
    parameters = Parameters(
        **json.loads((run / "calibration.json").read_text())["parameters"]
    )
    labels = np.array([f"{max(s.h1, s.h2)}+{min(s.h1, s.h2)}" for s in model.states])
    classes = np.array(list(dict.fromkeys(labels)))
    genes = read_gene_coordinates(annotation.resolve()).rename(
        columns={"start": "gene_start", "end": "gene_end"}
    )
    islands = _gene_islands(genes)
    rows = []
    tests = []
    for idx, row in segments.iterrows():
        pairs = strict[strict.region == row.segment_id]
        if pairs.empty:
            continue
        markers = np.fromstring(row.marker_indices.strip("(),"), sep=",", dtype=int)
        scores = allele_scores(
            data, model, parameters, markers[0], markers[-1] + 1, phase, initial, labels
        )
        margins = fit_region(saved[:, idx], draws=512, seed=7311 + 10 * idx)[1]
        states = np.where(margins.sum(1) > 0, classes[margins.argmax(1)], "unknown")
        inside, flanks = expression_windows(
            bundle, counts, segments, idx, islands[row.chromosome], markers
        )
        cache = {}
        for pair in pairs.itertuples():
            i, j = aliases.index(pair.barcode1), aliases.index(pair.barcode2)
            a, b = pair.state1, pair.state2
            assert (states[i], states[j]) == (a, b)
            hf_a = scores[i][a] - scores[i][b]
            hf_b = scores[j][b] - scores[j][a]
            accepted = True
            if copies(a) == copies(b):
                route = "equal total CN"
            elif min(hf_a, hf_b) > LOG_TEN:
                route = "alleles support both"
            elif not flanks:
                route = "no adjacent span"
            else:
                route = "RNA flank test"
                higher, lower = sorted([a, b], key=copies, reverse=True)
                if (higher, lower) not in cache:
                    high = states == higher
                    low = states == lower
                    zscores = []
                    for side, flank in flanks.items():
                        z = np.nan
                        if min(len(inside), len(flank)) >= 2:
                            inner, inner_var = set_score(inside, high, low)
                            outer, outer_var = set_score(flank, high, low)
                            if inner_var + outer_var > 0:
                                z = (inner - outer) / np.sqrt(inner_var + outer_var)
                        tests.append((row.segment_id, higher, lower, side, z))
                        zscores.append(z)
                    cache[higher, lower] = all(
                        np.isfinite(z) and z > ndtri(0.95) for z in zscores
                    )
                accepted = cache[higher, lower]
            rows.append(
                (row.segment_id, pair.barcode1, pair.barcode2, a, b, route, accepted)
            )
    contrasts = (
        pd.DataFrame(
            rows, columns=[*PAIR_KEYS, "state1", "state2", "route", "accepted"]
        )
        .sort_values(PAIR_KEYS)
        .reset_index(drop=True)
    )
    return (
        aliases,
        contrasts,
        pd.DataFrame(tests, columns=["region", "higher", "lower", "flank", "z"]),
    )


def verify_partition(aliases, contrasts):
    graph = np.zeros((len(aliases), len(aliases)), bool)
    for pair in contrasts[contrasts.accepted].itertuples():
        i, j = aliases.index(pair.barcode1), aliases.index(pair.barcode2)
        graph[i, j] = graph[j, i] = True
    fit = color(graph, seconds=30)
    assert fit["certified"] and fit["complete"] and fit["minimum"] == 6
    # Reviewed labels enter only after graph coloring. Colors are arbitrary.
    five = json.loads((BASELINE / "genomic_profile.json").read_text())["reviewed_five"]
    reviewed = {bc: group for group, members in five.items() for bc in members}
    reviewed["B07"] = "G2-B07"
    anchor_labels = [reviewed[aliases[a]] for a in fit["anchors"]]
    assert len(set(anchor_labels)) == fit["minimum"]
    options = {
        bc: sorted(anchor_labels[n - 1] for n in possible)
        for bc, possible in zip(aliases, fit["possible"])
    }
    expected = {bc: [reviewed[bc]] for bc in aliases}
    for bc in ("B04", "B06"):
        expected[bc] = ["G2", "G2-B07"]
    assert expected == options
    truth = np.array([reviewed[bc] for bc in aliases])
    different = truth[:, None] != truth
    assert np.triu(graph & different, 1).sum() == 105 and not (graph & ~different).any()
    return options


def main(run, out, annotation, *, fresh=False):
    started = perf_counter()
    omission_out = out / "omissions"
    if fresh:
        from baselines.watermelon_day7.replay import call_controls

        expected = json.loads((BASELINE / "call-signatures.json").read_text())
        if call_controls(run) != expected:
            raise ValueError("fresh RBL1 cuts, segments, events or assignments differ")
    replay_omissions(run, omission_out, annotation, True, verify_files=not fresh)
    aliases, contrasts, tests = score_candidates(run, omission_out, annotation)
    pd.testing.assert_frame_equal(
        contrasts, pd.read_csv(BASELINE / "strict-state-sets.tsv", sep="\t")
    )
    test_keys = ["region", "higher", "lower", "flank"]
    actual = tests.sort_values(test_keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(
        actual,
        pd.read_csv(BASELINE / "strict-rna-flanks.tsv", sep="\t"),
        rtol=1e-8,
        atol=1e-8,
    )
    options = verify_partition(aliases, contrasts)
    contrasts.to_csv(out / "strict-state-sets.tsv", sep="\t", index=False)
    actual.to_csv(out / "strict-rna-flanks.tsv", sep="\t", index=False)
    (out / "placements.json").write_text(
        json.dumps(options, indent=2, sort_keys=True) + "\n"
    )
    print(
        f"Verified the genomic-profile five and the constraints six in {perf_counter() - started:.1f}s. B04 and B06 each admit G2 and G2-B07."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--annotation", type=Path, default=Path(".preprocessing/resources/genes")
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="verify call content for a newly generated run",
    )
    args = parser.parse_args()
    main(args.run, args.out, args.annotation, fresh=args.fresh)
