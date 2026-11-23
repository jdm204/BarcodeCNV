"""Challenge frozen RBL1 regional constraints with joint RNA/HF locus omissions."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
import pandas as pd
from numba import njit
from partition import partition
from regional_states import fit_region
from scipy.special import logsumexp

from barcodecnv import api
from barcodecnv.loading import read_gene_coordinates
from barcodecnv.region_states import _phase_scores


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


def _gene_islands(annotation):
    """Keep all overlapping genes together so one ASE gene cannot span both panels."""
    islands = {}
    for chrom, table in annotation.groupby("chromosome"):
        starts, ends = [], []
        for a, z in (
            table[["gene_start", "gene_end"]]
            .drop_duplicates()
            .sort_values("gene_start")
            .itertuples(index=False, name=None)
        ):
            if ends and a <= ends[-1]:
                ends[-1] = max(ends[-1], z)
            else:
                starts.append(a)
                ends.append(z)
        islands[chrom] = np.array(starts), np.array(ends)
    return islands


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


def spans(pos, islands):
    starts, ends = islands
    idx = np.searchsorted(starts, pos, side="right") - 1
    inside = (idx >= 0) & (pos <= ends[np.maximum(idx, 0)])
    # One unit per contiguous intergenic gap, with separate keys for genic units.
    unit = 2 * idx + (~inside)
    bounds = np.r_[0, np.flatnonzero(np.diff(unit)) + 1, len(pos)]
    return list(zip(bounds[:-1], bounds[1:]))


def omission_scores(kernels, bridges, initial):
    """All single omissions, preserving the original phase transitions."""
    n, k = kernels.shape[:2]
    prefix = np.empty((n + 1, k, 2))
    prefix[0] = initial
    for j, kernel in enumerate(kernels):
        v = prefix[j, :, :, None] + kernel
        prefix[j + 1] = np.logaddexp(v[:, 0], v[:, 1])
    after = np.zeros((k, 2))
    omitted = np.empty((n, k))
    for j in range(n - 1, -1, -1):
        tail = bridges[j] + after[:, None, :]
        omitted[j] = np.logaddexp.reduce(
            prefix[j] + np.logaddexp.reduce(tail, axis=2), axis=1
        )
        after = np.logaddexp.reduce(kernels[j] + after[:, None, :], axis=2)
    return np.logaddexp.reduce(prefix[-1], axis=1), omitted


def check_control(run, baseline, membership, *, verify_files=True):
    control = json.loads((baseline / "genomic_profile.json").read_text())
    for name, expected in (
        control["archived_file_sha256"].items() if verify_files else ()
    ):
        if hashlib.sha256((run / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen genomic-profile control differs at {name}")
    result = pd.read_csv(run / "groups.tsv", sep="\t").set_index("barcode").group
    expected = {
        alias: group
        for group, members in control["reviewed_five"].items()
        for alias in members
    }
    assigned = membership.loc[result.index, "alias"].map(expected)
    assert (
        not assigned.isna().any()
        and len(result) == control["barcodes"]
        and (result > 0).all()
    )
    actual = result.to_numpy()
    gold = assigned.to_numpy()
    np.testing.assert_array_equal(actual[:, None] == actual, gold[:, None] == gold)


def focal_edges(kept, sid, barcode, peers):
    t = kept[kept.region == sid]
    return sum(
        (i == barcode and j in peers) or (j == barcode and i in peers)
        for i, j in zip(t.barcode1, t.barcode2)
    )


def main(run, out, annotation, verify, *, verify_files=True):
    start = perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    baseline = Path(__file__).parent / "baselines/rbl1_molecule"
    truth = pd.read_csv(run / "membership-comparison.tsv", sep="\t").set_index(
        "barcode"
    )
    bc = pd.read_csv(run / "groups.tsv", sep="\t").barcode
    alias = list(truth.loc[bc, "alias"])
    if verify:
        check_control(run, baseline, truth, verify_files=verify_files)
    segments = pd.read_csv(run / "result/segments.tsv", sep="\t")
    raw = np.load(run / "site-emissions.npy", mmap_mode="r")
    trans = np.load(run / "phase-transitions.npy", mmap_mode="r")
    initial = np.load(run / "phase-initial.npy", mmap_mode="r")
    saved = np.load(run / "region-evidence.npz")["likelihoods"]
    with h5py.File(run / "result/prepared.h5") as h:
        positions = h["grid/start"][:]
        assert np.array_equal(positions, h["grid/end"][:])
    ann = read_gene_coordinates(annotation.resolve())
    islands = _gene_islands(
        ann.rename(columns={"start": "gene_start", "end": "gene_end"})
    )
    config = json.loads((run / "settings.json").read_text())
    model = api.HaplotypeCNModelLarge(
        **{k: v for k, v in config["model"].items() if k != "type"}
    )
    names = np.array([f"{max(s.h1, s.h2)}+{min(s.h1, s.h2)}" for s in model.states])
    labels = list(dict.fromkeys(names))
    prior = np.asarray(model.initial)

    def collapse(v):
        scores = []
        for label in labels:
            mask = names == label
            scores.append(
                logsumexp(v[..., mask], axis=-1, b=prior[mask] / prior[mask].sum())
            )
        return np.stack(scores, axis=-1)

    rows = []
    sides = []
    forward_checks = 0
    max_error = 0.0
    for row in segments.itertuples():
        posterior = fit_region(
            saved[:, row.Index], draws=512, seed=7311 + 10 * row.Index
        )
        candidate_pairs = [
            sorted((alias[i], alias[j]))
            for i, j in zip(*np.where(np.triu(posterior[3], 1)))
        ]
        if not candidate_pairs:
            continue
        proposals = pd.DataFrame(candidate_pairs, columns=["barcode1", "barcode2"])
        m = np.fromstring(row.marker_indices.strip("(),"), sep=",", dtype=int)
        a, z = m[0], m[-1] + 1
        units = spans(positions[a:z], islands[row.chromosome])
        unit_labels = [
            f"{row.chromosome}:{positions[a + start]}-{positions[a + end - 1]}"
            for start, end in units
        ]
        phase = np.concatenate(
            (np.array([[[0.0, -np.inf], [-np.inf, 0.0]]]), trans[a : z - 1])
        )
        bridges = np.array(
            [
                block_transfer(np.zeros((hi - lo, 1, 2)), phase[lo:hi])[0]
                for lo, hi in units
            ]
        )
        state = posterior[1].argmax(1)
        audits = {}
        for focal in sorted(set(proposals.barcode1) | set(proposals.barcode2)):
            i = alias.index(focal)
            partners = set(
                proposals.loc[proposals.barcode1 == focal, "barcode2"]
            ) | set(proposals.loc[proposals.barcode2 == focal, "barcode1"])
            alternatives = set(state[alias.index(other)] for other in partners)
            source = raw[i, a:z]
            kernels = np.stack(
                [block_transfer(source[lo:hi], phase[lo:hi]) for lo, hi in units]
            )
            full, single = omission_scores(kernels, bridges, initial[a])
            full = collapse(full)
            delta = np.max(np.abs(full - full.max() - saved[i, row.Index]))
            max_error = max(max_error, delta)
            assert delta < 1e-6
            single = collapse(single)
            for alt in alternatives:
                own = state[i]
                base = full[own] - full[alt]
                one = single[:, own] - single[:, alt]
                first = int(np.argmin(one))
                # Among remaining units, find the worst second after the worst first.
                replaced = kernels.copy()
                replaced[first] = bridges[first]
                _, two = omission_scores(replaced, bridges, initial[a])
                two = collapse(two)
                second = int(np.argmin(two[:, own] - two[:, alt]))
                val = two[second, own] - two[second, alt]
                # Verify a real double omission by a direct site-level forward pass.
                if focal == min(set(proposals.barcode1) | set(proposals.barcode2)):
                    blank = source.copy()
                    for u in (first, second):
                        lo, hi = units[u]
                        blank[lo:hi] = 0
                    check = collapse(_phase_scores(blank, trans[a : z - 1], initial[a]))
                    np.testing.assert_allclose(
                        check[own] - check[alt], val, rtol=0, atol=3e-7
                    )
                    forward_checks += 1

                record = dict(
                    region=row.segment_id,
                    barcode=focal,
                    state=labels[own],
                    alternative=labels[alt],
                    units=len(units),
                    full=base,
                    one=min(base, one[first]),
                    two=min(base, one[first], val),
                    first=unit_labels[first],
                    second=unit_labels[second],
                )
                sides.append(record)
                audits[focal, alt] = record
        for p in proposals.itertuples():
            f, g = p.barcode1, p.barcode2
            left = audits[f, state[alias.index(g)]]
            right = audits[g, state[alias.index(f)]]
            rows.append(
                dict(
                    region=row.segment_id,
                    chrom=row.chromosome,
                    start=row.start,
                    end=row.end,
                    barcode1=f,
                    barcode2=g,
                    state1=left["state"],
                    state2=right["state"],
                    **{
                        key: min(left[key], right[key])
                        for key in ["full", "one", "two"]
                    },
                )
            )
    table = pd.DataFrame(rows)
    pd.DataFrame(sides).to_csv(out / "barcode-scores.tsv", sep="\t", index=False)
    table.to_csv(out / "contrast-scores.tsv", sep="\t", index=False)
    group = truth.loc[bc, "reviewed_six"].to_numpy()
    truthgraph = group[:, None] != group[None, :]
    summaries = []
    groups = []
    regions = []
    for level, cut in [
        ("original", None),
        ("directional", 1e-7),
        ("LR10", np.log(10.0)),
    ]:
        for key in ["baseline"] if cut is None else ["full", "one", "two"]:
            kept = table if cut is None else table[table[key] > cut]
            graph = np.zeros((len(alias), len(alias)), bool)
            for p in kept.itertuples():
                i, j = alias.index(p.barcode1), alias.index(p.barcode2)
                graph[i, j] = graph[j, i] = True
            fit = color(graph, seconds=30)
            assert fit["certified"] and fit["complete"]
            for barcode, opts in zip(alias, fit["possible"]):
                groups.append((level, key, barcode, ",".join(map(str, opts))))
            for sid, t in table.groupby("region"):
                sub = kept[kept.region == sid]
                within = sum(
                    group[alias.index(i)] == group[alias.index(j)]
                    for i, j in zip(sub.barcode1, sub.barcode2)
                )
                regions.append((level, key, sid, len(t), len(sub), within))

            g4 = set(np.array(alias)[group == "G4"])
            summaries.append(
                dict(
                    rule=level,
                    omission=key,
                    regions=kept.region.nunique(),
                    regional_edges=len(kept),
                    groups=fit["minimum"],
                    ambiguous=sum(len(v) != 1 for v in fit["possible"]),
                    between=int(np.triu(graph & truthgraph, 1).sum()),
                    within=int(np.triu(graph & ~truthgraph, 1).sum()),
                    B03=focal_edges(kept, "D009.S008", "B03", g4),
                    B15=focal_edges(kept, "D009.S004", "B15", g4),
                    B07=focal_edges(
                        kept, "D017.S002", "B07", set(np.array(alias)[group == "G2"])
                    ),
                )
            )
    pd.DataFrame(
        regions,
        columns=["rule", "omission", "region", "original", "kept", "within_reviewed"],
    ).to_csv(out / "regions.tsv", sep="\t", index=False)
    pd.DataFrame(
        groups, columns=["rule", "omission", "barcode", "possible_colors"]
    ).to_csv(out / "groups.tsv", sep="\t", index=False)
    summary = pd.DataFrame(summaries)
    summary.to_csv(out / "summary.tsv", sep="\t", index=False)
    if verify:
        pd.testing.assert_frame_equal(
            summary, pd.read_csv(baseline / "constraints.tsv", sep="\t")
        )
    print(summary.to_string(index=False))
    timing = dict(
        seconds=perf_counter() - start,
        direct_omission_checks=forward_checks,
        max_baseline_error=max_error,
    )
    (out / "checks.json").write_text(json.dumps(timing, indent=2) + "\n")
    print(timing)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--annotation", type=Path, default=Path(".preprocessing/resources/genes")
    )
    parser.add_argument("--check-baseline", action="store_true")
    args = parser.parse_args()
    main(args.run, args.out, args.annotation, args.check_baseline)
