import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from check_gene_omissions import (
    _gene_islands,
    _phase_scores,
    block_transfer,
    check_control,
    omission_scores,
    spans,
)
from regional_states import fit_region
from scipy.special import logsumexp

from barcodecnv import api
from barcodecnv.loading import read_gene_coordinates


def main(run, out, annotation, verify):
    out.mkdir(parents=True, exist_ok=True)
    baseline = Path(__file__).parent / "baselines/rbl1_molecule"
    truth = pd.read_csv(run / "membership-comparison.tsv", sep="\t").set_index(
        "barcode"
    )
    bc = pd.read_csv(run / "groups.tsv", sep="\t").barcode
    alias = list(truth.loc[bc, "alias"])
    if verify:
        check_control(run, baseline, truth)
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
    return dict(max_error=float(max_error), forward_checks=int(forward_checks))
