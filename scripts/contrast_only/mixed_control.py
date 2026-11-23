"""Known regional differences superimposed on depth-matched, resampled real cells."""

import argparse
import json
from pathlib import Path

import numpy as np
from evidence import cell_scores, load_evidence
from run import ARCHIVES, write_json
from scan import depth_strata, permute, scan, split_cells


def challenge(dataset, results, output, reps=100):
    base = results / "baseline-gates-20261119"
    b, meta, resid, info = load_evidence(
        results / ARCHIVES[dataset], base / f"{dataset}-calls/genes-by-region.tsv.gz"
    )
    weighted, precision = cell_scores(resid, info)
    saved = json.loads((output / "summary.json").read_text())
    cutoff = saved["empirical_genome_cutoff"]
    folds = split_cells(
        b.membership,
        np.random.default_rng(np.random.SeedSequence(saved["seed"]).spawn(1)[0]),
    )
    strata = depth_strata(b.libraries, folds)
    rng = np.random.default_rng(912863)
    n = len(b.barcodes)
    stats = dict(
        singleton_detected=0,
        collective_detected=0,
        any_false_pair=0,
        false_pair_at_planted_loci=0,
        any_unplanted_locus=0,
    )
    choices = {}
    for channel, data in meta.groupby("evidence"):
        weight = info[data.index].sum(-1).min(1)
        choices[channel] = data.index[weight >= np.median(weight)].to_numpy()
    for _ in range(reps):
        labels = permute(b.membership, strata, rng)
        ids = rng.permutation(n)
        singleton = ids[0]
        collective = ids[1 : 1 + max(2, n // 4)]
        states = np.zeros(n, int)
        states[singleton] = 1
        states[collective] = 2
        expr = rng.choice(choices["expression"])
        channel = "HF" if "HF" in choices else "expression"
        candidates = [
            j for j in choices[channel] if meta.segment[j] != meta.segment[expr]
        ]
        second = rng.choice(candidates)
        x = weighted.copy()
        # A 50% expression increase or 0.10 oriented allele-fraction shift;
        # injecting into both panels leaves actual depth and residual noise intact.
        for feature, members, shift in (
            (expr, [singleton], 0.5),
            (second, collective, 0.1 if channel == "HF" else 0.5),
        ):
            cells = np.isin(labels, members)
            x[feature, :, cells] += precision[feature, :, cells] * shift
        score, sides = scan(x, precision, labels, folds, n)
        ids = np.flatnonzero(score > cutoff)
        detected = set()
        wrong = False
        planted_wrong = False
        unplanted = False
        for i in ids:
            f = i % len(meta)
            low = np.flatnonzero(sides[i] < 0)
            high = np.flatnonzero(sides[i] > 0)
            bad = np.any(states[low, None] == states[high])
            wrong |= bad
            if f in (expr, second):
                planted_wrong |= bad
                carrier = (states == 1) if f == expr else (states == 2)
                if carrier[high].any() and (~carrier[low]).any():
                    detected.add(f)
            else:
                unplanted = True
        stats["singleton_detected"] += expr in detected
        stats["collective_detected"] += second in detected
        stats["any_false_pair"] += bool(wrong)
        stats["false_pair_at_planted_loci"] += bool(planted_wrong)
        stats["any_unplanted_locus"] += bool(unplanted)
    write_json(output / "mixed-control.json", dict(trials=reps, **stats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=ARCHIVES)
    parser.add_argument("out", type=Path)
    parser.add_argument("--results", type=Path, default=Path("benchmarks/results"))
    args = parser.parse_args()
    challenge(args.dataset, args.results, args.out)
