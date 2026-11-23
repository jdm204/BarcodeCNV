"""Benchmark contrast discovery and constraint grouping on frozen whole-genome joint cuts."""

import argparse
import html
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from evidence import cell_scores, load_evidence
from partition import partition
from scan import depth_strata, permute, scan, split_cells
from scipy.stats import beta

ARCHIVES = {
    "rbl1-dual": "rbl1-genome-include-dual-20261117",
    "rbl1-counts": "rbl1-genome-include-counts-20261117",
    "watermelon-dual": "watermelon-genome-unified-dual-20261117",
}


def write_json(p, data):
    p.write_text(json.dumps(data, indent=2, default=lambda x: x.item()) + "\n")


def compare(table, reference):
    joined = table.join(reference, on="barcode", validate="one_to_one")
    if joined.reference.isna().any():
        raise ValueError("barcode sets differ")
    known = joined.group.to_numpy() > 0
    ix = np.triu(known[:, None] & known[None, :], 1)
    prediction = joined.group.to_numpy()
    ref = joined.reference.to_numpy()
    same = prediction[:, None] == prediction
    truth = ref[:, None] == ref
    return dict(
        resolved=int(known.sum()),
        total=len(known),
        compared_pairs=int(ix.sum()),
        false_merges=int((ix & same & ~truth).sum()),
        false_splits=int((ix & ~same & truth).sum()),
    )


def clonal_controls(x, w, labels, fold, strata, rng, cutoff, reps, meta):
    false, stress_false = 0, 0
    for _ in range(reps):
        shuffled = permute(labels, strata, rng)
        false += scan(x, w, shuffled, fold, len(set(labels)))[0].max() > cutoff
        # One strongly barcode-specific gene per channel, on a clonal background.
        # Putting the artifact into one panel bounds even an arbitrarily deep single gene.
        perturbed = x.copy()
        b = rng.choice(np.flatnonzero(np.bincount(shuffled) >= 4))
        target = shuffled == b
        for _, rows in meta.groupby("evidence"):
            r, panel = rng.choice(rows.index), rng.integers(2)
            perturbed[r, panel, target] += 8 * np.sqrt(w[r, panel, target])
        stress_false += (
            scan(perturbed, w, shuffled, fold, len(set(labels)))[0].max() > cutoff
        )

    def stats(k):
        return dict(
            any_false_contrast=int(k),
            trials=reps,
            fraction=float(k / reps),
            ci95=[
                0 if not k else beta.ppf(0.025, k, reps - k + 1),
                1 if k == reps else beta.ppf(0.975, k + 1, reps - k),
            ],
        )

    return dict(
        depth_matched_permutations=stats(false),
        single_gene_artifacts=stats(stress_false),
    )


def evaluate(dataset, archive, base, out, reps, seed):
    start = perf_counter()
    bundle, meta, resid, info = load_evidence(
        archive, base / f"{dataset}-calls/genes-by-region.tsv.gz"
    )
    x, w = cell_scores(resid, info)
    labels, barcodes = bundle.membership, np.array(bundle.barcodes)
    n = len(barcodes)
    children = np.random.SeedSequence(seed).spawn(4)
    folds = split_cells(labels, np.random.default_rng(children[0]))
    strata = depth_strata(bundle.libraries, folds)
    score, side = scan(x, w, labels, folds, n)
    rng = np.random.default_rng(children[1])
    maxima = np.array(
        [
            scan(x, w, permute(labels, strata, rng), folds, n)[0].max()
            for _ in range(reps)
        ]
    )
    fwer_p = (1 + (maxima[:, None] >= score).sum(0)) / (reps + 1)
    accepted = (score > 0) & (fwer_p <= 0.05)
    cutoff = np.sort(maxima)[reps - int(np.floor(0.05 * (reps + 1)))]
    fit = partition(side[accepted], n)
    fit_seconds = perf_counter() - start
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "partition.json", fit)
    assignments = pd.DataFrame(
        dict(
            barcode=barcodes,
            group=[v[0] if len(v) == 1 else 0 for v in fit["possible"]],
            compatible_groups=[",".join(map(str, v)) for v in fit["possible"]],
        )
    )
    assignments.to_csv(out / "groups.tsv", sep="\t", index=False)
    features = meta
    meta = pd.concat(
        [
            features.assign(proposal=p, feature=features.index)
            for p in ("two_levels", "lower_singleton", "higher_singleton")
        ],
        ignore_index=True,
    )
    # Reciprocal proposals can describe the identical biological contrast.
    # Keep the stronger duplicate of the same feature and ternary barcode split.
    seen = set()
    for i in np.argsort(-score, kind="stable"):
        key = (meta.feature[i], side[i].tobytes())
        if accepted[i] and key in seen:
            accepted[i] = False
        elif accepted[i]:
            seen.add(key)
    meta = meta.assign(statistic=score, genome_adjusted_p=fwer_p, accepted=accepted)
    meta.to_csv(out / "screen.tsv", sep="\t", index=False)
    records = []
    for i, row in meta[accepted].iterrows():
        obs = side[i]
        contrast = row.to_dict()
        for k, key in [(-1, "lower"), (1, "higher"), (0, "unresolved")]:
            contrast[key] = json.dumps(barcodes[obs == k].tolist())
            if k:
                cells = obs[labels] == k
                contrast[key + "_effect"] = (
                    resid[row.feature][:, cells].sum()
                    / info[row.feature][:, cells].sum()
                )
        records.append(contrast)
    columns = [
        *meta.columns,
        "lower",
        "lower_effect",
        "higher",
        "higher_effect",
        "unresolved",
    ]
    contrasts = pd.DataFrame(records, columns=columns)
    contrasts.to_csv(out / "contrasts.tsv", sep="\t", index=False)
    tests = clonal_controls(
        x,
        w,
        labels,
        folds,
        strata,
        np.random.default_rng(children[2]),
        cutoff,
        reps,
        features,
    )
    archived = json.loads((base / f"{dataset}-archive.json").read_text())
    filtered = (
        archive / (archived["selector"] + "-" + archived["method"]) / "groups.tsv"
    )
    ref = pd.read_csv(filtered, sep="\t").set_index("barcode").group.rename("reference")
    comparisons = {"frozen_baseline": compare(assignments, ref)}
    aliases = {b: b for b in barcodes}
    if dataset.startswith("rbl1"):
        reviewed = pd.read_csv(
            archive.parent
            / "rbl1-preferred-region-union-20261116/preferred_barcode_partition.tsv",
            sep="\t",
        ).set_index("lineage_barcode")
        aliases.update(reviewed.barcode_alias.to_dict())
        comparisons["reviewed_five"] = compare(
            assignments, reviewed.clone.rename("reference")
        )
    else:
        other = (
            pd.read_csv(archived["review_comparator"]["file"], sep="\t")
            .set_index("barcode")
            .group.rename("reference")
        )
        comparisons["historical_alternative"] = compare(assignments, other)
    result = dict(
        dataset=dataset,
        seed=seed,
        permutations=reps,
        segments=int(len(pd.read_csv(archive / "result/segments.tsv", sep="\t"))),
        tested_channels=len(features),
        contrasts=len(contrasts),
        tested_segments=int(meta.segment.nunique()),
        varying_segments=int(contrasts.segment.nunique()),
        minimum_groups=fit["minimum"],
        separation_edges=fit["edges"],
        fit_seconds=fit_seconds,
        baseline_group_seconds=archived["group_seconds"],
        comparisons=comparisons,
        empirical_genome_cutoff=cutoff,
        controls=tests,
        total_seconds=perf_counter() - start,
    )
    write_json(out / "summary.json", result)
    report_html(out, dataset, contrasts, assignments, aliases, result)
    print(json.dumps(result, default=lambda v: v.item()), flush=True)


def report_html(out, dataset, contrasts, assignments, aliases, result):
    table = contrasts.copy()
    for col in ["lower", "higher", "unresolved"]:
        table[col] = table[col].map(
            lambda v: ", ".join(aliases[b] for b in json.loads(v))
        )
    table = table[
        [
            "chromosome",
            "start",
            "end",
            "evidence",
            "lower",
            "higher",
            "unresolved",
            "lower_effect",
            "higher_effect",
            "genome_adjusted_p",
        ]
    ]
    assignment = assignments.copy()
    assignment.barcode = assignment.barcode.map(aliases)
    title = html.escape(dataset.upper() + " regional contrasts")
    markup = f"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title>
<style>body{{font:16px system-ui;max-width:96rem;margin:2rem auto;padding:0 1rem;color:#182b37}}table{{border-collapse:collapse;font-size:.9rem}}td,th{{padding:.45rem;text-align:left;vertical-align:top;border-bottom:1px solid #ccc}}section{{overflow:auto}}details{{margin:1rem 0}}</style>
<h1>{title}</h1><p>{result["varying_segments"]} joint-cut segments had a replicated regional difference across {len(assignment)} lineage barcodes. Coordinates give the tested span. Expression effects are fractional differences from cohort expression at matched exposure. HF effects are phase-oriented allele-fraction differences from the pooled sites. An HF-only contrast can reflect ASE.</p>
<p>Lower and higher list barcodes whose held-out cell measurements place them on the respective sides. Unresolved barcodes impose no separation for this region. Adjusted p values use the maximum statistic across the genome and both channels in each depth-matched label permutation.</p>
<section>{table.to_html(index=False, float_format=lambda x: f"{x:.3g}") if len(table) else "<p>No regional contrasts passed.</p>"}</section>
<details><summary>Barcode assignments</summary><p>Group 0 denotes an unresolved assignment. Compatible groups are relative to the mutually separated anchor barcodes.</p>{assignment.to_html(index=False)}</details>"""
    (out / "report.html").write_text(markup)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=ARCHIVES)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=Path("benchmarks/results"))
    parser.add_argument("--permutations", type=int, default=199)
    parser.add_argument("--seed", type=int, default=41001)
    args = parser.parse_args()
    if args.permutations < 19:
        parser.error("at least 19 permutations are needed to resolve a 0.05 tail")
    evaluate(
        args.dataset,
        args.results / ARCHIVES[args.dataset],
        args.results / "baseline-gates-20261119",
        args.out,
        args.permutations,
        args.seed,
    )
