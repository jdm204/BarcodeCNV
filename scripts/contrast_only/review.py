"""Compare held-out splits and conditional calls, and write the lineage review report."""

import argparse
import ast
import base64
import html
import itertools
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from partition import partition
from plot import plot_rbl1
from run import ARCHIVES, write_json

from barcodecnv import api
from barcodecnv.region_states import RegionStateEvidence
from barcodecnv.stages import CountsCloneGroupingResult, DualCloneGroupingResult


def state_comparison(archive, baseline, groups):
    calls = api.load_result(archive / "result")
    keys = [
        f"{max(v.h1, v.h2)}+{min(v.h1, v.h2)}"
        if calls.kind == "dual"
        else str(v.total_cn)
        for v in calls.model.states
    ]
    segments = list(calls.segments.itertuples())
    with np.load(archive / "region-evidence.npz") as f:
        e = RegionStateEvidence(
            barcodes=calls.barcodes,
            state_labels=tuple(dict.fromkeys(keys)),
            chromosomes=[s.chromosome for s in segments],
            starts=[s.start for s in segments],
            ends=[s.end for s in segments],
            marker_starts=[s.marker_indices[0] for s in segments],
            marker_stops=[s.marker_indices[-1] + 1 for s in segments],
            log_likelihoods=f["likelihoods"],
        )
    cls = DualCloneGroupingResult if calls.kind == "dual" else CountsCloneGroupingResult
    g = groups.set_index("barcode").loc[list(calls.barcodes), "group"].to_numpy()
    fit = cls(
        calls=replace(calls, state_evidence=e),
        groups=g,
        method="contrast_only",
        support=np.full(len(g), np.nan),
    )
    new = api.call_clone_states(fit).members_table()
    old = pd.read_csv(
        baseline / "barcode-states.tsv.gz", sep="\t", dtype={"clone_state": str}
    )
    merged = new[new.group > 0].merge(
        old[["barcode", "region_id", "clone_state"]],
        on=["barcode", "region_id"],
        validate="one_to_one",
        suffixes=("_new", "_baseline"),
    )
    assert len(merged) == (g > 0).sum() * len(segments)
    return dict(
        compared=len(merged),
        changed=int((merged.clone_state_new != merged.clone_state_baseline).sum()),
        withheld=len(old) - len(merged),
    )


def edges(t):
    pairs = set()
    for row in t.itertuples():
        pairs.update(
            tuple(sorted((a, b)))
            for a, b in itertools.product(json.loads(row.lower), json.loads(row.higher))
        )
    return pairs


def archived_screen(results, dest):
    original = results / "rbl1-joint-cuts-all-segments-20261119"
    m = json.loads((original / "raw-fit.json").read_text())["metadata"]
    groups = pd.read_csv(original / "groups-labelled.tsv", sep="\t")
    local = pd.read_csv(original / "local-contrasts.tsv", sep="\t")
    assert len(set(m["local_history"][0]["groups"])) == 1
    signs = []
    rows = []
    for key, pair in local[local.accepted].groupby(
        ["round", "candidate", "left", "right", "span_source"]
    ):
        assert set(pair.train_half) == {0, 1}
        r = pair.iloc[0]
        a, b = ast.literal_eval(r.left), ast.literal_eval(r.right)
        if r.direction > 0:
            a, b = b, a
        x = np.zeros(len(groups), int)
        x[list(a)] = -1
        x[list(b)] = 1
        signs.append(x)
        region = m["local_intervals"][key[1]]
        rows.append(
            dict(
                chromosome=r.chromosome,
                segment_start=region["start"],
                segment_end=region["end"],
                validated_overlap_start=int(pair.start.max()),
                validated_overlap_end=int(pair.end.min()),
                lower=", ".join(groups.alias[x < 0]),
                higher=", ".join(groups.alias[x > 0]),
                weaker_heldout_score=pair.test_score.min(),
                weaker_after_three_genes=pair.after3.min(),
            )
        )
    fit = partition(signs, len(groups))
    z = np.array([v[0] if len(v) == 1 else 0 for v in fit["possible"]])
    diff = np.count_nonzero(
        np.triu(
            (z[:, None] == z)
            != (groups.reviewed.to_numpy()[:, None] == groups.reviewed.to_numpy()),
            1,
        )
    )
    info = dict(
        contrasts=len(signs),
        minimum_groups=fit["minimum"],
        resolved=int((z > 0).sum()),
        edges=fit["edges"],
        discordant_pairs=diff,
    )
    table = pd.DataFrame(rows)
    table.to_csv(dest / "archived-contrasts.tsv", sep="\t", index=False)
    return info, table


def digest(dataset, results, root):
    here = root / "replicated" / dataset
    other = root / "second-split" / dataset
    first = json.loads((here / "summary.json").read_text())
    second = json.loads((other / "summary.json").read_text())
    base = results / "baseline-gates-20261119"
    archive = results / ARCHIVES[dataset]
    t = pd.read_csv(here / "contrasts.tsv", sep="\t")
    u = pd.read_csv(other / "contrasts.tsv", sep="\t")
    groups = pd.read_csv(here / "groups.tsv", sep="\t")
    membership = groups.set_index("barcode").group
    if dataset.startswith("rbl1"):
        reviewed = pd.read_csv(
            results
            / "rbl1-preferred-region-union-20261116/preferred_barcode_partition.tsv",
            sep="\t",
        ).set_index("lineage_barcode")
        ref = reviewed.clone
        alias = reviewed.barcode_alias.to_dict()
    else:
        previous = json.loads((base / "watermelon-dual-archive.json").read_text())
        ref = (
            pd.read_csv(previous["review_comparator"]["file"], sep="\t")
            .set_index("barcode")
            .group
        )
        alias = {b: f"W{i:03d}" for i, b in enumerate(sorted(membership.index), 1)}
    e1, e2 = edges(t), edges(u)
    errors = []
    for r in t.itertuples():
        for a, b in itertools.product(json.loads(r.lower), json.loads(r.higher)):
            if ref[a] == ref[b]:
                errors.append(
                    dict(
                        segment=r.segment,
                        chromosome=r.chromosome,
                        start=r.start,
                        end=r.end,
                        evidence=r.evidence,
                        lower=alias[a],
                        higher=alias[b],
                        reference_group=ref[a],
                    )
                )
    pd.DataFrame(
        errors,
        columns=[
            "segment",
            "chromosome",
            "start",
            "end",
            "evidence",
            "lower",
            "higher",
            "reference_group",
        ],
    ).to_csv(here / "discordant-constraints.tsv", sep="\t", index=False)
    true = {
        (a, b)
        for a, b in itertools.combinations(sorted(membership.index), 2)
        if ref[a] != ref[b]
    }
    stats = dict(
        regions_both=len(set(t.segment) & set(u.segment)),
        regions_either=len(set(t.segment) | set(u.segment)),
        edges_both=len(e1 & e2),
        first_edges=len(e1),
        direct_disagreements=len(e1 - true),
        second_edges=len(e2),
        second_direct_disagreements=len(e2 - true),
        possible_reference_separations=len(true),
        recovered_reference_separations=len(e1 & true),
        states=state_comparison(archive, base / (dataset + "-calls"), groups),
    )
    summary = dict(
        primary=first,
        second_cell_split=second,
        checks=stats,
        mixed_control=json.loads((here / "mixed-control.json").read_text()),
    )
    name = "reviewed_five" if dataset.startswith("rbl1") else "historical_alternative"
    p = first["comparisons"][name]
    blocks = [
        f"<h2>{html.escape(dataset.upper())}</h2><p>{first['varying_segments']} varying segments, {first['minimum_groups']} groups required, {p['resolved']} of {p['total']} barcodes uniquely placed. {stats['regions_both']} of {stats['regions_either']} segments seen across the two cell splits appeared in both. Open a region for the barcode identities and the measurements supporting each side.</p>"
    ]
    both = pd.concat(
        [t.assign(cell_split="First"), u.assign(cell_split="Second")], ignore_index=True
    )
    stability = []
    for segment, ts in both.groupby("segment", sort=True):
        r = ts.iloc[0]
        channels = " + ".join(ts.evidence.unique())
        directed = {}
        for split in ("First", "Second"):
            directed[split] = {
                (v.evidence, lo, hi)
                for v in ts[ts.cell_split == split].itertuples()
                for lo in json.loads(v.lower)
                for hi in json.loads(v.higher)
            }
        replicated = directed["First"] & directed["Second"]
        pairs = len({(a, b) for _, a, b in replicated})
        split_label = (
            "both cell splits"
            if ts.cell_split.nunique() == 2
            else ts.cell_split.iat[0].lower() + " cell split only"
        )
        stability.append(
            dict(
                segment=segment,
                chromosome=r.chromosome,
                start=r.start,
                end=r.end,
                channels=channels,
                cell_splits=split_label,
                directional_pairs_both=pairs,
            )
        )
        blocks.append(
            f"<details><summary><strong>{r.chromosome} {r.start / 1e6:.2f}–{r.end / 1e6:.2f} Mb</strong> · {channels} · {split_label} · {pairs} repeated barcode pairs</summary>"
        )
        for v in ts.itertuples():
            lower = [alias[b] for b in json.loads(v.lower)]
            higher = [alias[b] for b in json.loads(v.higher)]
            uncertain = [alias[b] for b in json.loads(v.unresolved)]

            def listing(seq):
                return html.escape(", ".join(seq)) or "none"

            unit = (
                "expression relative to the cohort"
                if v.evidence == "expression"
                else "phase-oriented HF relative to pooled sites"
            )
            blocks.append(
                f"<p><b>{v.cell_split} cell split · {v.evidence}</b> · adjusted p {v.genome_adjusted_p:.3g} · {unit}</p><dl><dt>Lower ({v.lower_effect:+.2f})</dt><dd>{listing(lower)}</dd><dt>Higher ({v.higher_effect:+.2f})</dt><dd>{listing(higher)}</dd><dt>Unresolved ({len(uncertain)})</dt><dd>{listing(uncertain)}</dd></dl>"
            )
        blocks.append("</details>")
    pd.DataFrame(stability).to_csv(here / "regional-review.tsv", sep="\t", index=False)
    groups.insert(0, "alias", groups.barcode.map(alias))
    blocks.append(
        "<details><summary>Barcode groups and identity key</summary>"
        + groups.to_html(index=False)
        + "</details>"
    )
    return summary, "".join(blocks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--results", type=Path, default=Path("benchmarks/results"))
    args = parser.parse_args()
    saved, table = archived_screen(args.results, args.output)
    stats = {}
    sections = []
    for dataset in ARCHIVES:
        stats[dataset], section = digest(dataset, args.results, args.output)
        sections.append(section)
    write_json(
        args.output / "comparison.json", dict(archived_screen=saved, cohorts=stats)
    )
    intro = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Subclonal variation across lineage barcodes</title>
<style>body{font:16px/1.5 system-ui;color:#1d3038;max-width:78rem;margin:auto;padding:1.5rem}h2{margin-top:2.3rem}summary{cursor:pointer;padding:.45rem}details{border-top:1px solid #c4cfd1;overflow:auto}dt{font-weight:bold}dd{margin-left:1rem;overflow-wrap:anywhere}td,th{font-size:.86rem;padding:.4rem;text-align:left}table{border-collapse:collapse}tr:nth-child(even){background:#f3f6f3}</style>
<h1>Subclonal variation across lineage barcodes</h1><p>Each region lists an expression or haplotype-fraction (HF) contrast that passed held-out cell checks in at least one fit. Repeated pairs had the same lower and higher barcodes in the same channel under both cell splits. Coordinates give the whole joint-cut segment tested. A region present in both cell splits may have different barcode assignments in the two fits. An HF-only difference can arise from allele-specific expression.</p>
<p>Barcodes on opposite sides must separate. Two barcodes on the same side may differ elsewhere. Unresolved barcodes impose no constraint for that contrast. Group 0 denotes an ambiguous placement. Compatible choices for separate barcodes can depend on one another.</p>"""
    extra = (
        "<h2>RBL1 dual with the archived likelihood contrasts</h2><p>Grouping replay from the previously completed all-segment scan. Nine accepted expression contrasts recover the five reviewed groups. Both held-out directions supported the listed overlap; the wider joint-cut coordinates remain in the downloadable table.</p>"
        + table[
            [
                "chromosome",
                "validated_overlap_start",
                "validated_overlap_end",
                "lower",
                "higher",
            ]
        ].to_html(index=False)
    )
    plot_rbl1(args.output, args.results)
    figure = args.output / "rbl1-contrast-matrix.png"
    if figure.is_file():
        encoded = base64.b64encode(figure.read_bytes()).decode("ascii")
        intro += f'<figure style="margin:1.5rem 0"><img alt="RBL1 dual contrasts by barcode" style="max-width:100%;height:auto" src="data:image/png;base64,{encoded}"><figcaption>Primary cell split. A dot marks a barcode with at least one original opposite partner reproduced in the same direction and evidence channel on the second split. Arrows mark low or high singleton proposals. Regions are in Mb.</figcaption></figure>'
    (args.output / "report.html").write_text(
        intro + "".join(sections) + extra + "</html>"
    )
