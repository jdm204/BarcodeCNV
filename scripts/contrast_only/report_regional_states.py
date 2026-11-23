"""Render the frozen multi-state experiment and its state and grouping comparisons."""

import argparse
import base64
import html
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from run import ARCHIVES, write_json

from barcodecnv import api


def measure_calls(folder, archive, control, old_groups, calls):
    labels = list(
        dict.fromkeys(
            f"{max(s.h1, s.h2)}+{min(s.h1, s.h2)}"
            if calls.kind == "dual"
            else str(s.total_cn)
            for s in calls.model.states
        )
    )
    keys = [
        f"{max(s.h1, s.h2)}+{min(s.h1, s.h2)}"
        if calls.kind == "dual"
        else str(s.total_cn)
        for s in calls.model.states
    ]
    prior = np.array(
        [
            sum(p for k, p in zip(keys, calls.model.initial) if k == key)
            for key in labels
        ]
    )
    raw = np.load(archive / "region-evidence.npz")["likelihoods"]
    candidate = folder / "ase-region-evidence.npz"
    x = np.load(candidate)["likelihoods"] if candidate.exists() else raw

    def states(y, groups):
        modal = np.full(y.shape[:2], -1, dtype=int)
        for label in set(groups) - {0}:
            ids = groups == label
            modal[ids] = (y[ids].sum(0) + np.log(prior)).argmax(1)
        return modal

    before = states(raw, old_groups)
    ids = [f"R{i + 1:03d}" for i in range(raw.shape[1])]
    known = control.pivot(
        index="barcode", columns="region_id", values="clone_state"
    ).loc[list(calls.barcodes), ids]
    np.testing.assert_array_equal(np.array(labels)[before], known.to_numpy())
    result = {}
    for version in ("direct", "peer", "persistent"):
        target = (
            pd.read_csv(folder / f"{version}-groups.tsv", sep="\t")
            .set_index("barcode")
            .loc[list(calls.barcodes)]
            .group.to_numpy()
        )
        after = states(x, target)
        use = after >= 0
        result[version] = dict(
            compared=int(use.sum()),
            withheld=int((~use).sum()),
            changed=int((before[use] != after[use]).sum()),
        )
    return result


def sections(root):
    folder = root / "ase-rbl1-dual"
    t = pd.read_csv(folder / "direct-regions.tsv", sep="\t")
    states = pd.read_csv(folder / "direct-states.tsv", sep="\t")
    contrast = pd.read_csv(folder / "direct-contrasts.tsv", sep="\t")
    prior = pd.read_csv(root / "rbl1-dual/direct-regions.tsv", sep="\t").set_index(
        "segment"
    )
    blocks = []
    for row in t[t.separated_pairs > 0].itertuples():
        before = prior.loc[row.segment]
        sides = states[states.segment == row.segment].sort_values("alias")
        pairs = contrast[contrast.segment == row.segment]
        groups = sides.groupby("credible_states_95").alias.agg(", ".join).reset_index()
        groups.columns = ["95% credible state set", "Barcodes"]
        groups.iloc[:, 0] = [
            " or ".join(json.loads(v)) or "Unresolved" for v in groups.iloc[:, 0]
        ]
        caption = f"{row.chromosome} {row.start / 1e6:.2f}–{row.end / 1e6:.2f} Mb · {row.modal_occupied} states most probable · {row.separated_pairs} separated pairs"
        blocks.append(
            f"<details><summary>{html.escape(caption)}</summary><p>Posterior sampled fractions for one, two and at least three occupied states: {row.probability_one:.3f}, {row.probability_two:.3f}, {row.probability_three_or_more:.3f}. Original fit: {int(before.separated_pairs)} separated pairs. The ASE fit separates {int(pairs.same_reference_group.sum())} pairs within reviewed clones here.</p>{groups.to_html(index=False)}<details><summary>Separated barcode pairs</summary>{pairs[['first_alias', 'second_alias', 'probability_different', 'same_reference_group']].to_html(index=False)}</details></details>"
        )
    return "".join(blocks)


def chr11_figure(root):
    folder = root / "ase-rbl1-dual"
    with np.load(folder / "direct-posterior.npz") as f:
        regions = pd.read_csv(folder / "direct-regions.tsv", sep="\t")
        index = regions.index[
            (regions.chromosome == "chr11") & (regions.start == 85867006)
        ].item()
        pp = f["state_probability"][index]
        labels = f["states"]
        barcodes = f["barcodes"]
    states = pd.read_csv(folder / "direct-states.tsv", sep="\t")
    names = (
        states[states.segment == regions.segment.iat[index]]
        .set_index("barcode")
        .loc[barcodes]
        .alias.to_numpy()
    )
    chosen = np.flatnonzero(pp.max(0) > 0.01)
    fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
    order = np.argsort(names)
    bottom = np.zeros(len(names))
    colors = plt.get_cmap("tab10")
    for count, s in enumerate(chosen):
        values = pp[order, s]
        ax.bar(
            np.arange(len(order)),
            values,
            bottom=bottom,
            label=labels[s],
            color=colors(count),
        )
        bottom += values
    if np.max(1 - bottom) > 0.001:
        ax.bar(
            np.arange(len(order)),
            1 - bottom,
            bottom=bottom,
            color="#cccccc",
            label="Other states",
        )
    ax.set_xticks(np.arange(len(order)), names[order], rotation=45, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("State probability")
    ax.set_title(
        "RBL1 chr11, 85.87–117.27 Mb · gene-level ASE model", loc="left", fontsize=12
    )
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    fig.savefig(root / "chr11-states.png", dpi=150)
    plt.close(fig)
    return base64.b64encode((root / "chr11-states.png").read_bytes()).decode("ascii")


def report(root, source):
    info = {}
    table = []
    for mode, arch in ARCHIVES.items():
        arc = source / arch
        gates = source / "baseline-gates-20261119"
        base = json.loads((gates / f"{mode}-archive.json").read_text())
        calls = api.load_result(arc / "result")
        old = (
            pd.read_csv(
                arc / (base["selector"] + "-" + base["method"]) / "groups.tsv", sep="\t"
            )
            .set_index("barcode")
            .loc[list(calls.barcodes)]
            .group.to_numpy()
        )
        control = pd.read_csv(
            gates / f"{mode}-calls/barcode-states.tsv.gz",
            sep="\t",
            dtype={"clone_state": str},
        )
        for dirname in [mode] + (["ase-" + mode] if mode.endswith("dual") else []):
            folder = root / dirname
            trial = json.loads((folder / "summary.json").read_text())
            changes = measure_calls(folder, arc, control, old, calls)
            info[dirname] = dict(fit=trial, conditional_calls=changes)
            for version in ("direct", "peer"):
                f = trial[version]
                table.append(
                    dict(
                        dataset=dirname,
                        model=version,
                        groups=f["groups"],
                        placed=f["placed"],
                        regions=f["informative_regions"],
                        between_reference=f["cross_reference_edges"],
                        within_reference=f["within_reference_edges"],
                        changed_conditional_calls=changes[version]["changed"],
                        assessed_calls=changes[version]["compared"],
                    )
                )
    sim = json.loads((root / "simulation.json").read_text())
    channels = json.loads((root / "rbl1-dual/channels.json").read_text())
    checks = {
        mode: json.loads((root / mode / "sampling-check.json").read_text())
        for mode in ARCHIVES
    }
    standard = np.load(root / "ase-rbl1-dual/direct-posterior.npz")
    fine = np.load(root / "ase64-rbl1-dual/direct-posterior.npz")
    kernel_check = dict(
        equal_genome_edges=np.array_equal(
            standard["edges"].any(0), fine["edges"].any(0)
        ),
        changed_region_pair_edges=int(
            np.triu(standard["edges"] != fine["edges"], 1).sum()
        ),
    )
    write_json(
        root / "evaluation.json",
        dict(
            cohorts=info,
            simulation=sim,
            channels=channels,
            sampling=checks,
            ase_quadrature=kernel_check,
        ),
    )
    caption = "<p>RBL1 uses the reviewed five-group partition for the evaluation columns. Watermelon uses the historical three-group comparator; its frozen clone-profile baseline also has three groups with different membership. All grouping and state inference precedes these comparisons. Withheld barcode assignments are excluded from conditional call comparisons.</p>"
    overview = pd.DataFrame(table)
    overview.to_csv(root / "benchmark.tsv", sep="\t", index=False)
    title = "Regional copy states on fixed joint cuts"
    intro = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>
<style>body{{font:16px/1.5 system-ui;color:#1d3038;max-width:76rem;margin:auto;padding:1.5rem}}summary{{cursor:pointer;padding:.5rem 0}}details{{border-top:1px solid #ccd5d2}}.scroll,details{{overflow:auto}}th,td{{text-align:left;padding:.4rem;font-size:.9rem}}tr:nth-child(even){{background:#f0f4f3}}</style><h1>{title}</h1>
<p>The regional model infers occupied copy states and credible state sets for individual barcodes. Only positive local evidence of a difference can impose a separation. The peer model borrows from barcode groups estimated on other chromosomes; each member can carry a distinct regional state.</p>
<h2>Grouping and conditional calls</h2>{caption}<div class="scroll">{overview.to_html(index=False)}</div>
<h2>RBL1 dual regions after gene-level ASE modeling</h2><p>Regions below contain at least one pair separated in both sampling chains at posterior probability ≥0.99. Coordinates are tested joint-cut spans. Haplotype copy states give the larger and smaller copy numbers. Each entry reports the full-data regional evidence with a 3% gene-level ASE prior. These are candidate subclonal differences. The reviewed within-clone comparisons identify disagreements for inspection.</p>"""
    (root / "report.html").write_text(
        intro
        + f'<figure style="margin:1rem 0"><img alt="Barcode state probabilities at the B05 chr11 event" style="max-width:100%;height:auto" src="data:image/png;base64,{chr11_figure(root)}"></figure>'
        + sections(root)
        + "</html>"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--results", type=Path, default=Path("benchmarks/results"))
    args = p.parse_args()
    report(args.root, args.results)
