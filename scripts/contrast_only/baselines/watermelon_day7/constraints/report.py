# ruff: noqa: E402 -- configure the isolated worker imports before loading the model.
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parents[2] / "scripts/contrast_only"))
from check_gene_omissions import color


def report(mode):
    d = out / mode
    ref = (
        pd.read_csv(
            out.parent
            / "watermelon-genome-unified-dual-20261117/event_filters-genomic_profile/groups-labelled.tsv",
            sep="\t",
        )
        .set_index("barcode_alias")
        .sort_index()
    )
    names = ref.index.tolist()
    t = pd.read_csv(d / "contrasts.tsv", sep="\t")
    kept = t[t.accepted]
    g = np.zeros((len(ref), len(ref)), bool)
    for r in kept.itertuples():
        a, b = names.index(r.barcode1), names.index(r.barcode2)
        g[a, b] = g[b, a] = True
    fit = color(g, seconds=90)
    prev = ref.previous_group.to_numpy()
    info = dict(
        minimum=fit["minimum"],
        certified=fit["certified"],
        complete=fit["complete"],
        aliases=len(names),
        regions=kept.region.nunique(),
        region_pairs=len(kept),
        distinct_pairs=int(g.sum() // 2),
        uninvolved=int((~g.any(axis=1)).sum()),
        uniquely_placed=sum(len(v) == 1 for v in fit["possible"]),
        within_previous_three=int(np.triu(g & (prev[:, None] == prev), 1).sum()),
        anchors=[names[i] for i in fit["anchors"]],
    )
    (d / "constraint-summary.json").write_text(json.dumps(info, indent=2))
    pd.DataFrame(
        {
            "alias": names,
            "previous_group": prev,
            "degree": g.sum(1),
            "possible": fit["possible"],
        }
    ).to_csv(d / "constraint-groups.tsv", sep="\t", index=False)
    print(info, flush=True)


if __name__ == "__main__":
    report(sys.argv[1])
