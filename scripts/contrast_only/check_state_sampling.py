"""Assess stability of aggregate conclusions to longer, independently seeded chains."""

import argparse
from pathlib import Path

import numpy as np
from regional_states import fit_region
from run import ARCHIVES, write_json
from try_regional_states import color


def main(mode, results, out):
    x = np.load(results / ARCHIVES[mode] / "region-evidence.npz")[
        "likelihoods"
    ].transpose(1, 0, 2)
    saved = np.load(out / "direct-posterior.npz")
    fit = [fit_region(v, draws=2048, seed=609200 + 10 * i) for i, v in enumerate(x)]
    new = np.stack([v[3] for v in fit])
    old = saved["edges"]

    def jaccard(a, b):
        return float((a & b).sum() / max(1, (a | b).sum()))

    a = old.any(0)
    b = new.any(0)
    occ = np.stack([v[0] for v in fit])
    prior_occ = saved["occupied"]
    write_json(
        out / "sampling-check.json",
        dict(
            draws_per_chain=2048,
            seed=609200,
            groups=color(b)["minimum"],
            unique_pairs=int(b.sum() // 2),
            unchanged_genome_pairs=np.array_equal(a, b),
            unique_pairs_overlap=jaccard(a, b),
            per_region_edges_overlap=jaccard(old, new),
            regions_with_changed_modal_occupancy=int(
                (occ.argmax(1) != prior_occ.argmax(1)).sum()
            ),
            regions_with_chain_pair_disagreement_above_point1=int(
                sum(v[4] > 0.1 for v in fit)
            ),
            max_probability_three_or_more_difference=float(
                abs(occ[:, 3:].sum(1) - prior_occ[:, 3:].sum(1)).max()
            ),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=ARCHIVES)
    p.add_argument("out", type=Path)
    p.add_argument("--results", type=Path, default=Path("benchmarks/results"))
    a = p.parse_args()
    main(a.dataset, a.results, a.out)
