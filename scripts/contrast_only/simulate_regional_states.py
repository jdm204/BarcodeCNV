"""Clonal and single-segment three-state controls conditional on a known segmentation."""

import argparse
from pathlib import Path

import numpy as np
from regional_states import fit_region
from run import write_json
from try_regional_states import color, membership

# Total CN and balanced/imbalanced phased allele evidence.
STATES = np.array([(1, 0), (1, 1), (2, 0), (2, 1), (2, 2), (3, 1), (4, 1), (5, 1)])
CN = STATES.sum(1)
AF = np.clip(STATES[:, 0] / CN, 0.02, 0.98)


def observations(rng, z, library, allele_depth, ase=None):
    mu = library[:, None] * CN[None, :] / 2
    counts = rng.poisson(library * CN[z] / 2)
    depth = rng.poisson(allele_depth)
    truth = AF[z].copy()
    if ase is not None:
        truth[ase] = 0.95
    alt = rng.binomial(depth, truth)
    return (
        counts[:, None] * np.log(mu)
        - mu
        + alt[:, None] * np.log(AF)
        + (depth - alt)[:, None] * np.log1p(-AF)
    )


def run(out, reps, draws):
    rng = np.random.default_rng(913642)
    n = 17
    exact = 0
    true_k = 0
    any_wrong = 0
    null_genomes = 0
    ase_genomes = 0
    rescued = 0
    pp = []
    tally = 0
    for rep in range(reps):
        library = np.exp(rng.uniform(np.log(12), np.log(250), n))
        coverage = np.exp(rng.uniform(np.log(8), np.log(120), n))
        # Exactly one variable segment. Three clear dosage classes, including one singleton.
        truth = np.array([1] * 8 + [3] * 8 + [6])
        rng.shuffle(truth)
        x = observations(rng, truth, 4 * library, 4 * coverage)
        p, _, _, edges, _ = fit_region(x, draws=draws, seed=1000 * rep)
        pp.append(float(p[3]))
        true_k += p.argmax() == 3
        fit = color(edges)
        g = membership(fit)
        different = truth[:, None] != truth
        exact += bool((g > 0).all() and np.array_equal(g[:, None] != g, different))
        any_wrong += bool((edges & ~different).any())
        # Test whether peers supported elsewhere can still accommodate an event unique to this segment.
        _, _, _, peer, _ = fit_region(
            x, np.ones(n, int), draws=draws, seed=1000 * rep + 2
        )
        single = np.flatnonzero(truth == 6)[0]
        rescued += bool(peer[single].any())
        quiet = True
        for region in range(20):
            shared = np.full(n, rng.choice([1, 1, 1, 2, 3, 4]))
            y = observations(rng, shared, library, coverage)
            _, _, _, e, _ = fit_region(
                y, draws=draws, seed=1000 * rep + 10 + 2 * region
            )
            quiet &= not e.any()
            tally += bool(e.any())
        null_genomes += not quiet
        y = observations(rng, np.ones(n, int), library, coverage, ase=rng.integers(n))
        ase_genomes += bool(fit_region(y, draws=draws, seed=1000 * rep + 90)[3].any())
    write_json(
        out,
        dict(
            replicates=reps,
            draws_per_chain=draws,
            clonal_segments_per_genome=20,
            clonal_genomes_any_edge=int(null_genomes),
            clonal_segments_any_edge=int(tally),
            balanced_clonal_segment_with_artificial_ASE_any_edge=int(ase_genomes),
            three_state_modal_K_correct=int(true_k),
            three_state_exact_groups=int(exact),
            three_state_any_false_edge=int(any_wrong),
            three_state_median_probability_K3=float(np.median(pp)),
            singleton_separated_despite_supplied_common_peer_group=int(rescued),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--replicates", type=int, default=100)
    p.add_argument("--draws", type=int, default=512)
    a = p.parse_args()
    run(a.out, a.replicates, a.draws)
