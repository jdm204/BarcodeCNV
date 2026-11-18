"""Run the original synthetic shared-reference challenges through native discovery.

The test suite provides the original simulator and barcode exposures. Store the
prepared observations and resulting available memberships for independent replay.
"""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from barcodecnv import DepthOptions, api
from barcodecnv.software_identity import software_identity
from barcodecnv.workspaces import DepthParameters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "case", choices=["mismatch20", "mismatch60", "subclonal", "rescue"]
    )
    parser.add_argument("out", type=Path)
    parser.add_argument("--profile-reference-edges", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
    from test_reference_depth import _simulate_cohort

    barcodes = {"mismatch20": 20, "mismatch60": 60, "subclonal": 17, "rescue": 12}[
        args.case
    ]
    seed = {"mismatch20": 2020, "mismatch60": 2060, "subclonal": 3001, "rescue": 4001}[
        args.case
    ]
    rng = np.random.default_rng(seed)
    rho = np.full(80, 0.001)
    expected = rho.copy()
    cn = np.full((barcodes, 80), 2)
    exposure = np.full(barcodes, 80_000)
    if args.case.startswith("mismatch"):
        rho[35:38] *= 2.2
    elif args.case == "subclonal":
        expected = rng.uniform(0.0005, 0.002, 80)
        rho = expected.copy()
        corrupt = rng.choice(80, size=24, replace=False)
        rho[corrupt] *= np.exp(
            rng.choice([-1.0, 1.0], size=24) * rng.uniform(1.2, 2.1, 24)
        )
        cn[:7, 25:55] = 3
        exposure = None
    else:
        expected[15:] = 0
        cn[:5, 30:50] = 3
    prepared = _simulate_cohort(rng, cn, rho, expected, exposures=exposure)
    if args.case == "rescue":
        expression = prepared.bundle.expression.tolil()
        expression[75, :] = 0
        prepared = api.prepared_from_bundle(
            replace(prepared.bundle, expression=expression.tocsc())
        )
    args.out.mkdir(parents=True, exist_ok=False)
    prepared.write(args.out / "input.h5")
    report = dict(
        status="running", case=args.case, seed=seed, software=software_identity()
    )
    path = args.out / "comparison.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    model = api.TotalCNModel6States(depth_family="pln")
    result = api.infer_cohort(
        prepared,
        model=model,
        parameters=DepthParameters(0.05),
        depth_options=DepthOptions.cohort_robust(likelihood_threads=1),
        options=api.SharedBoundaryOptions(
            centromeres=(), search_threads=1, focal_candidates=12
        ),
        accelerate_profiles=True,
        profile_reference_edges=args.profile_reference_edges,
        out=args.out / "native",
    )
    [(work, post, _)] = result.domains
    copy = np.asarray(model.copy_numbers)[post.barcode_probabilities.argmax(-1)]
    groups = result.memberships.group.to_numpy()
    truth = cn[:, work.marker_indices]
    split = np.any(cn[:, None] != cn[None, :], axis=-1)
    upper = np.triu(np.ones(split.shape, dtype=bool), 1)
    informative = (groups[:, None] != 0) & (groups[None, :] != 0) & upper
    report.update(
        status="complete",
        converged=result.converged,
        markers=work.marker_indices.tolist(),
        internal_cuts=work.marker_indices[list(post.cuts[1:-1])].tolist(),
        incorrect_barcode_marker_calls=int(np.count_nonzero(copy != truth)),
        assessed_genotypes=int(copy.size),
        unresolved_barcodes=int((groups == 0).sum()),
        wrong_pair_assignments=int(
            np.count_nonzero(
                informative & ((groups[:, None] != groups[None, :]) != split)
            )
        ),
        evaluated_pairs=int(informative.sum()),
    )
    path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
