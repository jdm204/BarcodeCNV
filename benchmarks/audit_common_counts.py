"""Evaluate synchronous copy-number paths under two specified cohort priors.

For count data, conditioning all barcodes on a common copy number makes each
gene's shared scale integral one-dimensional. Sum over the possible CN paths
without factorizing the gene scales from CN. A second calculation retains the
independent barcode chain prior and sums only its synchronous paths. This is a
lower bound on evidence for that unrestricted model, not its full likelihood.
"""

import argparse
import json
import pickle
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import logsumexp

from barcodecnv import DepthOptions, api
from barcodecnv.cohort_reference import SharedReferenceCohortEvidence
from barcodecnv.software_identity import software_identity
from barcodecnv.workspaces import DepthParameters


def synchronous_mass(segments, prior, resets, barcodes):
    with np.errstate(divide="ignore"):
        alpha = barcodes * np.log(prior) + segments[0]
        for emission, r in zip(segments[1:], resets):
            transition = (1 - r) * np.eye(len(prior)) + r * prior
            alpha = (
                logsumexp(alpha[:, None] + barcodes * np.log(transition), axis=0)
                + emission
            )
    return float(logsumexp(alpha))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    meta = json.loads((args.run / "summary.json").read_text())
    if meta["dataset"] != "rbl1-counts" or meta["status"] != "complete":
        raise ValueError("select an evaluated counts-only run")
    with np.load(args.run / "posterior.npz") as saved:
        ix = saved["marker_indices"]
    with (Path(meta["input_run"]) / "worker-meta.pkl").open("rb") as f:
        model = pickle.load(f)["model"]
    prepared = api.load_prepared(
        next(Path(k) for k in meta["input_sha256"] if k.endswith("prepared.h5"))
    )
    data = prepared.bundle.prepared()
    work = SharedReferenceCohortEvidence.from_data(
        data,
        model,
        DepthParameters(**meta["calibration"]),
        DepthOptions(**meta["depth_options"]),
        marker_indices=ix,
    )
    b = len(data.group_ids)
    start = perf_counter()
    common_model = work.common_counts()
    emission = common_model.site_log_likelihood
    fitted = common_model.search(api.SharedBoundaryOptions(search_threads=1))
    cuts, transitions, ok = fitted.cuts, fitted.transitions, fitted.converged
    segments = np.stack([emission[a:z].sum(0) for a, z in zip(cuts, cuts[1:])])
    common = synchronous_mass(segments, model.initial, transitions.resets, 1)
    np.testing.assert_allclose(common, transitions.evidence.sum(), atol=1e-8, rtol=0)
    args.out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        args.out / "common-state.npz",
        marker_indices=ix,
        emission=emission,
        prior=model.initial,
        cuts=cuts,
        resets=transitions.resets,
    )
    record = dict(
        software=software_identity(),
        source=str(args.run.resolve()),
        input_sha256=meta["input_sha256"],
        converged=ok,
        cuts=cuts,
        coordinates=[int(data.grid.end[ix[i - 1]]) for i in cuts[1:-1]],
        common_penalized_score=fitted.score,
        common_null=common_model.component_evidence((0, len(ix)), [])[0],
        synchronous_independent_log_mass=synchronous_mass(
            segments, model.initial, transitions.resets, b
        ),
        synchronous_independent_null=synchronous_mass(
            [emission.sum(0)], model.initial, [], b
        ),
        states=[model.copy_numbers[j] for j in segments.argmax(1)],
        seconds=perf_counter() - start,
    )
    (args.out / "summary.json").write_text(
        json.dumps(record, indent=2, default=lambda a: a.item()) + "\n"
    )
    print(
        {k: v for k, v in record.items() if k not in {"software", "input_sha256"}},
        flush=True,
    )


if __name__ == "__main__":
    main()
