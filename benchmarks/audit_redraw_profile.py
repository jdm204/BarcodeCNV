"""Compare normalized state-frequency profiles on common-CN candidate cuts.

The null, the full common-model geometry, and all single-cut reductions are
evaluated with each original reference start and the common-trajectory start.
No review labels are inputs. Cut/reset and frequency penalties enter once.
"""

import argparse
import hashlib
import json
import pickle
import shutil
from copy import copy
from pathlib import Path
from time import perf_counter

import numpy as np

from barcodecnv import DepthOptions, api
from barcodecnv.cohort_reference import SharedReferenceCohortEvidence
from barcodecnv.cohort_variational import ConditionalPhaseEvidence
from barcodecnv.segment_frequencies import refit_frequencies
from barcodecnv.software_identity import software_identity
from barcodecnv.workspaces import DepthParameters


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("common", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--strength", type=float, default=1.0)
    args = ap.parse_args()
    meta = json.loads((args.common / "summary.json").read_text())
    source = Path(meta["source"])
    run = json.loads((source / "summary.json").read_text())
    hashes = dict(run["input_sha256"])
    artifact = args.common / "common-state.npz"
    with artifact.open("rb") as f:
        hashes[str(artifact.resolve())] = hashlib.file_digest(f, "sha256").hexdigest()
    for name, expected in hashes.items():
        with Path(name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"changed input {name}")
    prepared = api.load_prepared(
        next(Path(k) for k in hashes if k.endswith("prepared.h5"))
    )
    data = prepared.bundle.prepared()
    model = pickle.loads((Path(run["input_run"]) / "worker-meta.pkl").read_bytes())[
        "model"
    ]
    with np.load(artifact) as a:
        ix = a["marker_indices"]
        original = tuple(a["cuts"])
        reset_by_cut = dict(zip(original[1:-1], a["resets"]))
        common = ConditionalPhaseEvidence(
            a["emission"][None, None], model.initial, np.zeros(1)
        )
    w = SharedReferenceCohortEvidence.from_data(
        data,
        model,
        DepthParameters(**run["calibration"]),
        DepthOptions(**run["depth_options"]),
        marker_indices=ix,
    )
    opts = api.SharedBoundaryOptions(search_threads=1)
    geometries = list(
        dict.fromkeys(
            [
                (0, len(ix)),
                original,
                *[
                    original[:j] + original[j + 1 :]
                    for j in range(1, len(original) - 1)
                ],
            ]
        )
    )
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, args.out / "runner.py")
    shutil.copytree(
        Path(__file__).resolve().parents[1] / "src/barcodecnv",
        args.out / "source/barcodecnv",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    info = dict(
        software=software_identity(),
        input_sha256=hashes,
        strength=args.strength,
        common_source=str(args.common.resolve()),
        boundary_penalty=opts.boundary_penalty,
        reset_prior=opts.reset_prior,
        trials=[],
        status="running",
    )
    manifest = args.out / "summary.json"

    def checkpoint():
        pending = manifest.with_suffix(".tmp")
        pending.write_text(
            json.dumps(info, indent=2, default=lambda a: a.item()) + "\n"
        )
        pending.replace(manifest)

    checkpoint()
    started = perf_counter()
    for cuts in geometries:
        resets = np.array([reset_by_cut[x] for x in cuts[1:-1]])
        most_likely = common.chains(cuts, resets)[0][0].path
        p = np.eye(len(model.initial))[most_likely]
        p = np.broadcast_to(p, (len(data.group_ids), *p.shape))
        starts = [(name, base, None) for name, base in w._starts()]
        common_start = copy(w)
        common_start._reference = {(): w.reference.update(p, cuts)}
        q = (args.strength * model.initial + p.sum(0)) / (
            args.strength + len(data.group_ids)
        )
        starts.append(("common_counts", common_start, q))
        for name, base, init in starts:
            phase = base._initial_phase()
            post = base._posterior(
                base._conditional(phase, base.initial_weights), phase, cuts, resets
            )
            _, fit, trace, ok = refit_frequencies(
                base,
                post,
                resets,
                strength=args.strength,
                reset_prior=opts.reset_prior,
                initial_frequencies=init,
            )
            info["trials"].append(
                dict(
                    cuts=cuts,
                    initialization=name,
                    score=fit.score - opts.boundary_penalty * (len(cuts) - 2),
                    log_evidence=fit.log_evidence,
                    reset_penalty=fit.reset_penalty,
                    frequency_penalty=fit.frequency_penalty,
                    frequencies=fit.frequencies.tolist(),
                    resets=fit.resets.tolist(),
                    trace=trace,
                    converged=ok,
                )
            )
            checkpoint()
    info.update(status="complete", seconds=perf_counter() - started)
    checkpoint()


if __name__ == "__main__":
    main()
