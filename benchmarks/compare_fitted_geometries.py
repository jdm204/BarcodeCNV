"""Cross-initialize two fixed geometries on the same observations.

Fit each cut set from both saved solutions, allowing gene scales, frequencies,
phase and resets to readjust. Compare the best converged penalized objectives
within one invocation. These are local fits. Removing a gene changes the data
and hence the absolute scale of the objective.
"""

import argparse
import json
import pickle
import shutil
from copy import copy
from pathlib import Path

import numpy as np
from validate_joint_grouping import digest, restore_domain

from barcodecnv import api
from barcodecnv.segment_frequencies import _relax_frequencies
from barcodecnv.software_identity import software_identity


def compare(left, right, out, omit_count_gene=None):
    folders = [left.resolve(), right.resolve()]
    metadata = [json.loads((f / "summary.json").read_text()) for f in folders]
    a, b = metadata
    for key in [
        "input_run",
        "region",
        "calibration",
        "depth_options",
        "redraw_strength",
        "reset_prior",
        "boundary_penalty",
        "phase_component_anchors",
        "evidence_channels",
        "ase_probability",
        "ase_bins",
        "ase_host_genes",
    ]:
        if a.get(key) != b.get(key):
            raise ValueError(f"geometries have different {key}")
    if a.get("redraw_strength") is None:
        raise ValueError("both geometries must have fitted redraw frequencies")
    frozen = {str(f / "posterior.npz"): digest(f / "posterior.npz") for f in folders}
    for f, m in zip(folders, metadata):
        frozen[str(f / "summary.json")] = digest(f / "summary.json")
        for k, v in m["input_sha256"].items():
            if k not in frozen:
                frozen[k] = digest(k)
            if frozen[k] != v:
                raise ValueError(f"input changed: {k}")
    prepared_files = [
        next(k for k in m["input_sha256"] if k.endswith("/prepared.h5"))
        for m in metadata
    ]
    if frozen[prepared_files[0]] != frozen[prepared_files[1]]:
        raise ValueError("geometries use different prepared evidence")
    prepared = api.load_prepared(prepared_files[0])
    with (Path(a["input_run"]) / "worker-meta.pkl").open("rb") as stream:
        model = pickle.load(stream)["model"]
    annotations = {}
    fits = [
        restore_domain(f, m, prepared, model, annotations)
        for f, m in zip(folders, metadata)
    ]
    np.testing.assert_array_equal(fits[0][0].marker_indices, fits[1][0].marker_indices)
    starts = []
    for work, source, _ in fits:
        current = work._restore(source)
        if omit_count_gene is not None:
            # Keep the marker grid, library exposures and allele factors fixed.
            # Rebuild every expression factor before comparing objectives.
            ref = copy(current.reference)
            ids = np.unique(ref.depth.data.genes.gene)
            omitted = prepared.bundle.gene_ids.index(omit_count_gene)
            if omitted not in ids:
                raise ValueError(f"gene outside the assessed domain: {omit_count_gene}")
            ref.genes = tuple(g for g in ref.genes if ids[g] != omitted)
            current.reference = ref
            current._reference = {
                anchor: ref.update(
                    np.array([chain.probabilities for chain in cn]), source.cuts
                )
                for anchor, cn in zip(current.anchors, source.cn_chains)
            }
        starts.append(current)
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, out / "runner.py")
    rows = []
    for i, (_, target, _) in enumerate(fits):
        for j, (_, source, source_resets) in enumerate(fits):
            # Use the source frequency of the segment with greatest marker
            # overlap. This only initializes the subsequent joint refit.
            s = np.array(source.cuts)
            t = np.array(target.cuts)
            overlap = np.maximum(
                0,
                np.minimum(t[1:, None], s[None, 1:])
                - np.maximum(t[:-1, None], s[None, :-1]),
            )
            q = source.profiled_frequencies[overlap.argmax(axis=1)]
            inherited = dict(zip(source.cuts[1:-1], source_resets))
            r = np.array([inherited.get(c, 0.5) for c in target.cuts[1:-1]])
            _, prof, trace, ok = _relax_frequencies(
                copy(starts[j]),
                source.phase_chains,
                target.cuts,
                q,
                r,
                a["redraw_strength"],
                tuple(a["reset_prior"]),
                200,
                1e-6,
            )
            score = prof.score - a["boundary_penalty"] * (len(target.cuts) - 2)
            rows.append(
                dict(
                    target=i,
                    start=j,
                    score=score,
                    converged=ok,
                    iterations=len(trace) - 1,
                    cuts=target.cuts,
                    original_score=metadata[i]["score"],
                )
            )
    result = dict(
        folders=list(map(str, folders)),
        input_sha256=frozen,
        software=software_identity(),
        omitted_count_gene=omit_count_gene,
        fits=rows,
    )
    (out / "comparison.json").write_text(
        json.dumps(result, indent=2, default=lambda x: x.item()) + "\n"
    )
    if not all(z["converged"] for z in rows):
        raise RuntimeError("fixed-geometry refit did not converge")
    for z in rows:
        if (
            omit_count_gene is None
            and z["target"] == z["start"]
            and z["score"] < z["original_score"] - 1e-7
        ):
            raise ArithmeticError("self-initialized geometry lost score")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["left", "right", "out"]:
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--omit-count-gene",
        help="omit expression evidence for this prepared gene ID during both refits",
    )
    args = parser.parse_args()
    compare(args.left, args.right, args.out, args.omit_count_gene)
