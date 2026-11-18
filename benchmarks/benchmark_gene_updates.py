"""Time repeat shared-reference gene updates on one real domain.

Use PYTHONPATH to select each frozen package version. Select genes at equally
spaced indices in the domain and retain its complete gene-curve memory budget.
Warm timings reuse generated coefficients. Weights default to the model state
prior. Supply --posterior to use the fitted barcode weights on the same grid.
"""

import argparse
import csv
import hashlib
import json
import os
import pickle
import shutil
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from barcodecnv import DepthOptions, api
from barcodecnv.cohort_reference import SharedReferenceCohortEvidence
from barcodecnv.model import Parameters
from barcodecnv.shared_boundaries import _blocks
from barcodecnv.software_identity import software_identity
from barcodecnv.workspaces import DepthParameters


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input_run", type=Path)
    ap.add_argument("domain")
    ap.add_argument("out", type=Path)
    ap.add_argument("--genes", type=int, default=6)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--against", type=Path)
    ap.add_argument("--domains", type=Path, help="domain list from a native genome run")
    ap.add_argument(
        "--posterior",
        type=Path,
        help="use fitted per-marker barcode CN probabilities from this domain archive",
    )
    args = ap.parse_args()
    if min(args.genes, args.repeats) < 1:
        ap.error("positive gene count and repetitions are required")
    run = args.input_run.resolve()
    meta = json.loads((run / "prepared.json").read_text())
    prep = Path(meta["source"]) / "discovery/prepared.h5"
    domain_list = (args.domains or run / "domains.tsv").resolve()
    with domain_list.open() as f:
        dom = next(
            row
            for row in csv.DictReader(f, delimiter="\t")
            if row["name"] == args.domain
        )
    model = pickle.loads((run / "worker-meta.pkl").read_bytes())["model"]
    prepared = api.load_prepared(prep)
    data = prepared.bundle.prepared()
    region = (dom["chrom"], int(dom["start"]), int(dom["end"]))
    dual = prepared.kind == "dual"
    opts = DepthOptions.cohort_robust(likelihood_threads=1)
    blocks = list(
        _blocks(
            data,
            [region],
            api.SharedBoundaryOptions(),
            dual=dual,
            depth_options=opts,
            shared_reference=True,
        )
    )
    if len(blocks) != 1:
        raise ValueError("benchmark expects a single assessment domain")
    workspace = SharedReferenceCohortEvidence.from_data(
        data,
        model,
        (Parameters if dual else DepthParameters)(**meta["parameters"]),
        opts,
        marker_indices=blocks[0],
    )
    ref = workspace.reference
    selected = np.asarray(ref.genes)[
        np.linspace(0, len(ref.genes) - 1, min(args.genes, len(ref.genes)), dtype=int)
    ]
    p = np.broadcast_to(model.initial, (len(data.group_ids), len(model.states)))
    post = None
    if args.posterior:
        with np.load(args.posterior) as arrays:
            np.testing.assert_array_equal(arrays["marker_indices"], blocks[0])
            post = arrays["cn"]
        if post.shape != (len(data.group_ids), len(blocks[0]), len(model.states)):
            raise ValueError("fitted CN axes differ from the benchmark domain")
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, args.out / "runner.py")
    info = dict(
        software=software_identity(),
        domain=args.domain,
        region=region,
        domain_genes=len(ref.genes),
        selected_genes=selected.tolist(),
        threads={
            name: os.environ.get(name)
            for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")
        },
        likelihood_threads=1,
        input_sha256={},
        timings=[],
    )
    for inp in (
        prep,
        run / "prepared.json",
        run / "worker-meta.pkl",
        domain_list,
        *([args.posterior.resolve()] if args.posterior else []),
    ):
        with inp.open("rb") as f:
            info["input_sha256"][str(inp)] = hashlib.file_digest(
                f, "sha256"
            ).hexdigest()
    for step in range(args.repeats + 1):
        means, normalizers, constants = [], [], []
        wall, cpu = perf_counter(), process_time()
        for gene in selected:
            marker = ref.local[int(ref.depth.markers[gene])]
            expected, posterior = ref.gene_update(
                int(gene), p if post is None else post[:, marker]
            )
            means.append(expected)
            normalizers.append(posterior.log_normalizer)
            constants.append(posterior.constant)
        info["timings"].append(
            dict(cold=step == 0, wall=perf_counter() - wall, cpu=process_time() - cpu)
        )
    arrays = dict(
        expected=np.array(means),
        log_normalizers=np.array(normalizers),
        constants=np.array(constants),
    )
    np.savez_compressed(args.out / "moments.npz", **arrays)
    if args.against:
        baseline = json.loads((args.against / "summary.json").read_text())
        for key in (
            "input_sha256",
            "domain",
            "selected_genes",
            "threads",
            "likelihood_threads",
        ):
            if info[key] != baseline[key]:
                raise ValueError(f"incompatible benchmark {key}")
        with np.load(args.against / "moments.npz") as other:
            info["max_absolute_difference"] = {
                k: float(np.max(np.abs(a - other[k]))) for k, a in arrays.items()
            }
        info["comparison"] = str(args.against.resolve())
    (args.out / "summary.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
