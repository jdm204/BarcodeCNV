"""Bounded native-phase validation against frozen real-data inputs.

The saved site likelihoods contain depth and alleles, but no RNA-derived phase
potential: the producer used phase_paths, which only changed its transitions.
We replace those transitions with the genetic prior. Calibration/depth settings
are frozen for this comparison; this is not full new-pipeline validation.

Example:
  python benchmarks/validate_native_phase.py rbl1 chr11 55000000 78000000 --search
"""

import argparse
import hashlib
import json
import logging
import os
import pickle
import shutil
import sys
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/bcnv-native-phase-matplotlib")

import numpy as np

from barcodecnv import DepthOptions, api
from barcodecnv.cohort_variational import VariationalCohortEvidence
from barcodecnv.phase_paths import compress_phase, prior_phase_process
from barcodecnv.shared_boundaries import _blocks
from barcodecnv.software_identity import software_identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("rbl1", "watermelon"))
    parser.add_argument("chromosome")
    parser.add_argument("start", type=int)
    parser.add_argument("end", type=int)
    parser.add_argument("--search", action="store_true")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--phase-components", type=int, default=2)
    parser.add_argument(
        "--shared-reference",
        action="store_true",
        help="exercise the experimental coupled reference candidate with supplied frozen calibration",
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("barcodecnv").setLevel(logging.DEBUG)
    root = Path(__file__).resolve().parents[1]
    run = (
        root
        / "benchmarks/results"
        / {
            "rbl1": "rbl1-genome-include-dual-20261117",
            "watermelon": "watermelon-genome-unified-dual-20261117",
        }[args.dataset]
    )
    run = run.resolve()
    metadata = json.loads((run / "prepared.json").read_text())
    if (
        not args.shared_reference
        and metadata["phase"] != "saved shared discovery phase paths"
    ):
        raise ValueError(
            "cached factors are not certified free of phase unary potentials"
        )
    with (run / "worker-meta.pkl").open("rb") as stream:
        model = pickle.load(stream)["model"]
    prepared = api.load_prepared(Path(metadata["source"]) / "discovery/prepared.h5")
    data = prepared.bundle.prepared()
    options = api.SharedBoundaryOptions(search_threads=args.threads)
    regions = [(args.chromosome, args.start, args.end)]
    used_depth = (
        DepthOptions.cohort_robust(likelihood_threads=1)
        if args.shared_reference
        else DepthOptions()
    )
    blocks = list(_blocks(data, regions, options, dual=True, depth_options=used_depth))
    if len(blocks) != 1:
        raise ValueError(f"select a single assessed domain; got {len(blocks)}")
    ix = blocks[0]
    out = (
        args.out
        or root
        / "benchmarks/results/native-phase-validation-20261118"
        / f"{args.dataset}-{args.chromosome}-{args.start}-{args.end}"
    )
    out.mkdir(parents=True, exist_ok=False)
    shutil.copytree(
        root / "src/barcodecnv",
        out / "source/barcodecnv",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    info = dict(
        dataset=args.dataset,
        region=regions[0],
        markers=len(ix),
        barcodes=len(data.group_ids),
        states=len(model.states),
        input_run=str(run),
        calibration=metadata["parameters"],
        depth_options=metadata["depth_options"],
        software=software_identity(),
        phase="native genetic prior; no discovery posterior",
        search=args.search,
        threads=args.threads,
        phase_component_budget=args.phase_components,
        status="running",
        pid=os.getpid(),
    )
    shutil.copyfile(__file__, out / "runner.py")
    info["arguments"] = sys.argv[1:]
    inputs = [
        run / "worker-meta.pkl",
        run / "prepared.json",
        Path(metadata["source"]) / "discovery/prepared.h5",
    ]
    if not args.shared_reference:
        inputs.append(run / "site-emissions.npy")
    fingerprints = {}
    for path in inputs:
        with path.open("rb") as stream:
            fingerprints[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    info["input_sha256"] = fingerprints
    if args.shared_reference:
        from barcodecnv.cohort_reference import SharedReferenceCohortEvidence
        from barcodecnv.model import Parameters

        work = SharedReferenceCohortEvidence.from_data(
            data,
            model,
            Parameters(**metadata["parameters"]),
            used_depth,
            marker_indices=ix,
        )
        info.update(
            engine="experimental shared reference and native phase",
            depth_options=vars(used_depth),
            source_depth_options=metadata["depth_options"],
            outlier_center="dosage",
            genes=work.reference.depth.shape[1],
            genes_without_reference=int(
                (~np.any(work.reference.depth.expected > 0, axis=0)).sum()
            ),
            calibration_status="frozen independent-reference calibration; not refitted for this model",
        )
    else:
        raw = np.load(run / "site-emissions.npy", mmap_mode="r")[:, ix]
        phase = compress_phase(prior_phase_process(data, model), ix)
        work = VariationalCohortEvidence(raw, model.initial, phase)
    (out / "summary.json").write_text(json.dumps(info, indent=2) + "\n")
    started = perf_counter()

    def checkpoint(row):
        row["elapsed_seconds"] = perf_counter() - started
        pending = out / "progress.pending.json"
        pending.write_text(
            json.dumps(
                row,
                indent=2,
                default=lambda v: v.item() if isinstance(v, np.generic) else v.tolist(),
            )
            + "\n"
        )
        pending.replace(out / "progress.json")

    try:
        if args.search:
            result = work.search(
                options,
                max_phase_components=args.phase_components,
                on_iteration=checkpoint,
            )
            posterior, trace, converged = (
                result.posterior,
                result.trace,
                result.converged,
            )
            cuts, resets = result.cuts, result.transitions.resets
            score = result.score
        else:
            cuts, resets = (0, len(ix)), []
            posterior, trace, converged = work.infer(
                cuts,
                resets,
                max_iterations=200,
                max_phase_components=args.phase_components,
            )
            score = posterior.log_evidence_lower_bound
    except Exception as exc:
        info.update(
            status="failed",
            error=type(exc).__name__,
            detail=str(exc),
            seconds=perf_counter() - started,
        )
        (out / "summary.json").write_text(json.dumps(info, indent=2) + "\n")
        raise
    cn_change, phase_change = posterior.change_probabilities()
    phase_laws = [p.markov_parameters() for p in posterior.phase_chains]
    extra = {}
    if args.shared_reference:
        references = posterior.reference_factors
        factors = [g for r in references for g in r.genes]
        extra = dict(
            reference_expected_log_likelihood=np.array(
                [r.expected_log_likelihood for r in references]
            ),
            reference_constants=np.array([r.constant for r in references]),
            reference_quadrature_offsets=np.r_[
                0, np.cumsum([len(g.nodes) for g in factors])
            ],
            reference_nodes=np.concatenate([np.empty(0), *[g.nodes for g in factors]]),
            reference_weights=np.concatenate(
                [np.empty(0), *[g.weights for g in factors]]
            ),
            reference_genes=np.array([[g.gene for g in r.genes] for r in references]),
        )
        info["initialization_scores"] = posterior.initialization_scores
    np.savez_compressed(
        out / "posterior.npz",
        marker_indices=ix,
        cuts=cuts,
        resets=resets,
        cn=posterior.barcode_probabilities,
        phase=posterior.phase_probabilities,
        cn_change=cn_change,
        phase_change=phase_change,
        component_weights=posterior.component_weights,
        component_phase_marginals=np.array([p[0] for p in phase_laws]),
        component_phase_transitions=np.array([p[1] for p in phase_laws]),
        component_cn_emissions=np.array(
            [
                [chain.emission for chain in component]
                for component in posterior.cn_chains
            ]
        ),
        cn_initial=posterior.cn_chains[0][0].engine.initial,
        cn_transitions=posterior.cn_chains[0][0].engine.transitions,
        **extra,
    )
    info.update(
        status="complete",
        seconds=perf_counter() - started,
        converged=converged,
        cuts=cuts,
        cut_coordinates=[int(data.grid.end[ix[c - 1]]) for c in cuts[1:-1]],
        score=score,
        log_evidence_lower_bound=posterior.log_evidence_lower_bound,
        trace=trace,
        maximum_phase_switch=float(phase_change.max(initial=0)),
        phase_component_anchors=posterior.phase_anchors,
    )
    (out / "summary.json").write_text(
        json.dumps(
            info,
            indent=2,
            default=lambda v: v.item() if isinstance(v, np.generic) else v.tolist(),
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                k: info[k]
                for k in (
                    "dataset",
                    "markers",
                    "barcodes",
                    "seconds",
                    "converged",
                    "cut_coordinates",
                    "maximum_phase_switch",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
