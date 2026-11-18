"""Bounded native-phase validation against frozen real-data inputs.

The saved site likelihoods contain depth and alleles, but no RNA-derived phase
potential: the producer used phase_paths, which only changed its transitions.
We replace those transitions with the genetic prior. Calibration/depth settings
are frozen for this comparison; this is not full new-pipeline validation.

Example:
  python benchmarks/validate_native_phase.py rbl1 chr11 55000000 78000000 --search
"""

import argparse
import json
import logging
import os
import pickle
import shutil
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/bcnv-native-phase-matplotlib")

import numpy as np

from barcodecnv import api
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
    metadata = json.loads((run / "prepared.json").read_text())
    if metadata["phase"] != "saved shared discovery phase paths":
        raise ValueError(
            "cached factors are not certified free of phase unary potentials"
        )
    with (run / "worker-meta.pkl").open("rb") as stream:
        model = pickle.load(stream)["model"]
    prepared = api.load_prepared(Path(metadata["source"]) / "discovery/prepared.h5")
    data = prepared.bundle.prepared()
    options = api.SharedBoundaryOptions(search_threads=args.threads)
    regions = [(args.chromosome, args.start, args.end)]
    blocks = list(_blocks(data, regions, options, dual=True))
    if len(blocks) != 1:
        raise ValueError(f"select a single assessed domain; got {len(blocks)}")
    ix = blocks[0]
    raw = np.load(run / "site-emissions.npy", mmap_mode="r")[:, ix]
    phase = compress_phase(prior_phase_process(data, model), ix)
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
        barcodes=len(raw),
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
    (out / "summary.json").write_text(json.dumps(info, indent=2) + "\n")
    started = perf_counter()
    work = VariationalCohortEvidence(raw, model.initial, phase)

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

    if args.search:
        result = work.search(
            options, max_phase_components=args.phase_components, on_iteration=checkpoint
        )
        posterior, trace, converged = result.posterior, result.trace, result.converged
        cuts, resets = result.cuts, result.transitions.resets
        score = result.score
    else:
        cuts, resets = (0, len(ix)), []
        posterior, trace, converged = work.infer(
            cuts, resets, max_iterations=200, max_phase_components=args.phase_components
        )
        score = posterior.log_evidence_lower_bound
    cn_change, phase_change = posterior.change_probabilities()
    phase_laws = [p.markov_parameters() for p in posterior.phase_chains]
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
