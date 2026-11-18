"""Compare bounds on the same frozen native-phase conditional objective.

Reconstructs the full phase-component distributions, including their entropy
and genetic prior costs. It does not replace a full end-to-end timing.
"""

import argparse
import json
import os
import pickle
import shutil
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/bcnv-pruning-matplotlib")

import numpy as np
from scipy.special import logsumexp

from barcodecnv import api
from barcodecnv.cohort_variational import ConditionalPhaseEvidence
from barcodecnv.count_boundary_transitions import state_evidence_upper_bound
from barcodecnv.phase_paths import compress_phase, prior_phase_process
from barcodecnv.shared_boundaries import _BoundarySearch
from barcodecnv.software_identity import software_identity


class EntrywiseBound(ConditionalPhaseEvidence):
    def upper_bound(self, cuts):
        return np.array(
            [
                logsumexp(
                    self.constants
                    + [
                        state_evidence_upper_bound(
                            np.diff(c.prefix[:, cuts], axis=1), self.prior
                        ).sum()
                        for c in self.components
                    ]
                )
            ]
        )


def factors(result):
    metadata = json.loads((result / "summary.json").read_text())
    if metadata["status"] != "complete":
        raise ValueError("requires a completed native phase comparison")
    run = Path(metadata["input_run"])
    original = json.loads((run / "prepared.json").read_text())
    data = api.load_prepared(
        Path(original["source"]) / "discovery/prepared.h5"
    ).bundle.prepared()
    with (run / "worker-meta.pkl").open("rb") as stream:
        model = pickle.load(stream)["model"]
    with np.load(result / "posterior.npz") as saved:
        ix = saved["marker_indices"]
        raw = np.load(run / "site-emissions.npy", mmap_mode="r")[:, ix]
        marginals = saved["component_phase_marginals"]
        posterior_transitions = saved["component_phase_transitions"]
        cuts, resets = tuple(saved["cuts"]), saved["resets"].copy()
    prior = compress_phase(prior_phase_process(data, model), ix)
    constants = []
    for marginal, transition in zip(marginals, posterior_transitions):
        first = np.exp(marginal[0])
        pairs = np.exp(marginal[:-1, :, None] + transition)
        active, linked = first > 0, pairs > 0
        value = np.sum(first[active] * (-np.log(2) - marginal[0, active]))
        value += np.sum(pairs[linked] * (prior[linked] - transition[linked]))
        constants.append(value)
    expected = np.einsum("bmks,ams->abmk", raw, np.exp(marginals))
    # Stored phase laws plus the original site factors must recover the ELBO;
    # reusing posterior phase transitions as priors would fail this check.
    scorer = ConditionalPhaseEvidence(expected, model.initial, constants)
    np.testing.assert_allclose(
        scorer.evidence(cuts, resets)[0],
        metadata["log_evidence_lower_bound"],
        atol=1e-7,
        rtol=0,
    )
    return expected, model.initial, constants, cuts, resets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copytree(
        Path(__file__).resolve().parents[1] / "src/barcodecnv",
        args.out / "source/barcodecnv",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    expected, prior, constants, initial, resets = factors(args.result)
    options = api.SharedBoundaryOptions(search_threads=args.threads)
    result = dict(
        input=str(args.result),
        software=software_identity(),
        threads=args.threads,
        comparisons=[],
    )
    for cls in (EntrywiseBound, ConditionalPhaseEvidence):
        scorer = cls(expected, prior, constants)
        scorer.seed(initial, resets)
        scorer.upper_bound(initial)
        scorer.fit(initial, options)  # exclude first compilation from both timers
        print(f"Starting {cls.__name__}", flush=True)
        search = _BoundarySearch(scorer, prior, options)
        start = perf_counter()
        cuts, trace, converged = search.fit(initial)
        row = dict(
            bound=cls.__name__,
            seconds=perf_counter() - start,
            cuts=cuts,
            score=search.score(cuts),
            converged=converged,
            fits=len(search.cache),
            pruned=len(search.pruned),
            trace=trace,
        )
        result["comparisons"].append(row)
        (args.out / "comparison.json").write_text(
            json.dumps(
                result,
                indent=2,
                default=lambda x: x.item() if isinstance(x, np.generic) else x.tolist(),
            )
            + "\n"
        )
        print(
            json.dumps(
                {
                    k: row[k]
                    for k in (
                        "bound",
                        "seconds",
                        "cuts",
                        "score",
                        "fits",
                        "pruned",
                        "converged",
                    )
                },
                default=int,
            ),
            flush=True,
        )
    first, second = result["comparisons"]
    assert first["cuts"] == second["cuts"]
    assert first["converged"] == second["converged"]
    np.testing.assert_allclose(first["score"], second["score"], atol=1e-7, rtol=0)
    assert [(v["cuts"], v["move"]) for v in first["trace"]] == [
        (v["cuts"], v["move"]) for v in second["trace"]
    ]


if __name__ == "__main__":
    main()
