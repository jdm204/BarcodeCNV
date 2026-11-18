"""Time conditional breakpoint search on an archived, profiled-frequency domain.

Use PYTHONPATH to select the package snapshot. Restore the saved gene, ASE and
phase factors and check the original posterior before timing. Each repetition
starts a fresh search on the saved cuts. The first also includes kernel warmup.
"""

import argparse
import json
import pickle
import shutil
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from validate_joint_grouping import digest, restore_domain

from barcodecnv import api
from barcodecnv.segment_frequencies import RedrawProfile, _ConditionalRedrawSearch
from barcodecnv.shared_boundaries import _BoundarySearch
from barcodecnv.software_identity import software_identity


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("domain", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--against", type=Path)
    ap.add_argument("--accelerate-profiles", action="store_true")
    ap.add_argument("--repeats", type=int, default=2)
    args = ap.parse_args()
    if args.repeats < 1:
        ap.error("positive number of timed repetitions required")
    domain = args.domain.resolve()
    meta = json.loads((domain / "summary.json").read_text())
    if meta.get("redraw_strength") is None:
        raise ValueError("domain must have fitted segment frequencies")
    prepared = api.load_prepared(
        next(Path(k) for k in meta["input_sha256"] if k.endswith("/prepared.h5"))
    )
    with (Path(meta["input_run"]) / "worker-meta.pkl").open("rb") as stream:
        model = pickle.load(stream)["model"]
    work, post, resets = restore_domain(domain, meta, prepared, model, {})
    current = work._restore(post)
    phase = post.phase_chains
    conditional = current._conditional(phase, current._phase_constants(phase))
    incumbent = RedrawProfile(
        post.profiled_frequencies,
        resets,
        post.log_evidence_lower_bound,
        meta["frequency_penalty"],
        meta["reset_penalty"],
        (),
        True,
    )
    arguments = meta["arguments"]
    budget = (
        int(arguments[arguments.index("--focal-candidates") + 1])
        if "--focal-candidates" in arguments
        else 0
    )
    opts = api.SharedBoundaryOptions(focal_candidates=budget, search_threads=1)
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, args.out / "runner.py")
    info = dict(
        software=software_identity(),
        domain=str(domain),
        posterior_sha256=digest(domain / "posterior.npz"),
        summary_sha256=digest(domain / "summary.json"),
        timings=[],
        accelerate_profiles=args.accelerate_profiles,
    )
    for step in range(args.repeats + 1):
        adapter = _ConditionalRedrawSearch(
            conditional,
            meta["redraw_strength"],
            post.cuts,
            incumbent,
            accelerate_profiles=args.accelerate_profiles,
        )
        search = _BoundarySearch(adapter, work.prior, opts)
        start, cpu = perf_counter(), process_time()
        cuts, trace, ok = search.fit(post.cuts)
        fit = search.profile(cuts)
        elapsed = perf_counter() - start
        info["timings"].append(
            dict(cold=step == 0, wall=elapsed, cpu=process_time() - cpu)
        )
        if not ok or not fit.converged:
            raise RuntimeError("conditional search did not converge")
        info.update(
            cuts=list(map(int, cuts)),
            score=search.score(cuts),
            moves=[r["move"] for r in trace],
            fitted=len(search.cache),
            pruned=len(search.pruned),
        )
    np.savez_compressed(
        args.out / "profile.npz", frequencies=fit.frequencies, resets=fit.resets
    )
    if args.against:
        old = json.loads((args.against / "summary.json").read_text())
        for key in ["domain", "posterior_sha256", "summary_sha256", "cuts", "moves"]:
            if old[key] != info[key]:
                raise ValueError(f"conditional comparison differs in {key}")
        np.testing.assert_allclose(info["score"], old["score"], rtol=0, atol=1e-8)
        with np.load(args.against / "profile.npz") as prior:
            np.testing.assert_allclose(
                fit.frequencies, prior["frequencies"], rtol=0, atol=1e-8
            )
            np.testing.assert_allclose(fit.resets, prior["resets"], rtol=0, atol=1e-8)
        info["verified_against"] = str(args.against.resolve())
    (args.out / "summary.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
