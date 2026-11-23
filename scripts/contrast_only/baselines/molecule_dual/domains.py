"""Whole-genome shared-phase dual boundaries with independent-domain checkpoints.

The likelihood, domains, search, priors and result builder are the public
engine's implementation, frozen before execution. Processes only distribute
independent domains; no event seeds, selections, clone labels or target K.
"""

import argparse
import hashlib
import json
import logging
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

os.environ.setdefault("MPLCONFIGDIR", "/tmp/rbl1-review-matplotlib")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent

SOURCE = OUT / "calibration.json"


def fresh_source():
    from barcodecnv import api

    cfg = json.loads((OUT / "settings.json").read_text())
    discovery = api.load_result(OUT / "phase")
    fitted = json.loads(SOURCE.read_text())
    from barcodecnv.model import Parameters

    depth = cfg["depth_options"]
    return SimpleNamespace(
        discovery=discovery,
        parameters=Parameters(**fitted["parameters"]),
        model=api.HaplotypeCNModelLarge(
            **{k: v for k, v in cfg["model"].items() if k != "type"}
        ),
        metadata=dict(
            depth_outlier_probability=depth["outlier_probability"],
            depth_outlier_log_sd=depth["outlier_log_sd"],
        ),
    )


sys.path.insert(0, str(OUT / "source"))
META = None


def write_json(path, value):
    path.write_text(
        json.dumps(
            value,
            indent=2,
            default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item(),
        )
        + "\n"
    )


def prepare():
    from barcodecnv import api
    from barcodecnv.depth_controls import DepthOptions
    from barcodecnv.joint import JointWorkspace
    from barcodecnv.phase_paths import compress_phase
    from barcodecnv.shared_boundaries import _blocks
    from barcodecnv.software_identity import software_identity

    if (OUT / "prepared.json").exists():
        return
    (OUT / "inputs").mkdir(exist_ok=True)
    (OUT / "blocks").mkdir(exist_ok=True)
    start = perf_counter()
    original = fresh_source()
    b = original.discovery.prepared.bundle
    data = b.prepared()
    options = api.SharedBoundaryOptions(
        **json.loads((OUT / "settings.json").read_text())["boundary_options"]
    )
    depth = DepthOptions(
        original.metadata["depth_outlier_probability"],
        original.metadata["depth_outlier_log_sd"],
        likelihood_threads=8,
    )
    work = JointWorkspace(
        data,
        original.model,
        original.parameters,
        depth_options=depth,
        shared_phase=original.discovery.shared_phase,
        phase_paths=original.discovery.phase_paths,
    )
    blocks = list(_blocks(data, None, options, dual=True))
    # Compute the original site likelihoods once, then share read-only disk arrays.
    raw = np.lib.format.open_memmap(
        OUT / "site-emissions.npy",
        mode="w+",
        dtype=float,
        shape=(len(b.barcodes), len(b.grid), len(original.model.states), 2),
    )
    for j, emission in enumerate(work.emissions(original.parameters)):
        raw[j] = emission
        logging.info("Scored barcode %s/%s", j + 1, len(b.barcodes))
    raw.flush()
    np.save(OUT / "phase-transitions.npy", work.phase_transitions)
    np.save(OUT / "phase-initial.npy", work.phase_initial)
    minimal = SimpleNamespace(grid=b.grid, group_ids=b.barcodes)
    with (OUT / "worker-meta.pkl").open("wb") as f:
        pickle.dump(dict(data=minimal, model=original.model, options=options), f)
    jobs = []
    for block, ix in enumerate(blocks):
        name = f"D{block + 1:03d}"
        np.savez_compressed(
            OUT / "inputs" / f"{name}.npz",
            ix=ix,
            phase=compress_phase(work.phase_transitions, ix),
            initial=work.phase_initial[ix],
        )
        jobs.append(
            dict(
                name=name,
                block=block,
                chrom=b.grid.chrom[ix[0]],
                start=int(b.grid.start[ix[0]] - 1),
                end=int(b.grid.end[ix[-1]]),
                markers=len(ix),
            )
        )
    write_json(
        OUT / "prepared.json",
        dict(
            source=str(SOURCE),
            options=asdict(options),
            depth_options=asdict(depth),
            model=repr(original.model),
            parameters=asdict(original.parameters),
            software=software_identity(),
            channels=["counts", "alleles"],
            phase="saved shared discovery phase paths",
            historical_cuts_supplied=False,
            clone_labels_supplied=False,
            regions=None,
            jobs=jobs,
            prepare_seconds=perf_counter() - start,
            source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        ),
    )
    pd.DataFrame(jobs).to_csv(OUT / "domains.tsv", sep="\t", index=False)
    logging.info("Prepared %s independent whole-genome domains", len(jobs))


def initialize():
    global META
    with (OUT / "worker-meta.pkl").open("rb") as f:
        META = pickle.load(f)


def fit_block(job):
    from barcodecnv.boundary_evidence import DualBoundaryEvidence
    from barcodecnv.shared_boundaries import _BoundarySearch
    from barcodecnv.shared_boundary_result import build_block_tables

    name, block = job["name"], job["block"]
    dest = OUT / "blocks" / name
    if (dest / "complete.json").exists():
        return json.loads((dest / "complete.json").read_text())
    dest.mkdir(exist_ok=True)
    log = logging.FileHandler(dest / "fit.log")
    log.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    logger = logging.getLogger("barcodecnv")
    logger.addHandler(log)
    logger.setLevel(logging.DEBUG)
    start = perf_counter()
    try:
        inputs = np.load(OUT / "inputs" / f"{name}.npz")
        ix = inputs["ix"]
        raw = np.load(OUT / "site-emissions.npy", mmap_mode="r")
        model, options = META["model"], META["options"]
        scorer = DualBoundaryEvidence(
            raw[:, ix], np.asarray(model.initial), inputs["phase"], inputs["initial"]
        )
        search = _BoundarySearch(scorer, scorer.prior, options)
        cuts, trace, converged = search.fit()
        # Retain the winning partition before expensive boundary profiles.
        write_json(
            dest / "partition.json",
            dict(
                cuts=cuts,
                trace=trace,
                converged=converged,
                search_seconds=perf_counter() - start,
            ),
        )
        rows, posterior = build_block_tables(
            META["data"], model, ix, block, search, cuts, trace, converged
        )
        local = np.stack(
            [scorer.local_evidence(a, z) for a, z in zip(cuts, cuts[1:])], axis=1
        )
        with (dest / "tables.pkl").open("wb") as f:
            pickle.dump(rows, f)
        for key, values in rows.items():
            pd.DataFrame(values).to_csv(dest / f"{key}.tsv", sep="\t", index=False)
        np.savez_compressed(
            dest / "arrays.npz", ix=ix, posterior=posterior, local=local
        )
        # Preserve failures for review rather than only a single aggregate flag.
        failed = [
            dict(
                cuts=c,
                score=search.cache.get(c),
                iterations=t.iterations,
                resets=t.resets,
            )
            for c, t in search.transition_cache.items()
            if not t.converged
        ]
        write_json(dest / "unconverged-trials.json", failed)
        summary = dict(
            **job,
            seconds=perf_counter() - start,
            cuts=len(cuts) - 2,
            segments=len(cuts) - 1,
            events=len(rows["events"]),
            converged=converged,
            selected_strengths_converged=search.transitions(cuts).converged,
            unconverged_trials=len(failed),
            configurations=len(search.cache),
        )
        write_json(dest / "complete.json", summary)
        return summary
    finally:
        logger.removeHandler(log)
        log.close()


def fit_all(workers):
    cfg = json.loads((OUT / "prepared.json").read_text())
    jobs = sorted(cfg["jobs"], key=lambda x: -x["markers"])
    failed = []
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize) as pool:
        futures = {pool.submit(fit_block, job): job for job in jobs}
        for f in as_completed(futures):
            try:
                logging.info("Completed domain: %s", json.dumps(f.result()))
            except Exception as exc:
                failed.append(dict(job=futures[f], error=repr(exc)))
                logging.exception("Domain failed: %s", futures[f])
                write_json(OUT / "failed-jobs.json", failed)
    if failed:
        raise RuntimeError(
            f"{len(failed)} domains failed; completed domains are retained"
        )


def assemble():
    from barcodecnv import api
    from barcodecnv.shared_boundary_result import TABLE_COLUMNS, SharedBoundaryResult

    cfg = json.loads((OUT / "prepared.json").read_text())
    original = fresh_source()
    b = original.discovery.prepared.bundle
    p = np.full((len(b.barcodes), len(b.grid), len(original.model.states)), np.nan)
    assessed = np.zeros(len(b.grid), bool)
    tables = {key: [] for key in TABLE_COLUMNS}
    local_rows = []
    for job in cfg["jobs"]:
        dest = OUT / "blocks" / job["name"]
        assert (dest / "complete.json").exists(), job
        arrays = np.load(dest / "arrays.npz")
        ix = arrays["ix"]
        assert not assessed[ix].any()
        p[:, ix] = arrays["posterior"]
        assessed[ix] = True
        with (dest / "tables.pkl").open("rb") as f:
            rows = pickle.load(f)
        for key in tables:
            tables[key].extend(rows[key])
        local_rows.append(arrays["local"])
    result = SharedBoundaryResult(
        prepared=original.discovery.prepared,
        model=original.model,
        parameters=original.parameters,
        shared_phase=original.discovery.shared_phase,
        phase_paths=original.discovery.phase_paths,
        probabilities=p,
        assessed=assessed,
        **{k: pd.DataFrame(v) for k, v in tables.items()},
        metadata=dict(
            status="experimental",
            options=cfg["options"],
            depth_options=cfg["depth_options"],
            regions=None,
            evidence_channels=["counts", "alleles"],
            calibration_scope="supplied",
            execution="independent domains from public engine, same likelihood/search/result builder",
            phase_assumption="conditional on saved shared discovery phase paths",
            software=cfg["software"],
        ),
    )
    result.save(OUT / "result")
    np.save(
        OUT / "segment-state-log-likelihoods.npy", np.concatenate(local_rows, axis=1)
    )
    reloaded = api.load_result(OUT / "result")
    np.testing.assert_allclose(
        result.probabilities, reloaded.probabilities, equal_nan=True
    )
    pd.testing.assert_frame_equal(result.events, reloaded.events)
    write_json(
        OUT / "assembly-checks.json",
        dict(
            all_domains_complete=True,
            save_reload_verified=True,
            domains=len(cfg["jobs"]),
            cuts=int((result.boundaries.kind == "inferred_change").sum()),
            events=len(result.events),
            segments=len(result.segments),
        ),
    )
    logging.info(
        "Assembled complete whole-genome result: %s events", len(result.events)
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "fit", "assemble", "all"])
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.mode in ("prepare", "all"):
        prepare()
    if args.mode in ("fit", "all"):
        fit_all(args.workers)
    if args.mode in ("assemble", "all"):
        assemble()
