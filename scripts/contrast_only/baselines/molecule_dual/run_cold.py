# ruff: noqa: E402 -- configure the isolated worker imports before loading the model.
"""Fresh RBL1 dual inference from a prepared input, with comparison after fitting."""

import json
import logging
import os
import traceback
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import apply_physical

apply_physical.install()
import domains
import pandas as pd
from adapter import BoundaryGroupingView, build_evidence, write_json
from barcodecnv.grouping_genomic import group_genomic

from barcodecnv import api
from barcodecnv.joint import fit_joint_depth

OUT = Path(__file__).resolve().parent
cfg = json.loads((OUT / "settings.json").read_text())
started = perf_counter()


def status(stage, **extra):
    payload = dict(
        stage=stage, pid=os.getpid(), elapsed_seconds=perf_counter() - started, **extra
    )
    path = OUT / "status.tmp"
    write_json(path, payload)
    path.replace(OUT / "status.json")
    logging.info("Stage %s", stage)


def main():
    from barcodecnv import __file__ as package

    assert Path(package).resolve().is_relative_to((OUT / "source").resolve())
    assert (
        cfg["event_selection"] is None
        and cfg["global_region_filter"]
        == cfg["grouping_options"]["local_region_filter"]
        == "all"
    )
    status("shared phase")
    prepared = api.load_prepared(cfg["prepared"])
    if not (OUT / "phase/stage.json").exists():
        discovery = api.discover_subclonal(
            prepared, options=api.DiscoveryOptions(**cfg["phase_options"])
        )
        assert discovery.phase_paths is not None
        discovery.save(OUT / "phase")
    else:
        discovery = api.load_result(OUT / "phase")
    status("whole-sample calibration")
    if not (OUT / "calibration.json").exists():
        model = api.HaplotypeCNModelLarge(
            **{k: v for k, v in cfg["model"].items() if k != "type"}
        )
        fitted = fit_joint_depth(
            prepared.bundle.prepared(),
            model,
            options=api.FitOptions(
                calibration_checkpoint=str(OUT / "calibration-progress.json")
            ),
            depth_options=api.DepthOptions(**cfg["depth_options"]),
            shared_phase=discovery.shared_phase,
            phase_paths=discovery.phase_paths,
        )
        if not fitted.converged:
            raise RuntimeError(f"Whole-sample calibration failed: {fitted.message}")
        write_json(OUT / "calibration.json", asdict(fitted))
    del discovery, prepared
    status("whole-genome joint cuts")
    domains.prepare()
    domains.fit_all(cfg["domain_workers"])
    if not (OUT / "assembly-checks.json").exists():
        domains.assemble()
    status("regional likelihoods")
    result = api.load_result(OUT / "result")
    evidence = build_evidence(result)
    status("regional likelihoods complete", segments=len(result.segments))
    view = BoundaryGroupingView(result, evidence)
    groups, metadata = group_genomic(
        view,
        view.region_mask("all"),
        api.GenomicProfileOptions(**cfg["grouping_options"]),
    )
    pd.DataFrame({"barcode": result.barcodes, "group": groups}).to_csv(
        OUT / "groups.tsv", index=False, sep="\t"
    )
    write_json(
        OUT / "raw-fit.json",
        {"groups": groups, "metadata": metadata, "options": cfg["grouping_options"]},
    )
    status("genomic grouping complete", groups=len(set(groups)))


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    try:
        main()
    except BaseException:
        status("failed", error=traceback.format_exc())
        raise
