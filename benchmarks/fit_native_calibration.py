"""Fit native depth calibration using a saved native training result, then rediscover."""

import argparse
import json
import shutil
from dataclasses import asdict
from pathlib import Path

from validate_joint_grouping import digest

from barcodecnv import api
from barcodecnv.cli import _infer_cohort
from barcodecnv.software_identity import software_identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="directory containing native/ and fit.json"
    )
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    trained = api.load_result(args.source / "native")
    if not trained.converged:
        raise RuntimeError("initial fit did not converge")
    config_path = args.source / "fit.json"
    config = json.loads(config_path.read_text())
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, args.out / "runner.py")
    report = dict(
        status="training",
        software=software_identity(),
        source=str(args.source.resolve()),
        config_sha256=digest(config_path),
        stage_sha256=digest(args.source / "native/stage.json"),
        initial_parameters=trained.settings["parameters"],
    )
    path = args.out / "comparison.json"

    def save():
        path.write_text(json.dumps(report, indent=2) + "\n")

    save()
    fit = api.calibrate_cohort_depth(trained.domains)
    report.update(
        status="rediscovering" if fit.converged else "unconverged",
        parameters=asdict(fit.parameters),
        history=fit.history,
    )
    save()
    if not fit.converged:
        raise RuntimeError("depth calibration did not converge")
    config.update(parameters=asdict(fit.parameters), fit_depth=False)
    if config.get("ase_annotation"):
        config["ase_annotation"] = str(
            (config_path.parent / config["ase_annotation"]).resolve()
        )
    replay = args.out / "fit.json"
    replay.write_text(json.dumps(config, indent=2) + "\n")
    new = _infer_cohort(args.source / "native/prepared.h5", replay, args.out / "native")
    if not new.converged:
        raise RuntimeError("new grouping did not converge")
    report.update(
        status="complete",
        original_cuts=[p.cuts for _, p, _ in trained.domains],
        new_cuts=[p.cuts for _, p, _ in new.domains],
        original_groups=trained.memberships.group.tolist(),
        new_groups=new.memberships.group.tolist(),
    )
    save()


if __name__ == "__main__":
    main()
