"""Run native CLI discovery, save, reload and compare with an archived single-domain grouping."""

import argparse
import json
import pickle
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from validate_joint_grouping import digest

from barcodecnv import api


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grouping", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    group = json.loads((args.grouping / "summary.json").read_text())
    (domain,) = map(Path, group["domains"])
    meta = json.loads((domain / "summary.json").read_text())
    if not (group["converged"] and meta["converged"]):
        raise ValueError("comparison requires converged archived fits")
    for name, expected in meta["input_sha256"].items():
        if digest(name) != expected:
            raise ValueError(f"frozen input differs: {name}")
    source = next(
        path for path in meta["input_sha256"] if path.endswith("/prepared.h5")
    )
    with (Path(meta["input_run"]) / "worker-meta.pkl").open("rb") as file:
        model = pickle.load(file)["model"]
    original = meta["arguments"]
    _, chrom, start, end = original[:4]
    config = dict(
        parameters=meta["calibration"],
        model=dict(type=type(model).__name__, fields=asdict(model)),
        regions=[[chrom, int(start), int(end)]],
        options=dict(search_threads=1, focal_candidates=12),
        depth_options=meta["depth_options"],
        redraw_strength=meta["redraw_strength"],
        grouping_options=group["options"],
        common_clone_start=group.get("common_clone_start", False),
        ase_probability=meta.get("ase_probability", 0),
    )
    if config["ase_probability"]:
        config["ase_annotation"] = original[original.index("--ase-annotation") + 1]
    args.out.mkdir(parents=True, exist_ok=False)
    config_path = args.out / "fit.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "barcodecnv.cli",
            "infer-cohort",
            source,
            "--config",
            str(config_path),
            "--out",
            str(args.out / "native"),
        ],
        check=True,
    )
    result = api.load_result(args.out / "native")
    if not result.converged:
        raise RuntimeError("CLI grouping did not converge")
    expected = (
        pd.read_csv(args.grouping / "groups.tsv", sep="\t").set_index("barcode").group
    )
    labels = result.memberships.set_index("barcode").group.loc[expected.index]
    np.testing.assert_array_equal(labels == 0, expected == 0)
    np.testing.assert_array_equal(
        np.equal.outer(labels.to_numpy(), labels.to_numpy()),
        np.equal.outer(expected.to_numpy(), expected.to_numpy()),
    )
    ((work, post, resets),) = result.domains
    with np.load(domain / "posterior.npz") as data:
        np.testing.assert_array_equal(data["marker_indices"], work.marker_indices)
        np.testing.assert_array_equal(data["cuts"], post.cuts)
    delta = {}
    with np.load(args.grouping / "domain-1.npz") as data:
        for k, value in dict(
            cn=post.barcode_probabilities,
            phase=post.phase_probabilities,
            resets=resets,
            profiled_frequencies=post.profiled_frequencies,
        ).items():
            delta[k] = float(np.max(np.abs(value - data[k]), initial=0))
            np.testing.assert_allclose(value, data[k], atol=1e-6, rtol=0)
    np.testing.assert_allclose(result.score, group["score"], atol=1e-6, rtol=0)
    summary = dict(
        input_sha256=meta["input_sha256"],
        config_sha256=digest(config_path),
        archive=str(args.grouping.resolve()),
        stage_sha256=digest(args.out / "native/stage.json"),
        markers=work.n,
        barcodes=len(labels),
        groups=int(labels[labels > 0].nunique()),
        score_delta=result.score - group["score"],
        max_posterior_deltas=delta,
    )
    (args.out / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in summary.items()
                if k not in ("input_sha256", "stage_sha256", "config_sha256")
            }
        )
    )


if __name__ == "__main__":
    main()
