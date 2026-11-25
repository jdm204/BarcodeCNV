"""Replay the pinned (727b221) placement API on the two molecule-aware dual archives."""

import argparse
import os
import subprocess
import sys
import tarfile
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

BASE = Path(__file__).parent / "baselines"
PLACEMENT_COMMIT = "727b221"


def export_pinned_package(directory, commit=PLACEMENT_COMMIT):
    repo = subprocess.check_output(
        [
            "git",
            "-C",
            str(Path(__file__).resolve().parent),
            "rev-parse",
            "--show-toplevel",
        ],
        text=True,
    ).strip()
    with subprocess.Popen(
        ["git", "-C", repo, "archive", f"{commit}:src", "barcodecnv"],
        stdout=subprocess.PIPE,
    ) as proc:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tree:
            tree.extractall(directory, filter="data")
        if proc.wait() != 0:
            raise RuntimeError(
                f"could not export pinned barcodecnv package from {commit}"
            )


def run_pinned(dataset, archive):
    with TemporaryDirectory(prefix="barcodecnv-placement-727b221-") as tmp:
        pinned = Path(tmp) / "src"
        pinned.mkdir()
        export_pinned_package(pinned)
        env = dict(os.environ, PYTHONPATH=str(pinned))
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                dataset,
                str(archive),
                "--direct",
            ],
            env=env,
            check=True,
        )


def check(dataset, archive):
    from barcodecnv import api

    if dataset == "rbl1":
        manifest = pd.read_csv(BASE / "rbl1_molecule/barcode-aliases.tsv", sep="\t")
        contrasts = pd.read_csv(BASE / "rbl1_molecule/strict-state-sets.tsv", sep="\t")
        for col in ["barcode1", "barcode2"]:
            contrasts[col] = contrasts[col].map(manifest.set_index("alias").barcode)
    else:
        manifest = pd.read_csv(archive.parent / "current-wgec.tsv", sep="\t")
        contrasts = pd.read_csv(archive / "contrasts.tsv", sep="\t")
    expected = (
        pd.read_csv(
            BASE / "placement" / f"{dataset}.tsv",
            sep="\t",
            dtype=str,
            keep_default_na=False,
        )
        .set_index("alias")
        .sort_index()
    )
    calls = api.load_result(archive / "result")
    start = perf_counter()
    evidence = calls.assess_regions()
    prepared = perf_counter()
    result = api.place_constraint_barcodes(calls, contrasts)
    elapsed = perf_counter() - prepared
    # Historical adapters saved their exact regional likelihoods separately.
    # Check both those inputs and the normal load_result() reconstruction.
    with np.load(archive / "region-evidence.npz") as saved:
        archived = api.place_constraint_barcodes(
            replace(evidence, log_likelihoods=saved["likelihoods"]), contrasts
        )
    pd.testing.assert_frame_equal(result.panels, archived.panels)
    pd.testing.assert_frame_equal(
        result.placements, archived.placements, rtol=0, atol=1e-4
    )
    pd.testing.assert_frame_equal(
        result.comparisons, archived.comparisons, rtol=0, atol=1e-4
    )

    rows = (
        result.placements.merge(
            manifest[["barcode", "alias"]], on="barcode", validate="1:1"
        )
        .set_index("alias")
        .sort_index()
    )
    label_map = {
        int(r.group): expected.at[alias, "group"]
        for alias, r in rows.iterrows()
        if r.status == "anchor"
    }
    assert len(label_map) == len(set(label_map.values())) == result.minimum_groups
    actual = pd.DataFrame(
        {
            "baseline_options": rows.allowed_groups.map(
                lambda opts: ",".join(sorted(label_map[g] for g in opts))
            ),
            "group": rows.group.map(lambda g: "" if pd.isna(g) else label_map[g]),
            "status": rows.status,
        }
    )
    pd.testing.assert_frame_equal(actual, expected[actual.columns], check_dtype=False)
    np.testing.assert_allclose(
        rows.log_margin,
        pd.to_numeric(expected.log_margin.replace("", np.nan)),
        rtol=0,
        atol=1e-4,
        equal_nan=True,
    )
    print(
        f"{dataset} (pinned {PLACEMENT_COMMIT}) verified {rows.status.value_counts().to_dict()}, "
        f"{result.minimum_groups} groups, {prepared - start:.2f}s to reconstruct likelihoods, {elapsed:.3f}s to place"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", choices=["rbl1", "day14"])
    cli.add_argument("archive", type=Path)
    cli.add_argument(
        "--direct",
        action="store_true",
        help="run against the currently imported barcodecnv instead of exporting pinned commit 727b221",
    )
    args = cli.parse_args()
    if args.direct:
        check(args.dataset, args.archive)
    else:
        run_pinned(args.dataset, args.archive)
