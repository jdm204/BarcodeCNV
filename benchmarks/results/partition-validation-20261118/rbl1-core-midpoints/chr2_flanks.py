# Load the archived inference package after selecting its source directory.
# ruff: noqa: E402
"""Evaluate the midpoint G4 labels on the adjacent, disjoint 1 Mb flanks."""

import json
import os
import pickle
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

archive = Path(__file__).resolve().parent
here = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else archive
code = here / "code"
sys.path[:0] = [str(code / "src"), str(code / "benchmarks")]
from validate_joint_grouping import restore_domain

from barcodecnv import api
from barcodecnv.segment_frequencies import _relax_frequencies

meta = json.loads((here / "C02/summary.json").read_text())
args = meta["arguments"]
chrom, lo, hi = meta["region"]
out = here / "chr2-flanks"
out.mkdir(exist_ok=True)
env = dict(
    os.environ,
    PYTHONPATH=str(code / "src"),
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    MPLCONFIGDIR="/tmp/bcnv-native-phase-matplotlib",
)


def discover(region):
    name, a, z = region
    folder = out / name
    if not (folder / "posterior.npz").exists():
        argv = list(args)
        argv[1:4] = [chrom, str(a), str(z)]
        argv[argv.index("--out") + 1] = str(folder)
        with (out / (name + ".log")).open("w") as log:
            subprocess.run(
                [
                    sys.executable,
                    str(code / "benchmarks/validate_native_phase.py"),
                    *argv,
                ],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    summary = json.loads((folder / "summary.json").read_text())
    assert summary["converged"]
    return folder, summary


with ThreadPoolExecutor(max_workers=2) as pool:
    domains = list(
        pool.map(
            discover, [("left", lo - 1_000_000, lo), ("right", hi, hi + 1_000_000)]
        )
    )
prepared = api.load_prepared(
    next(k for k in meta["input_sha256"] if k.endswith("/discovery/prepared.h5"))
)
data = prepared.bundle.prepared()
with (Path(meta["input_run"]) / "worker-meta.pkl").open("rb") as f:
    model = pickle.load(f)["model"]
ref = (
    pd.read_csv(
        archive.parents[1]
        / "rbl1-preferred-region-union-20261116/preferred_barcode_partition.tsv",
        sep="\t",
    )
    .set_index("lineage_barcode")
    .loc[list(data.group_ids)]
)
found = (
    pd.read_csv(here / "grouping/groups.tsv", sep="\t")
    .set_index("barcode")
    .loc[list(data.group_ids)]
)
rows, annotations = [], {}
for folder, m in domains:
    w, p, r = restore_domain(folder, m, prepared, model, annotations, data=data)
    for split in (False, True):
        labels = [
            f"{c}.{k}" if c == "G4" and split else c
            for c, k in zip(ref.clone, found.group)
        ]
        _, z = np.unique(labels, return_inverse=True)
        work = w.with_partition(z + 1)._restore(p)
        post, profile, _, ok = _relax_frequencies(
            work,
            p.phase_chains,
            p.cuts,
            p.profiled_frequencies,
            r,
            p.redraw_strength,
            p.reset_prior,
            200,
            1e-7,
        )
        rows.append(
            dict(
                flank=folder.name,
                chromosome=chrom,
                start=m["region"][1],
                end=m["region"][2],
                markers=m["markers"],
                genes=len(m["domain_gene_ids"]),
                sites=m["observed_heterozygous_sites"],
                allele_reads=m["allele_observations"],
                cuts=m["cut_coordinates"],
                partition="G4_split" if split else "reviewed",
                score=profile.score,
                converged=ok,
            )
        )
    print(folder.name, rows[-1]["score"] - rows[-2]["score"], flush=True)
pd.DataFrame(rows).to_csv(out / "scores.tsv", sep="\t", index=False)
