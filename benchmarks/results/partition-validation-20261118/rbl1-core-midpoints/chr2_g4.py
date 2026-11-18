# Load the archived inference package after selecting its source directory.
# ruff: noqa: E402
"""Channel and allele-host ablations for the G4 contrast in the chr2 core midpoint."""

import json
import pickle
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

archive = Path(__file__).resolve().parent
here = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else archive
sys.path[:0] = [str(here / "code/src"), str(here / "code/benchmarks")]
from validate_joint_grouping import restore_domain

from barcodecnv import DepthOptions, api
from barcodecnv.cohort_reference import SharedReferenceCohortEvidence
from barcodecnv.gene_annotation import gene_spans
from barcodecnv.gene_ase import locus_hosts
from barcodecnv.model import Parameters
from barcodecnv.segment_frequencies import _relax_frequencies, refit_frequencies

d = here / "C02"
meta = json.loads((d / "summary.json").read_text())
with np.load(d / "posterior.npz") as f:
    ix, cuts, resets = f["marker_indices"], tuple(f["cuts"]), f["resets"]
prepared = api.load_prepared(
    next(k for k in meta["input_sha256"] if k.endswith("/discovery/prepared.h5"))
)
data = prepared.bundle.prepared()
with (Path(meta["input_run"]) / "worker-meta.pkl").open("rb") as f:
    model = pickle.load(f)["model"]
args = meta["arguments"]
annotation = gene_spans(args[args.index("--ase-annotation") + 1])
hosts, names = locus_hosts(data, ix, annotation)
ref = (
    pd.read_csv(
        archive.parents[1]
        / "rbl1-preferred-region-union-20261116/preferred_barcode_partition.tsv",
        sep="\t",
    )
    .set_index("lineage_barcode")
    .loc[list(data.group_ids)]
)
inferred = (
    pd.read_csv(here / "grouping/groups.tsv", sep="\t")
    .set_index("barcode")
    .loc[list(data.group_ids)]
)
g = data.genes
a = data.alleles
local = np.isin(data.loci.marker[a.locus], ix) & (a.het > 0)
alleles = pd.DataFrame(
    dict(
        barcode=np.array(data.group_ids)[a.group[local]],
        host=hosts[a.locus[local]],
        h1=a.h1[local],
        h2=a.h2[local],
    )
)
alleles["reads"] = alleles.h1 + alleles.h2
alleles = alleles.join(ref[["barcode_alias", "clone"]], on="barcode").join(
    inferred, on="barcode"
)
alleles.groupby(["barcode_alias", "clone", "group", "host"])[
    ["reads", "h1", "h2"]
].sum().to_csv(here / "chr2-allele-read-depth.tsv", sep="\t")
rows = []
for channel in [
    "dual",
    "depth",
    "alleles",
    *[f"omit_allele_host_{h}" for h in np.unique(alleles.host)],
]:
    records = a
    if channel == "depth":
        records = replace(a, het=np.zeros_like(a.het))
    elif channel.startswith("omit_"):
        h = int(channel.split("_")[-1])
        records = replace(a, het=np.where(hosts[a.locus] == h, 0, a.het))
    source = replace(
        data,
        alleles=records,
        genes=replace(g, weight=np.zeros_like(g.weight)) if channel == "alleles" else g,
    )
    w = SharedReferenceCohortEvidence.from_data(
        source,
        model,
        Parameters(**meta["calibration"]),
        DepthOptions(**meta["depth_options"]),
        marker_indices=ix,
        allele_hosts=hosts,
        ase_probability=meta["ase_probability"] if channel != "depth" else 0,
    )
    # Use both clone-conditioned and unrestricted starts in every ablation.
    # For the intact data restore the published singleton fit used by the genome runner.
    seed_converged = True
    if channel == "dual":
        _, single, r = restore_domain(d, meta, prepared, model, {}, data=data)
    else:
        start, _, ok = w.infer(cuts, resets, max_iterations=200)
        single, sf, _, done = refit_frequencies(
            w, start, resets, strength=meta["redraw_strength"], max_iterations=200
        )
        seed_converged = bool(ok and done)
        r = sf.resets
    for split in [False, True]:
        labels = [
            f"{c}.{k}" if split and c == "G4" else c
            for c, k in zip(ref.clone, inferred.group)
        ]
        _, z = np.unique(labels, return_inverse=True)
        work = w.with_partition(z + 1)
        post, _, ok = work.infer(cuts, resets, max_iterations=200)
        post, profile, _, done = refit_frequencies(
            work, post, resets, strength=meta["redraw_strength"], max_iterations=200
        )
        altwork = work._restore(single)
        _, alt, _, alt_ok = _relax_frequencies(
            altwork,
            single.phase_chains,
            cuts,
            single.profiled_frequencies,
            r,
            single.redraw_strength,
            single.reset_prior,
            200,
            1e-7,
        )
        rows.append(
            dict(
                channel=channel,
                partition="G4_split" if split else "reviewed",
                barcode_seed_converged=seed_converged,
                clone_start_score=profile.score,
                barcode_start_score=alt.score,
                score=max(profile.score, alt.score),
                converged=ok and done and alt_ok,
            )
        )
    pd.DataFrame(rows).to_csv(here / "chr2-g4-ablation.tsv", sep="\t", index=False)
    print(
        channel,
        rows[-1]["score"] - rows[-2]["score"],
        rows[-1]["converged"] and rows[-2]["converged"],
        flush=True,
    )
(here / "chr2-allele-hosts.json").write_text(
    json.dumps({str(h): v for h, v in enumerate(names)}, indent=2) + "\n"
)
