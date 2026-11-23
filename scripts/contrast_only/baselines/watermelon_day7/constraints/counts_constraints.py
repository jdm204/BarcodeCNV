# ruff: noqa: E402 -- configure the isolated worker imports before loading the model.
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri

from barcodecnv.bundle import read_bundle
from barcodecnv.loading import read_gene_coordinates
from barcodecnv.total_cn import TotalCNModel6States

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/contrast_only"))
from check_dual_baseline import expression_windows, set_score
from check_gene_omissions import _gene_islands, spans
from regional_states import fit_region

out = Path(__file__).resolve().parent
run = out.parent / "watermelon-genome-counts-20261122"
out = out / "counts"
b = read_bundle(run / "result/prepared.h5")
assert len(b.loci) == 0
counts = b.prepared().genes.count.reshape(len(b.barcodes), -1).T
segments = pd.read_csv(run / "result/segments.tsv", sep="\t")
rna = np.load(run / "site-emissions.npy", mmap_mode="r")
saved = np.load(run / "region-evidence.npz")["likelihoods"]
reference = (
    pd.read_csv(
        run.parent
        / "watermelon-genome-unified-dual-20261117/event_filters-genomic_profile/groups-labelled.tsv",
        sep="\t",
    )
    .set_index("barcode")
    .loc[list(b.barcodes)]
)
aliases = reference.barcode_alias.to_numpy()
ann = read_gene_coordinates(
    (run.parents[2] / ".preprocessing/resources/genes").resolve()
).rename(columns={"start": "gene_start", "end": "gene_end"})
islands = _gene_islands(ann)
classes = np.array([s.total_cn for s in TotalCNModel6States().states])
assert len(np.unique(classes)) == rna.shape[-1] == saved.shape[-1]
rows = []
for idx, row in segments.iterrows():
    m = np.fromstring(row.marker_indices.strip("(),"), sep=",", dtype=int)
    a, z = m[0], m[-1] + 1
    raw = rna[:, a:z]
    full = raw.sum(1)
    np.testing.assert_allclose(
        full - full.max(1, keepdims=True), saved[:, idx], atol=2e-7, rtol=0
    )
    _, post, _, edges, _ = fit_region(saved[:, idx], draws=512, seed=7311 + 10 * idx)
    if not np.any(edges):
        continue
    states = post.argmax(1)
    bounds = spans(b.grid.start[a:z], islands[row.chromosome])
    units = np.add.reduceat(raw, [k for k, _ in bounds], axis=1)
    inner, flanks = expression_windows(
        b, counts, segments, idx, islands[row.chromosome], m
    )
    for i, j in zip(*np.where(np.triu(edges, 1))):
        left, right = states[i], states[j]
        guards = []
        for k, own, alt in [(i, left, right), (j, right, left)]:
            v = units[k, :, own] - units[k, :, alt]
            guards.append(
                full[k, own] - full[k, alt] - np.sort(np.maximum(v, 0))[-2:].sum()
            )
        low, high = sorted([left, right], key=lambda k: classes[k])
        tests = []
        for x in flanks.values():
            val = np.nan
            if min(len(inner), len(x)) >= 2:
                hi = (states == high) & (post.sum(1) > 0)
                lo = (states == low) & (post.sum(1) > 0)
                di, vi = set_score(inner, hi, lo)
                df, vf = set_score(x, hi, lo)
                if vi + vf > 0:
                    val = (di - df) / np.sqrt(vi + vf)
            tests.append(val)
        score = min(guards)
        retain = score > np.log(10) and (
            not flanks or all(np.isfinite(v) and v > ndtri(0.95) for v in tests)
        )
        rows.append(
            (
                row.segment_id,
                row.chromosome,
                aliases[i],
                aliases[j],
                classes[left],
                classes[right],
                score,
                ",".join(map(str, tests)),
                retain,
            )
        )
t = pd.DataFrame(
    rows,
    columns=[
        "region",
        "chromosome",
        "barcode1",
        "barcode2",
        "cn1",
        "cn2",
        "two",
        "flank_z",
        "accepted",
    ],
)
t.to_csv(out / "contrasts.tsv", sep="\t", index=False)

from report import report

report("counts")
