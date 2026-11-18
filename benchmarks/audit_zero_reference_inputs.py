"""Inventory expressed zero-reference genes and test common-fold invariance on real counts."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from validate_joint_grouping import digest

from barcodecnv import DepthOptions, api
from barcodecnv.joint_reference import JointDepthLikelihood
from barcodecnv.software_identity import software_identity
from barcodecnv.workspaces import DepthParameters


def audit(domain):
    meta = json.loads((domain / "summary.json").read_text())
    path = next(k for k in meta["input_sha256"] if k.endswith("/discovery/prepared.h5"))
    if digest(path) != meta["input_sha256"][path]:
        raise ValueError(f"prepared input changed: {path}")
    b = api.load_prepared(path).bundle
    counts = np.asarray(b.expression.sum(1)).ravel()
    chrom = np.asarray(b.grid.chrom)[b.gene_markers]
    zero = b.reference_fractions == 0
    expressed = zero & (counts > 0)
    info = dict(
        prepared_sha256=meta["input_sha256"][path],
        genes=len(counts),
        barcodes=len(b.barcodes),
        zero_reference_genes=int(zero.sum()),
        expressed_zero_reference_genes=int(expressed.sum()),
        compartments={},
    )
    data = b.prepared()
    opts = DepthOptions(**meta["depth_options"])
    params = DepthParameters(**{k: meta["calibration"][k] for k in ["mu", "alpha"]})
    for name, mask in (
        ("nuclear", chrom != "chrMT"),
        ("mitochondrial", chrom == "chrMT"),
    ):
        use = expressed & mask
        x = dict(
            genes=int(use.sum()),
            rescue_counts=int(counts[use].sum()),
            all_counts=int(counts[mask].sum()),
        )
        info["compartments"][name] = x
        if not use.any():
            continue
        # Exercise the highest-count gene, where a spurious absolute anchor would be strongest.
        gene = np.where(use)[0][counts[use].argmax()]
        g = data.genes
        ix = g.gene == gene
        sample = replace(
            data,
            genes=replace(
                g, **{k: v[ix] if v is not None else None for k, v in vars(g).items()}
            ),
        )
        depth = JointDepthLikelihood(
            sample, api.TotalCNModel6States(), opts, outlier_center="dosage"
        )
        values = [
            depth.gene_log_likelihood(0, np.full(len(b.barcodes), fold), params)
            for fold in [0.5, 1.0, 1.5]
        ]
        x.update(
            test_gene=b.gene_ids[gene],
            gene_counts=int(counts[gene]),
            log_likelihoods=values,
            max_common_fold_log_difference=float(np.ptp(values)),
        )
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("domains", nargs="+", type=Path)
    args = parser.parse_args()
    reports = {str(p): audit(p) for p in args.domains}
    with args.out.open("x") as stream:
        json.dump(
            dict(
                software=software_identity(),
                source_sha256=digest(__file__),
                folds=[0.5, 1.0, 1.5],
                inputs=reports,
            ),
            stream,
            indent=2,
        )
        stream.write("\n")
