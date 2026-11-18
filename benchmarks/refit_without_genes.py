"""Compare two fixed barcode partitions before and after omitting specified genes.

Keep the discovery geometry, marker grid, whole-library exposures and calibration.
Drop expression records of each gene and observed allele records overlapping its
annotated span. Refit CN, reference scales, phase, ASE, frequencies and resets.
Scores are comparable between the two partitions on the same observations.
"""

import argparse
import json
import pickle
from dataclasses import replace
from pathlib import Path

import numpy as np
from attribute_clone_splits import read_labels
from validate_joint_grouping import digest, restore_domain

from barcodecnv import api
from barcodecnv.cohort_reference import SharedReferenceCohortEvidence
from barcodecnv.gene_annotation import gene_spans
from barcodecnv.gene_ase import locus_hosts
from barcodecnv.segment_frequencies import _relax_frequencies
from barcodecnv.software_identity import software_identity


def subset(records, mask):
    return replace(
        records,
        **{k: v[mask] if v is not None else None for k, v in vars(records).items()},
    )


def compare(args):
    meta = json.loads((args.domain / "summary.json").read_text())
    files = dict(meta["input_sha256"])
    for path, expected in files.items():
        if digest(path) != expected:
            raise ValueError(f"input changed: {path}")
    for path in (
        args.domain / "posterior.npz",
        args.domain / "summary.json",
        args.fitted,
        args.reviewed,
        args.annotation,
    ):
        files[str(path.resolve())] = digest(path)
    prepared = api.load_prepared(
        next(p for p in files if p.endswith("/discovery/prepared.h5"))
    )
    with (Path(meta["input_run"]) / "worker-meta.pkl").open("rb") as stream:
        model = pickle.load(stream)["model"]
    annotations = {}
    work, post, resets = restore_domain(args.domain, meta, prepared, model, annotations)
    if post.profiled_frequencies is None:
        raise ValueError("requires a discovery fit with profiled frequencies")
    annotation = annotations.get(args.annotation.resolve())
    if annotation is None:
        annotation = gene_spans(args.annotation)
    data = work.reference.depth.data
    chrom, low, high = meta["region"]
    region = annotation.loc[
        (annotation.chromosome == chrom)
        & (annotation.end > low)
        & (annotation.start - 1 < high)
    ]
    ids = []
    for gene in args.gene:
        matches = region.loc[region.gene == gene]
        if matches.empty and "gene_name" in region:
            matches = region.loc[region.gene_name == gene]
        if len(matches) != 1:
            raise ValueError(
                f"gene must resolve to one annotated span in the domain: {gene}"
            )
        ids.append(matches.gene.iloc[0])
    selected = region.loc[region.gene.isin(ids)]
    removed_genes = np.flatnonzero(np.isin(prepared.bundle.gene_ids, ids))
    count_mask = ~np.isin(data.genes.gene, removed_genes)
    positions = data.loci.position[data.alleles.locus]
    remove = np.zeros(len(positions), bool)
    for gene in selected.itertuples():
        remove |= (positions >= gene.start) & (positions <= gene.end)
    if count_mask.all() and not remove.any():
        raise ValueError("selected genes have no observations in the fitted domain")
    reduced = replace(
        data,
        genes=subset(data.genes, count_mask),
        alleles=subset(data.alleles, ~remove),
    )
    labels = {}
    for name, path, col in (
        ("fitted", args.fitted, args.fitted_column),
        ("reviewed", args.reviewed, args.reviewed_column),
    ):
        labels[name] = (
            np.unique(read_labels(path, col, data.group_ids), return_inverse=True)[
                1
            ].ravel()
            + 1
        )
    report = dict(
        status="running",
        software=software_identity(),
        domain=str(args.domain.resolve()),
        input_sha256=files,
        omitted_genes=selected.gene.tolist(),
        removed_loci=len(np.unique(data.alleles.locus[remove])),
        fitted_column=args.fitted_column,
        reviewed_column=args.reviewed_column,
        phase_inner_iterations=args.phase_inner_iterations,
        fits=[],
    )
    with args.out.open("x") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")
    for label, sample in (("all", data), ("omitted", reduced)):
        hosts = None
        if work.ase is not None:
            hosts, names = locus_hosts(sample, work.marker_indices, annotation)
            if label == "all" and (
                [list(group) for group in names] != meta["ase_host_genes"]
                or not np.array_equal(np.flatnonzero(hosts >= 0), work.ase.host_loci)
                or not np.array_equal(hosts[work.ase.host_loci], work.ase.host_ids)
            ):
                raise ValueError("annotation changes the original ASE host assignments")
        w = SharedReferenceCohortEvidence.from_data(
            sample,
            model,
            work.reference.parameters,
            work.reference.depth.options,
            marker_indices=work.marker_indices,
            allele_hosts=hosts,
            ase_probability=meta.get("ase_probability", 0),
            ase_bins=meta.get("ase_bins", 32),
        )
        if tuple(w.anchors) != post.phase_anchors:
            raise ValueError("requires discovery with the original phase sectors")
        # Rebuild nuisance factors on this data using common discovery CN weights.
        phase, _ = w._update_phase(post.cn_chains, post.cuts)
        for name, z in labels.items():
            target = w.with_partition(z)
            target._reference, target._ase = w._reference.copy(), w._ase.copy()
            _, fit, trace, ok = _relax_frequencies(
                target,
                phase,
                post.cuts,
                post.profiled_frequencies,
                resets,
                post.redraw_strength,
                post.reset_prior,
                150,
                1e-7,
                phase_inner_iterations=args.phase_inner_iterations,
            )
            report["fits"].append(
                dict(
                    observations=label,
                    partition=name,
                    score=fit.score,
                    iterations=len(trace) - 1,
                    converged=ok,
                )
            )
            args.out.write_text(json.dumps(report, indent=2) + "\n")
    report["status"] = (
        "complete" if all(f["converged"] for f in report["fits"]) else "unconverged"
    )
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    if report["status"] != "complete":
        raise RuntimeError("one or more fixed-partition fits failed to converge")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("domain", "fitted", "reviewed", "annotation", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--gene", action="append", required=True)
    parser.add_argument("--fitted-column", default="group")
    parser.add_argument("--reviewed-column", default="clone")
    parser.add_argument("--phase-inner-iterations", type=int, default=8)
    compare(parser.parse_args())
