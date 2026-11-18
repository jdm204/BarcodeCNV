"""Profile expression calibration around a frozen joint fit, holding CN and phase fixed.

For a given phase sector and gene, optimizing its continuous scale distribution
contributes log Z = log integral exp(E_CN log L + log prior) to the ELBO.
Use the fitted sector weights after evaluating each sector separately. Allele,
CN, phase, and partition terms are constant throughout this comparison.
"""

import argparse
import json
import pickle
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
from validate_joint_grouping import digest, restore_domain

from barcodecnv import api
from barcodecnv.reference_variational import SharedReferenceFactors
from barcodecnv.software_identity import software_identity


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("domain", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--offset-step", type=float, default=0.15)
    ap.add_argument("--sigma-factor", type=float, default=1.25)
    args = ap.parse_args()
    if not np.isfinite(args.offset_step) or args.offset_step <= 0:
        ap.error("offset step must be positive and finite")
    if not np.isfinite(args.sigma_factor) or args.sigma_factor <= 1:
        ap.error("sigma factor must exceed one and be finite")

    domain = args.domain.resolve()
    meta = json.loads((domain / "summary.json").read_text())
    for key, value in meta["input_sha256"].items():
        if digest(key) != value:
            raise ValueError(f"input changed: {key}")
    prepared = api.load_prepared(
        next(k for k in meta["input_sha256"] if k.endswith("prepared.h5"))
    )
    with (Path(meta["input_run"]) / "worker-meta.pkl").open("rb") as stream:
        model = pickle.load(stream)["model"]
    work, post, _ = restore_domain(domain, meta, prepared, model, {})
    reference = work.reference
    data, options = reference.depth.data, reference.depth.options
    initial = reference.parameters
    sigma = np.sqrt(np.log1p(initial.alpha))
    candidates = [
        ("frozen", initial),
        ("lower_offset", replace(initial, mu=initial.mu - args.offset_step)),
        ("higher_offset", replace(initial, mu=initial.mu + args.offset_step)),
        (
            "lower_noise",
            replace(initial, alpha=np.expm1((sigma / args.sigma_factor) ** 2)),
        ),
        (
            "higher_noise",
            replace(initial, alpha=np.expm1((sigma * args.sigma_factor) ** 2)),
        ),
    ]
    probabilities = [
        np.stack([chain.probabilities for chain in chains]) for chains in post.cn_chains
    ]
    weights = post.component_weights
    saved_depth = 0.0
    for weight, ref, p in zip(
        weights, post.reference_factors, probabilities, strict=True
    ):
        per_segment = np.add.reduceat(
            ref.expected_log_likelihood, post.cuts[:-1], axis=1
        )
        saved_depth += weight * (ref.constant + np.sum(p * per_segment))
    referenced = np.array(
        [reference.depth._observations(g)[2] for g in reference.genes], dtype=bool
    )
    rows = []
    for label, parameters in candidates:
        trial = SharedReferenceFactors(
            data, model, parameters, options, work.marker_indices
        )
        gene_scores = np.zeros(len(trial.genes))
        for i, g in enumerate(trial.genes):
            marker = trial.local[int(trial.depth.markers[g])]
            segment = np.searchsorted(post.cuts, marker, side="right") - 1
            for weight, p in zip(weights, probabilities, strict=True):
                _, gene = trial.gene_update(g, p[:, segment])
                gene_scores[i] += weight * gene.log_normalizer
        if not rows:
            baseline = gene_scores.copy()
            if baseline.sum() < saved_depth - 1e-6:
                raise ArithmeticError(
                    "refitting gene scales lowered the fixed-chain bound"
                )
        change = gene_scores - baseline
        rows.append(
            dict(
                trial=label,
                mu=parameters.mu,
                alpha=parameters.alpha,
                referenced_delta=float(change[referenced].sum()),
                relative_delta=float(change[~referenced].sum()),
                elbo_delta=float(change.sum()),
            )
        )
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, args.out / "runner.py")
    info = dict(
        software=software_identity(),
        domain=str(domain),
        posterior_sha256=digest(domain / "posterior.npz"),
        summary_sha256=digest(domain / "summary.json"),
        input_sha256=meta["input_sha256"],
        referenced_genes=int(referenced.sum()),
        relative_genes=int((~referenced).sum()),
        frozen_scale_update_gain=float(baseline.sum() - saved_depth),
        settings=dict(offset_step=args.offset_step, sigma_factor=args.sigma_factor),
        trials=rows,
    )
    (args.out / "summary.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
