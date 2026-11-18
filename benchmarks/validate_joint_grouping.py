"""Fit a common clone partition to saved, label-free joint boundary domains.

Example: python benchmarks/validate_joint_grouping.py OUT SEARCH_A SEARCH_B
All inputs must be complete, converged, shared-reference runs on one cohort.
Read optional external comparison labels only after fitting.
"""

import argparse
import hashlib
import json
import pickle
import resource
import shutil
from dataclasses import asdict
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np
import pandas as pd

from barcodecnv import DepthOptions, api
from barcodecnv.cohort_partition import fit_joint_clones
from barcodecnv.cohort_reference import SharedReferenceCohortEvidence
from barcodecnv.count_boundary_transitions import reset_log_prior
from barcodecnv.gene_annotation import gene_spans
from barcodecnv.gene_ase import ASEPosterior, locus_hosts
from barcodecnv.hmm import HMMEngine
from barcodecnv.model import Parameters
from barcodecnv.reference_variational import ReferenceUpdate
from barcodecnv.segment_frequencies import (
    RedrawProfile,
    _profiled_posterior,
    frequency_log_prior,
    refit_frequencies,
)
from barcodecnv.software_identity import software_identity
from barcodecnv.workspaces import DepthParameters


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def restore_domain(folder, meta, prepared, model, annotations, *, data=None):
    if (
        meta["status"] != "complete"
        or not meta["converged"]
        or "partition_column" in meta
        or not meta.get("engine", "").startswith("experimental shared reference")
        or meta.get("evidence_channels", "dual") not in ("dual", "counts")
    ):
        raise ValueError(f"expected an unlabelled joint fit: {folder}")
    if data is None:
        data = prepared.bundle.prepared()
    pars = (Parameters if prepared.kind == "dual" else DepthParameters)(
        **meta["calibration"]
    )
    annotation = None
    with np.load(folder / "posterior.npz") as saved:
        ix, cuts, resets = (
            saved["marker_indices"],
            tuple(saved["cuts"]),
            saved["resets"],
        )
        if meta.get("ase_probability"):
            args = meta["arguments"]
            path = Path(args[len(args) - 1 - args[::-1].index("--ase-annotation") + 1])
            if path not in annotations:
                annotations[path] = gene_spans(path)
            annotation, names = locus_hosts(data, ix, annotations[path])
            if [list(g) for g in names] != meta["ase_host_genes"]:
                raise ValueError("allele host assignment changed")
        work = SharedReferenceCohortEvidence.from_data(
            data,
            model,
            pars,
            DepthOptions(**meta["depth_options"]),
            marker_indices=ix,
            allele_hosts=annotation,
            ase_probability=meta.get("ase_probability", 0),
            ase_bins=meta.get("ase_bins", 32),
        )
        phase = tuple(
            HMMEngine(transition, initial[0]).infer(np.zeros_like(initial))
            for initial, transition in zip(
                saved["component_phase_marginals"], saved["component_phase_transitions"]
            )
        )
        # Expected log factors and their total entropy/prior constant suffice for
        # the first conditional update. The following nuisance refit recomputes
        # every gene's quadrature law from the original observations.
        references = tuple(
            ReferenceUpdate(terms, float(c), ())
            for terms, c in zip(
                saved["reference_expected_log_likelihood"], saved["reference_constants"]
            )
        )
        ase = ()
        if annotation is not None:
            np.testing.assert_array_equal(saved["ase_barcode_host"], work.ase.units)
            ase = tuple(
                ASEPosterior(weights, float(c))
                for weights, c in zip(
                    saved["ase_component_probabilities"],
                    saved["ase_component_negative_kl"],
                )
            )
        anchors = tuple(
            tuple(tuple(pair) for pair in component)
            for component in meta["phase_component_anchors"]
        )
        restored = work._restore(
            SimpleNamespace(
                phase_anchors=anchors, reference_factors=references, ase_factors=ase
            )
        )
        scorer = restored._conditional(phase, restored._phase_constants(phase))
        if meta.get("redraw_strength") is None:
            post = restored._posterior(scorer, phase, cuts, resets)
        else:
            strength = meta["redraw_strength"]
            # The first archived runner used the fixed SharedBoundaryOptions
            # default Beta(1,2). New snapshots record the shapes explicitly.
            beta = tuple(meta.get("reset_prior", (1.0, 2.0)))
            freq = saved["profiled_frequencies"]
            fp = frequency_log_prior(work.prior, freq, strength)
            rp = reset_log_prior(resets, *beta)
            np.testing.assert_allclose(
                [fp, rp],
                [meta["frequency_penalty"], meta["reset_penalty"]],
                atol=1e-8,
                rtol=0,
            )
            profile = RedrawProfile(
                freq,
                resets,
                meta["log_evidence_lower_bound"],
                fp,
                rp,
                (),
                meta["converged"],
            )
            post = _profiled_posterior(
                restored,
                scorer,
                scorer.segment_emissions(cuts),
                phase,
                profile,
                cuts,
                strength,
                beta,
            )
        np.testing.assert_allclose(
            post.log_evidence_lower_bound,
            meta["log_evidence_lower_bound"],
            atol=1e-7,
            rtol=0,
        )
        np.testing.assert_allclose(
            post.barcode_probabilities, saved["cn"], atol=1e-9, rtol=0
        )
    return work, post, resets


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("domains", type=Path, nargs="+")
    ap.add_argument(
        "--profile-strength",
        type=float,
        help="profile segment frequencies on the saved geometry before grouping",
    )
    ap.add_argument(
        "--common-clone-start",
        action="store_true",
        help="also initialize all informative barcodes as one clone",
    )
    ap.add_argument(
        "--save-native",
        action="store_true",
        help="write a self-contained native result under native/ for regional review and gene calls",
    )
    ap.add_argument("--comparison", type=Path)
    ap.add_argument("--column", default="clone")
    args = ap.parse_args()
    if args.profile_strength is not None and (
        not np.isfinite(args.profile_strength) or args.profile_strength <= 0
    ):
        ap.error("profile strength must be positive")
    folders = [f.resolve() for f in args.domains]
    metadata = [json.loads((f / "summary.json").read_text()) for f in folders]
    inputs = {}
    for folder, meta in zip(folders, metadata):
        for name, expected in meta["input_sha256"].items():
            if name not in inputs:
                inputs[name] = digest(name)
            if inputs[name] != expected:
                raise ValueError(f"frozen input changed: {name}")
        for name in ("summary.json", "posterior.npz"):
            inputs[str(folder / name)] = digest(folder / name)
    if len({m["input_run"] for m in metadata}) != 1:
        raise ValueError("joint grouping requires the same frozen input run")
    run = Path(metadata[0]["input_run"])
    prepared = api.load_prepared(
        next(Path(k) for k in inputs if k.endswith("/discovery/prepared.h5"))
    )
    with (run / "worker-meta.pkl").open("rb") as f:
        model = pickle.load(f)["model"]
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, args.out / "runner.py")
    shutil.copytree(
        Path(__file__).resolve().parents[1] / "src/barcodecnv",
        args.out / "source/barcodecnv",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    opts = api.CloneProfileOptions()
    info = dict(
        software=software_identity(),
        input_sha256=inputs,
        domains=list(map(str, folders)),
        profile_strength=args.profile_strength,
        common_clone_start=args.common_clone_start,
        save_native=args.save_native,
        options=asdict(opts),
        status="running",
    )
    manifest = args.out / "summary.json"
    manifest.write_text(json.dumps(info, indent=2) + "\n")
    start = perf_counter()
    try:
        annotations = {}
        data = prepared.bundle.prepared()
        fits = [
            restore_domain(f, m, prepared, model, annotations, data=data)
            for f, m in zip(folders, metadata)
        ]
        del data
        if args.profile_strength is not None:
            refreshed = []
            info["initial_frequency_refits"] = []
            for w, post, r in fits:
                post, profile, trace, ok = refit_frequencies(
                    w,
                    post,
                    r,
                    strength=args.profile_strength,
                    reset_prior=post.reset_prior or (1.0, 2.0),
                )
                info["initial_frequency_refits"].append(
                    dict(
                        converged=ok,
                        iterations=len(trace) - 1,
                        score=profile.score,
                        last_improvement=trace[-1] - trace[-2],
                    )
                )
                refreshed.append((w, post, profile.resets))
            fits = refreshed
        fitted = fit_joint_clones(fits, opts, common_start=args.common_clone_start)
        if args.save_native:
            from barcodecnv.cohort_partition import grouped_result

            grouped_result(prepared, fits, fitted).save(args.out / "native")
        barcodes = list(prepared.bundle.barcodes)
        groups = pd.DataFrame(dict(barcode=barcodes, group=fitted["groups"]))
        groups.to_csv(args.out / "groups.tsv", sep="\t", index=False)
        for i, (p, resets) in enumerate(zip(fitted["posteriors"], fitted["resets"])):
            workspace = fits[i][0]
            p.cohort_evidence(
                model,
                workspace.reference.depth.data.grid,
                workspace.marker_indices,
                barcode_mask=fitted["groups"] > 0,
            ).to_csv(
                args.out / f"domain-{i + 1}-cohort_evidence.tsv", sep="\t", index=False
            )
            extra = (
                {"profiled_frequencies": p.profiled_frequencies, "resets": resets}
                if p.profiled_frequencies is not None
                else {}
            )
            np.savez_compressed(
                args.out / f"domain-{i + 1}.npz",
                cn=p.barcode_probabilities,
                phase=p.phase_probabilities,
                component_weights=p.component_weights,
                **extra,
            )
        if args.comparison:
            table = pd.read_csv(args.comparison, sep="\t")
            id_column = "barcode" if "barcode" in table else "lineage_barcode"
            review = table.set_index(id_column, verify_integrity=True).loc[
                barcodes, args.column
            ]
            pd.crosstab(groups.group.to_numpy(), review.to_numpy()).to_csv(
                args.out / "overlap.tsv", sep="\t"
            )
            info.update(
                comparison=str(args.comparison.resolve()),
                comparison_sha256=digest(args.comparison),
                comparison_column=args.column,
            )
        info.update(
            status="complete",
            process_cpu_seconds=process_time(),
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            groups=len(set(fitted["groups"]) - {0}),
            converged=fitted["converged"],
            score=fitted["score"],
            history=fitted["history"],
            initializations=fitted["initializations"],
            seconds=perf_counter() - start,
        )
    except Exception as exc:
        info.update(status="failed", error=str(exc))
        raise
    finally:
        manifest.write_text(
            json.dumps(info, indent=2, default=lambda a: a.item()) + "\n"
        )


if __name__ == "__main__":
    main()
