"""Bounded native-phase validation against frozen real-data inputs.

The saved site likelihoods contain depth and alleles, but no RNA-derived phase
potential: the producer used phase_paths, which only changed its transitions.
We replace those transitions with the genetic prior. Calibration/depth settings
are frozen for this comparison; this is not full new-pipeline validation.

Example:
  python benchmarks/validate_native_phase.py rbl1 chr11 55000000 78000000 --search
"""

import argparse
import hashlib
import json
import logging
import os
import pickle
import resource
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter, process_time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/bcnv-native-phase-matplotlib")

import numpy as np
import pandas as pd

from barcodecnv import DepthOptions, api
from barcodecnv.cohort_variational import VariationalCohortEvidence
from barcodecnv.phase_paths import compress_phase, prior_phase_process
from barcodecnv.shared_boundaries import _blocks
from barcodecnv.software_identity import software_identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("rbl1", "rbl1-counts", "watermelon"))
    parser.add_argument("chromosome")
    parser.add_argument("start", type=int)
    parser.add_argument("end", type=int)
    parser.add_argument("--search", action="store_true")
    parser.add_argument("--common-counts-start", action="store_true")
    parser.add_argument("--accelerate-profiles", action="store_true")
    parser.add_argument("--phase-inner-iterations", type=int, default=0)
    parser.add_argument("--focal-candidates", type=int, default=0)
    parser.add_argument(
        "--redraw-strength",
        type=float,
        help="jointly profile segment frequencies and resets during cut discovery",
    )
    parser.add_argument(
        "--fixed-boundaries",
        type=Path,
        help="evaluate a frozen shared-cuts domain and its fitted resets",
    )
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--phase-components", type=int, default=2)
    parser.add_argument(
        "--shared-reference",
        action="store_true",
        help="exercise the experimental coupled reference candidate with supplied frozen calibration",
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--partition",
        type=Path,
        help="TSV of fixed barcode memberships for shared-reference evaluation",
    )
    parser.add_argument("--partition-column", default="group")
    parser.add_argument("--ase-annotation", type=Path)
    parser.add_argument("--ase-probability", type=float, default=0.0)
    parser.add_argument("--ase-bins", type=int, default=32)
    parser.add_argument(
        "--evidence",
        choices=("dual", "depth", "alleles"),
        default="dual",
        help="channel ablation on the same dual marker grid and state prior",
    )
    args = parser.parse_args()
    if args.accelerate_profiles and (args.redraw_strength is None or not args.search):
        parser.error(
            "--accelerate-profiles requires frequency-profiled boundary discovery"
        )
    if args.phase_inner_iterations < 0 or (
        args.phase_inner_iterations
        and (args.redraw_strength is None or args.dataset == "rbl1-counts")
    ):
        parser.error("extra phase iterations require a dual frequency fit")
    if args.redraw_strength is not None and (
        not args.shared_reference
        or args.phase_components != 2
        or not np.isfinite(args.redraw_strength)
        or args.redraw_strength <= 0
    ):
        parser.error(
            "redraw profiling needs a positive strength and --shared-reference with the initial phase sectors"
        )
    if args.common_counts_start and args.dataset != "rbl1-counts":
        parser.error("--common-counts-start requires counts-only data")
    if args.fixed_boundaries and (args.search or not args.shared_reference):
        parser.error(
            "--fixed-boundaries is a fixed-geometry shared-reference evaluation"
        )
    if args.dataset == "rbl1-counts" and (
        not args.shared_reference or args.evidence != "dual" or args.ase_probability
    ):
        parser.error(
            "the counts dataset uses --shared-reference and its own counts-only model"
        )
    if args.partition and not args.shared_reference:
        parser.error("--partition requires --shared-reference")
    if args.evidence != "dual" and not args.shared_reference:
        parser.error("channel ablation requires --shared-reference")
    if args.ase_probability and (
        not args.shared_reference or not args.ase_annotation or args.evidence == "depth"
    ):
        parser.error("ASE needs shared-reference allele evidence and gene coordinates")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("barcodecnv").setLevel(logging.DEBUG)
    root = Path(__file__).resolve().parents[1]
    run = (
        root
        / "benchmarks/results"
        / {
            "rbl1": "rbl1-genome-include-dual-20261117",
            "rbl1-counts": "rbl1-genome-include-counts-20261117",
            "watermelon": "watermelon-genome-unified-dual-20261117",
        }[args.dataset]
    )
    run = run.resolve()
    metadata = json.loads((run / "prepared.json").read_text())
    if (
        not args.shared_reference
        and metadata["phase"] != "saved shared discovery phase paths"
    ):
        raise ValueError(
            "cached factors are not certified free of phase unary potentials"
        )
    with (run / "worker-meta.pkl").open("rb") as stream:
        model = pickle.load(stream)["model"]
    prepared = api.load_prepared(Path(metadata["source"]) / "discovery/prepared.h5")
    data = prepared.bundle.prepared()
    partition = None
    if args.partition:
        frame = pd.read_csv(args.partition, sep="\t", dtype=str)
        members = frame.set_index("barcode")[args.partition_column]
        if not members.index.is_unique or set(members.index) != set(data.group_ids):
            raise ValueError("partition barcodes must match the full assessed cohort")
        members = members.loc[list(data.group_ids)]
        if members.isna().any() or (members == "0").any():
            raise ValueError("partition needs a resolved membership for every barcode")
        group_names, membership = np.unique(members.to_numpy(), return_inverse=True)
        partition = membership + 1
    options = api.SharedBoundaryOptions(
        search_threads=args.threads, focal_candidates=args.focal_candidates
    )
    regions = [(args.chromosome, args.start, args.end)]
    used_depth = (
        DepthOptions.cohort_robust(likelihood_threads=1)
        if args.shared_reference
        else DepthOptions()
    )
    dual = prepared.kind == "dual"
    blocks = list(
        _blocks(
            data,
            regions,
            options,
            dual=dual,
            depth_options=used_depth,
            shared_reference=args.shared_reference,
        )
    )
    if len(blocks) != 1:
        raise ValueError(f"select a single assessed domain; got {len(blocks)}")
    ix = blocks[0]
    fixed_cuts, fixed_resets = (0, len(ix)), []
    geometry = []
    if args.fixed_boundaries:
        boundary = pd.read_csv(args.fixed_boundaries, sep="\t")
        limits = boundary[boundary.kind == "assessment_limit"].coordinate.tolist()
        if limits != [args.start, args.end] or set(boundary.chromosome) != {
            args.chromosome
        }:
            raise ValueError(
                "frozen boundary table must match the full requested domain"
            )
        left, right = data.grid.end[ix[:-1]], data.grid.start[ix[1:]] - 1
        internal = boundary[boundary.kind == "inferred_change"]
        if len(internal) and not len(left):
            raise ValueError("frozen cuts cannot be represented on a single marker")
        chosen = []
        for row in internal.itertuples():
            distance = np.maximum(
                0, np.maximum(left - row.coordinate, row.coordinate - right)
            )
            gap = int(np.argmin(distance))
            chosen.append(gap + 1)
            geometry.append(
                dict(
                    frozen_coordinate=int(row.coordinate),
                    gap_start=int(left[gap]),
                    gap_end=int(right[gap]),
                    displacement=int(distance[gap]),
                )
            )
        if any(b <= a for a, b in zip(chosen, chosen[1:])):
            raise ValueError("frozen cuts do not map to distinct ordered marker gaps")
        fixed_cuts = (0, *chosen, len(ix))
        fixed_resets = internal.reset_probability.to_list()
    active_reads = (data.alleles.het > 0) & np.isin(
        data.loci.marker[data.alleles.locus], ix
    )
    with_reads = active_reads & ((data.alleles.h1 + data.alleles.h2) > 0)
    if args.evidence == "depth":
        data = replace(
            data, alleles=replace(data.alleles, het=np.zeros_like(data.alleles.het))
        )
    elif args.evidence == "alleles":
        data = replace(
            data, genes=replace(data.genes, weight=np.zeros_like(data.genes.weight))
        )
    out = (
        args.out
        or root
        / "benchmarks/results/native-phase-validation-20261118"
        / f"{args.dataset}-{args.chromosome}-{args.start}-{args.end}"
    )
    out.mkdir(parents=True, exist_ok=False)
    shutil.copytree(
        root / "src/barcodecnv",
        out / "source/barcodecnv",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    info = dict(
        dataset=args.dataset,
        region=regions[0],
        markers=len(ix),
        barcodes=len(data.group_ids),
        states=len(model.states),
        evidence_channels=args.evidence if dual else "counts",
        domain_gene_ids=[
            prepared.bundle.gene_ids[i]
            for i in np.flatnonzero(np.isin(prepared.bundle.gene_markers, ix))
        ],
        observed_heterozygous_sites=len(np.unique(data.alleles.locus[with_reads])),
        allele_observations=int(
            (data.alleles.h1[with_reads] + data.alleles.h2[with_reads]).sum()
        ),
        input_run=str(run),
        calibration=metadata["parameters"],
        depth_options=metadata["depth_options"],
        software=software_identity(),
        phase="native genetic prior; no discovery posterior" if dual else "counts only",
        search=args.search,
        threads=args.threads,
        phase_component_budget=args.phase_components,
        status="running",
        pid=os.getpid(),
    )
    shutil.copyfile(__file__, out / "runner.py")
    info["arguments"] = sys.argv[1:]
    if args.partition:
        # The replay runs in a fresh directory and needs a stable input path.
        info["arguments"].extend(["--partition", str(args.partition.resolve())])
        info["partition_labels"] = group_names.tolist()
        info["partition_column"] = args.partition_column
    inputs = [
        run / "worker-meta.pkl",
        run / "prepared.json",
        Path(metadata["source"]) / "discovery/prepared.h5",
    ]
    if not args.shared_reference:
        inputs.append(run / "site-emissions.npy")
    if args.partition:
        inputs.append(args.partition.resolve())
    if args.ase_annotation:
        inputs.append(args.ase_annotation.resolve())
        info["arguments"].extend(
            ["--ase-annotation", str(args.ase_annotation.resolve())]
        )
    fingerprints = {}
    if args.fixed_boundaries:
        inputs.append(args.fixed_boundaries.resolve())
        info["arguments"].extend(
            ["--fixed-boundaries", str(args.fixed_boundaries.resolve())]
        )
        info["fixed_geometry"] = geometry
    for path in inputs:
        with path.open("rb") as stream:
            fingerprints[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    info["input_sha256"] = fingerprints
    if args.shared_reference:
        from barcodecnv.cohort_reference import SharedReferenceCohortEvidence
        from barcodecnv.model import Parameters
        from barcodecnv.workspaces import DepthParameters

        hosts = None
        if args.ase_probability:
            from barcodecnv.gene_ase import locus_hosts

            hosts, names = locus_hosts(data, ix, args.ase_annotation)
            info.update(
                ase_host_genes=names,
                ase_probability=args.ase_probability,
                ase_bins=args.ase_bins,
                assigned_allele_sites=len(
                    np.unique(
                        data.alleles.locus[
                            with_reads & (hosts[data.alleles.locus] >= 0)
                        ]
                    )
                ),
            )
        work = SharedReferenceCohortEvidence.from_data(
            data,
            model,
            (Parameters if dual else DepthParameters)(**metadata["parameters"]),
            used_depth,
            marker_indices=ix,
            allele_hosts=hosts,
            ase_probability=args.ase_probability,
            ase_bins=args.ase_bins,
        )
        if partition is not None:
            work = work.with_partition(partition)
        info.update(
            engine="experimental shared reference and native phase",
            depth_options=vars(used_depth),
            source_depth_options=metadata["depth_options"],
            outlier_center="dosage",
            genes=work.reference.depth.shape[1],
            genes_without_reference=int(
                (~np.any(work.reference.depth.expected > 0, axis=0)).sum()
            ),
            calibration_status="frozen independent-reference calibration; not refitted for this model",
        )
    else:
        raw = np.load(run / "site-emissions.npy", mmap_mode="r")[:, ix]
        phase = compress_phase(prior_phase_process(data, model), ix)
        work = VariationalCohortEvidence(raw, model.initial, phase)
    (out / "summary.json").write_text(json.dumps(info, indent=2) + "\n")
    started = perf_counter()

    def checkpoint(row):
        row["elapsed_seconds"] = perf_counter() - started
        pending = out / "progress.pending.json"
        pending.write_text(
            json.dumps(
                row,
                indent=2,
                default=lambda v: v.item() if isinstance(v, np.generic) else v.tolist(),
            )
            + "\n"
        )
        pending.replace(out / "progress.json")

    try:
        if args.search and args.redraw_strength is not None:
            result = work.search_redraws(
                options,
                strength=args.redraw_strength,
                common_counts_start=args.common_counts_start,
                phase_inner_iterations=args.phase_inner_iterations,
                on_iteration=checkpoint,
                accelerate_profiles=args.accelerate_profiles,
            )
            posterior, trace, converged = (
                result.posterior,
                result.trace,
                result.converged,
            )
            cuts, resets, score = result.cuts, result.profile.resets, result.score
            profile = result.profile
        elif args.search:
            result = work.search(
                options,
                max_phase_components=args.phase_components,
                on_iteration=checkpoint,
                **({"common_counts_start": True} if args.common_counts_start else {}),
            )
            posterior, trace, converged = (
                result.posterior,
                result.trace,
                result.converged,
            )
            cuts, resets = result.cuts, result.transitions.resets
            score = result.score
        else:
            cuts, resets = fixed_cuts, fixed_resets
            posterior, trace, converged = work.infer(
                cuts,
                resets,
                max_iterations=200,
                **({"common_counts_start": True} if args.common_counts_start else {}),
                max_phase_components=args.phase_components,
            )
            score = posterior.log_evidence_lower_bound
            if args.redraw_strength is not None:
                from barcodecnv.segment_frequencies import refit_frequencies

                info["fixed_prior_initialization_score"] = score
                posterior, profile, trace, converged = refit_frequencies(
                    work,
                    posterior,
                    resets,
                    strength=args.redraw_strength,
                    reset_prior=options.reset_prior,
                    max_iterations=200,
                    phase_inner_iterations=args.phase_inner_iterations,
                )
                resets = profile.resets
                score = profile.score - options.boundary_penalty * (len(cuts) - 2)
        if args.redraw_strength is not None:
            info.update(
                accelerate_profiles=args.accelerate_profiles,
                phase_inner_iterations=args.phase_inner_iterations,
                redraw_strength=args.redraw_strength,
                reset_prior=options.reset_prior,
                boundary_penalty=options.boundary_penalty,
                frequency_penalty=profile.frequency_penalty,
                reset_penalty=profile.reset_penalty,
            )

    except Exception as exc:
        info.update(
            status="failed",
            error=type(exc).__name__,
            detail=str(exc),
            seconds=perf_counter() - started,
        )
        (out / "summary.json").write_text(json.dumps(info, indent=2) + "\n")
        raise
    posterior.cohort_evidence(model, data.grid, ix).to_csv(
        out / "cohort_evidence.tsv", sep="\t", index=False
    )
    cn_change, phase_change = posterior.change_probabilities()
    phase_laws = [p.markov_parameters() for p in posterior.phase_chains]
    extra = {}
    if args.shared_reference:
        references = posterior.reference_factors
        factors = [g for r in references for g in r.genes]
        extra = dict(
            reference_expected_log_likelihood=np.array(
                [r.expected_log_likelihood for r in references]
            ),
            reference_constants=np.array([r.constant for r in references]),
            reference_quadrature_offsets=np.r_[
                0, np.cumsum([len(g.nodes) for g in factors])
            ],
            reference_nodes=np.concatenate([np.empty(0), *[g.nodes for g in factors]]),
            reference_weights=np.concatenate(
                [np.empty(0), *[g.weights for g in factors]]
            ),
            reference_genes=np.array([[g.gene for g in r.genes] for r in references]),
        )
        info["initialization_scores"] = posterior.initialization_scores
        if posterior.profiled_frequencies is not None:
            extra["profiled_frequencies"] = posterior.profiled_frequencies
        if partition is not None:
            extra.update(
                clone_labels=posterior.clone_labels,
                barcode_to_clone=posterior.barcode_to_clone,
                clone_cn=posterior.clone_probabilities,
            )
        if work.ase is not None:
            extra.update(
                ase_barcode_host=work.ase.units,
                ase_ratio_grid=work.ase.ratios,
                ase_component_probabilities=np.array(
                    [v.probabilities for v in posterior.ase_factors]
                ),
                ase_component_negative_kl=np.array(
                    [v.constant for v in posterior.ase_factors]
                ),
            )
    np.savez_compressed(
        out / "posterior.npz",
        marker_indices=ix,
        cuts=cuts,
        resets=resets,
        cn=posterior.barcode_probabilities,
        phase=posterior.phase_probabilities,
        cn_change=cn_change,
        phase_change=phase_change,
        component_weights=posterior.component_weights,
        component_phase_marginals=np.array([p[0] for p in phase_laws]),
        component_phase_transitions=np.array([p[1] for p in phase_laws]),
        component_cn_emissions=np.array(
            [
                [chain.emission for chain in component]
                for component in posterior.cn_chains
            ]
        ),
        cn_initial=posterior.cn_chains[0][0].engine.initial,
        cn_transitions=posterior.cn_chains[0][0].engine.transitions,
        **extra,
    )
    info.update(
        status="complete",
        process_cpu_seconds=process_time(),
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        seconds=perf_counter() - started,
        converged=converged,
        cuts=cuts,
        cut_coordinates=[int(data.grid.end[ix[c - 1]]) for c in cuts[1:-1]],
        score=score,
        log_evidence_lower_bound=posterior.log_evidence_lower_bound,
        trace=trace,
        maximum_phase_switch=float(phase_change.max(initial=0)),
        phase_component_anchors=posterior.phase_anchors,
    )
    (out / "summary.json").write_text(
        json.dumps(
            info,
            indent=2,
            default=lambda v: v.item() if isinstance(v, np.generic) else v.tolist(),
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                k: info[k]
                for k in (
                    "dataset",
                    "markers",
                    "barcodes",
                    "seconds",
                    "converged",
                    "cut_coordinates",
                    "maximum_phase_switch",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
