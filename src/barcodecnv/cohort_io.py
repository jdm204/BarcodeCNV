"""Versioned native clone results with one independently compressed archive per domain."""

import json
from dataclasses import asdict, fields
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .boundary_evidence import BoundaryChain
from .cohort_partition import CohortCloneResult, validate_disjoint_domains
from .cohort_reference import SharedReferenceCohortEvidence, SharedReferencePosterior
from .depth_controls import DepthOptions
from .evidence import load_prepared
from .gene_ase import ASEPosterior
from .hmm import HMMEngine, HMMPosterior
from .reference_variational import GeneScalePosterior, ReferenceUpdate
from .stage_codec import Decoder, Encoder
from .stage_io import (
    _configuration,
    _models,
    _parameters,
    _restore_configuration,
    write_snapshot,
)


def _pack_reference(ref):
    genes = ref.genes
    return dict(
        expected=ref.expected_log_likelihood,
        constant=ref.constant,
        genes=np.asarray([g.gene for g in genes], int),
        offsets=np.r_[0, np.cumsum([len(g.nodes) for g in genes], dtype=int)],
        nodes=np.concatenate([np.empty(0), *(g.nodes for g in genes)]),
        weights=np.concatenate([np.empty(0), *(g.weights for g in genes)]),
        normalizers=np.asarray([g.log_normalizer for g in genes], float),
        constants=np.asarray([g.constant for g in genes], float),
    )


def _unpack_reference(payload):
    nodes, weights, offsets = (payload[k] for k in ("nodes", "weights", "offsets"))
    if (
        len(offsets) != len(payload["genes"]) + 1
        or offsets[0] != 0
        or offsets[-1] != len(nodes)
        or len(nodes) != len(weights)
        or np.any(np.diff(offsets) < 0)
    ):
        raise ValueError("invalid gene quadrature offsets")
    genes = []
    for gene, a, z, normal, constant in zip(
        payload["genes"],
        offsets[:-1],
        offsets[1:],
        payload["normalizers"],
        payload["constants"],
        strict=True,
    ):
        genes.append(
            GeneScalePosterior(
                gene,
                nodes[a:z],
                weights[a:z],
                None if np.isnan(normal) else normal,
                constant,
            )
        )
    return ReferenceUpdate(payload["expected"], payload["constant"], tuple(genes))


def _save_domain(path, workspace, post, resets):
    ref = workspace.reference
    # These are the unrestricted segment-state chains produced by native grouping.
    chain = post.cn_chains[0][0]
    excluded = {"cn_chains", "phase_chains", "reference_factors", "ase_factors"}
    payload = dict(
        model=_configuration(ref.depth.model, _models()),
        parameters=_configuration(ref.parameters, _parameters()),
        depth_options=asdict(ref.depth.options),
        marker_indices=workspace.marker_indices,
        resets=resets,
        phase_initial=workspace.initial
        if ref.depth.model.evidence_kind == "dual"
        else None,
        ase=None
        if workspace.ase is None
        else dict(
            loci=workspace.ase.host_loci,
            hosts=workspace.ase.host_ids,
            probability=workspace.ase.probability,
            bins=len(workspace.ase.ratios),
        ),
        posterior={
            f.name: getattr(post, f.name)
            for f in fields(post)
            if f.name not in excluded
        },
        phase=[vars(p) for p in post.phase_chains],
        reference=[_pack_reference(r) for r in post.reference_factors],
        ase_laws=[vars(a) for a in post.ase_factors],
        cn_initial=chain.engine.initial,
        cn_transitions=chain.engine.transitions,
        cn_emissions=np.array(
            [[c.emission for c in component] for component in post.cn_chains]
        ),
    )
    enc = Encoder()
    descriptor = json.dumps(enc.encode(payload), allow_nan=False).encode()
    np.savez_compressed(
        path, descriptor=np.frombuffer(descriptor, dtype=np.uint8), **enc.arrays
    )


def save_cohort(result, out):
    if result.prepared is None:
        raise ValueError("a native grouping snapshot requires its prepared evidence")
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".cohort-") as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        result.prepared.write(stage / "prepared.h5")
        result.memberships.to_csv(stage / "groups.tsv", index=False, sep="\t")
        for i, (work, post, resets) in enumerate(result.domains):
            _save_domain(stage / f"domain-{i}.npz", work, post, resets)
        write_snapshot(result, stage, "cohort_grouping")
        stage.rename(out)
    return out


def _load_domain(path, source, prepared, labels):
    with np.load(path, allow_pickle=False) as arrays:
        d = Decoder(arrays).decode(json.loads(arrays["descriptor"].tobytes()))
    model = _restore_configuration(d["model"], _models())
    if model.evidence_kind != prepared.kind:
        raise ValueError("native model and prepared evidence kinds disagree")
    pars = _restore_configuration(d["parameters"], _parameters())
    ase = d["ase"]
    kwargs = {}
    if ase is not None:
        hosts = np.full(len(source.loci), -1, int)
        hosts[ase["loci"]] = ase["hosts"]
        kwargs.update(
            ase_probability=ase["probability"], ase_bins=ase["bins"], allele_hosts=hosts
        )
    work = SharedReferenceCohortEvidence.from_data(
        source,
        model,
        pars,
        DepthOptions(**d["depth_options"]),
        marker_indices=d["marker_indices"],
        phase_initial=d["phase_initial"],
        **kwargs,
    )
    p = d["posterior"]
    if tuple(p["inferred_groups"]) != labels:
        raise ValueError("native domain and reported membership disagree")
    hidden = np.asarray(p["clone_labels"])[list(p["barcode_to_clone"])]
    work = work.with_partition(hidden)
    cuts = work._cuts(p["cuts"])
    if len(d["resets"]) != len(cuts) - 2:
        raise ValueError("native reset and cut counts disagree")
    engine = HMMEngine(d["cn_transitions"], d["cn_initial"])
    states = np.arange(len(model.states))
    if d["cn_emissions"].shape != (
        len(p["component_weights"]),
        len(work._labels),
        len(cuts) - 1,
        len(states),
    ):
        raise ValueError("native CN emissions have incompatible axes")
    post = SharedReferencePosterior(
        **p,
        cn_chains=tuple(
            tuple(BoundaryChain(engine, e, states, len(states)) for e in sector)
            for sector in d["cn_emissions"]
        ),
        phase_chains=tuple(HMMPosterior(**ph) for ph in d["phase"]),
        reference_factors=tuple(_unpack_reference(r) for r in d["reference"]),
        ase_factors=tuple(ASEPosterior(**a) for a in d["ase_laws"]),
    )
    return work, post, d["resets"]


def load_cohort(out, kind, data):
    prepared = load_prepared(out / "prepared.h5", require_versioned=True)
    if (
        prepared.kind != kind
        or tuple(data["memberships"].barcode) != prepared.bundle.barcodes
    ):
        raise ValueError("native grouping and prepared evidence axes disagree")
    count = data.pop("domain_count")
    labels = tuple(data["memberships"].group)
    source = prepared.bundle.prepared() if count else None
    domains = tuple(
        _load_domain(out / f"domain-{i}.npz", source, prepared, labels)
        for i in range(count)
    )
    validate_disjoint_domains(w for w, _, _ in domains)
    return CohortCloneResult(prepared=prepared, domains=domains, **data)
