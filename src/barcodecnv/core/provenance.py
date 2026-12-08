"""Typed provenance views and JSON-safe serialization for prepared evidence."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field


def _copy_mapping_of_lists(raw: Mapping | None) -> dict[str, list]:
    if not isinstance(raw, Mapping):
        return {}
    return {str(k): deepcopy(list(v)) for k, v in raw.items()}


@dataclass(frozen=True)
class ReferenceProvenance:
    """Typed provenance for an attached external or cohort self-reference."""

    source: str | None = None
    kind: str | None = None
    pseudocount: float | None = None
    profile: Mapping[str, float] | None = None

    @property
    def is_self_reference(self) -> bool:
        return (
            self.kind == "cohort_self_reference"
            or self.source == "cohort_self_reference"
        )

    def to_dict(self) -> dict:
        out: dict = {"source": self.source}
        if self.kind is not None:
            out["kind"] = self.kind
        if self.pseudocount is not None:
            out["pseudocount"] = float(self.pseudocount)
        if self.profile is not None:
            out["profile"] = {str(k): float(v) for k, v in self.profile.items()}
        return out

    @classmethod
    def from_dict(cls, data: Mapping | None) -> ReferenceProvenance | None:
        if isinstance(data, cls):
            return data
        if not isinstance(data, Mapping) or not data:
            return None
        profile_raw = data.get("profile")
        profile = (
            {str(k): float(v) for k, v in profile_raw.items()}
            if isinstance(profile_raw, Mapping)
            else None
        )
        source_raw = data.get("source")
        kind_raw = data.get("kind")
        pseudo_raw = data.get("pseudocount")
        return cls(
            source=str(source_raw) if source_raw is not None else None,
            kind=str(kind_raw) if kind_raw is not None else None,
            pseudocount=float(pseudo_raw) if pseudo_raw is not None else None,
            profile=profile,
        )


@dataclass(frozen=True)
class ParalogProvenance:
    """Typed provenance for tandem-paralog collapsing and paralog SNP masking."""

    applied: bool = False
    counts_collapsed: bool = False
    snps_masked_applied: bool = False
    source: str | None = None
    genome: str | None = None
    resource_sha256: str | None = None
    genes_before: int = 0
    genes_after: int = 0
    clusters_collapsed: int = 0
    snps_masked: int = 0
    clusters: Mapping[str, list[str]] = field(default_factory=dict)
    removed_gene_spans: Mapping[str, list] = field(default_factory=dict)
    snp_mask_spans: Mapping[str, list[list[int]]] = field(default_factory=dict)
    counts_policy: Mapping | None = None
    snp_policy: Mapping | None = None
    options: Mapping | None = None

    @property
    def has_clusters(self) -> bool:
        return bool(self.counts_collapsed and self.clusters)

    def to_dict(self, *, include_snp_fields: bool = False) -> dict:
        out: dict = {
            "applied": bool(self.applied),
            "counts_collapsed": bool(self.counts_collapsed),
            "snps_masked_applied": bool(self.snps_masked_applied),
            "source": self.source,
            "genome": self.genome,
            "resource_sha256": self.resource_sha256,
            "counts_policy": (
                deepcopy(dict(self.counts_policy))
                if isinstance(self.counts_policy, Mapping)
                else None
            ),
            "options": (
                deepcopy(dict(self.options))
                if isinstance(self.options, Mapping)
                else None
            ),
            "genes_before": int(self.genes_before),
            "genes_after": int(self.genes_after),
            "clusters_collapsed": int(self.clusters_collapsed),
            "snps_masked": int(self.snps_masked),
            "clusters": _copy_mapping_of_lists(self.clusters),
            "removed_gene_spans": _copy_mapping_of_lists(self.removed_gene_spans),
        }
        if include_snp_fields:
            out["snp_mask_spans"] = _copy_mapping_of_lists(self.snp_mask_spans)
            out["snp_policy"] = (
                deepcopy(dict(self.snp_policy))
                if isinstance(self.snp_policy, Mapping)
                else None
            )
        return out

    @classmethod
    def from_dict(cls, data: Mapping | None) -> ParalogProvenance | None:
        if isinstance(data, cls):
            return data
        if not isinstance(data, Mapping) or not data:
            return None
        applied = bool(data.get("applied", False))
        counts_collapsed = bool(data.get("counts_collapsed", applied))
        snps_masked_applied = bool(data.get("snps_masked_applied", False))
        source_raw = data.get("source")
        genome_raw = data.get("genome")
        sha_raw = data.get("resource_sha256")
        counts_policy = data.get("counts_policy")
        snp_policy = data.get("snp_policy")
        options = data.get("options")
        return cls(
            applied=applied,
            counts_collapsed=counts_collapsed,
            snps_masked_applied=snps_masked_applied,
            source=str(source_raw) if source_raw is not None else None,
            genome=str(genome_raw) if genome_raw is not None else None,
            resource_sha256=str(sha_raw) if sha_raw is not None else None,
            genes_before=int(data.get("genes_before", 0) or 0),
            genes_after=int(data.get("genes_after", 0) or 0),
            clusters_collapsed=int(data.get("clusters_collapsed", 0) or 0),
            snps_masked=int(data.get("snps_masked", 0) or 0),
            clusters=_copy_mapping_of_lists(data.get("clusters")),
            removed_gene_spans=_copy_mapping_of_lists(data.get("removed_gene_spans")),
            snp_mask_spans=_copy_mapping_of_lists(data.get("snp_mask_spans")),
            counts_policy=(
                deepcopy(dict(counts_policy))
                if isinstance(counts_policy, Mapping)
                else None
            ),
            snp_policy=(
                deepcopy(dict(snp_policy)) if isinstance(snp_policy, Mapping) else None
            ),
            options=(deepcopy(dict(options)) if isinstance(options, Mapping) else None),
        )


@dataclass(frozen=True)
class SexProvenance:
    """Typed provenance for resolved donor sex karyotype and chrY intact status."""

    karyotype: str
    sex_option: str = "auto"
    y_present: bool | None = None
    xist_present: bool | None = None
    yp_intact_barcodes: tuple[str, ...] = ()
    yq_intact_barcodes: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: Mapping | object | None) -> SexProvenance | None:
        if isinstance(data, cls):
            return data
        if data is None:
            return None
        if not isinstance(data, Mapping) and hasattr(data, "to_dict"):
            data = data.to_dict()
        if not isinstance(data, Mapping) or not data:
            return None
        karyotype_raw = data.get("karyotype")
        if not isinstance(karyotype_raw, str) or not karyotype_raw:
            return None
        return cls(
            karyotype=karyotype_raw,
            sex_option=str(data.get("sex_option", "auto") or "auto"),
            y_present=(
                bool(data["y_present"]) if data.get("y_present") is not None else None
            ),
            xist_present=(
                bool(data["xist_present"])
                if data.get("xist_present") is not None
                else None
            ),
            yp_intact_barcodes=tuple(
                str(b) for b in (data.get("yp_intact_barcodes") or ())
            ),
            yq_intact_barcodes=tuple(
                str(b) for b in (data.get("yq_intact_barcodes") or ())
            ),
        )

    def to_dict(self) -> dict:
        out: dict = {
            "karyotype": self.karyotype,
            "sex_option": self.sex_option,
        }
        if self.y_present is not None:
            out["y_present"] = bool(self.y_present)
        if self.xist_present is not None:
            out["xist_present"] = bool(self.xist_present)
        if self.yp_intact_barcodes:
            out["yp_intact_barcodes"] = list(self.yp_intact_barcodes)
            out["n_yp_intact"] = len(self.yp_intact_barcodes)
        if self.yq_intact_barcodes:
            out["yq_intact_barcodes"] = list(self.yq_intact_barcodes)
            out["n_yq_intact"] = len(self.yq_intact_barcodes)
        return out


def extract_provenance_mapping(prepared, key: str) -> Mapping | None:
    """Extract a non-empty provenance mapping for ``key`` across dual and counts views."""
    if prepared is None:
        return None
    prov = getattr(prepared, "provenance", None)
    counts_obj = getattr(prepared, "counts", None)
    counts_prov = getattr(counts_obj, "provenance", None)
    sources = (
        prov,
        prov.get("counts") if isinstance(prov, Mapping) else None,
        counts_prov,
    )
    for source in sources:
        if isinstance(source, Mapping):
            val = source.get(key)
            if isinstance(val, Mapping) and val:
                return val
    return None


def resolve_calls_sex_karyotype(calls) -> str | None:
    """Resolve donor sex karyotype from a SharedBoundaryResult or duck-typed wrapper."""
    if calls is None:
        return None
    direct = getattr(calls, "sex_karyotype", None)
    if isinstance(direct, str) and direct:
        return direct
    meta = getattr(calls, "metadata", None)
    sp = SexProvenance.from_dict(meta.get("sex") if isinstance(meta, Mapping) else None)
    if sp is not None:
        return sp.karyotype
    prepared = getattr(calls, "prepared", None)
    sp = getattr(prepared, "sex_provenance", None)
    if sp is None:
        sp = SexProvenance.from_dict(extract_provenance_mapping(prepared, "sex"))
    return sp.karyotype if sp is not None else None
