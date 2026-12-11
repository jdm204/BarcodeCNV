"""Tandem-paralog count collapsing and high-identity paralog SNP masking.

Separates two distinct biological and technical confounders in scRNA-seq CNA
inference without introducing heuristic gene-count cutoffs:

1. **Expression channel (tandem / sequential paralog collapsing):**
   Locally clustered same-chromosome paralog arrays (e.g. ``TUBA1A/B/C``,
   ``KRT*``, ``MT1/MT2``, ``HLA-A/B/C``, ``HLA-DR/DQ``, ``HIST1*``, ``IGH*``)
   share cis-regulatory architecture and often exhibit short-read multi-mapping.
   Connected components of same-chromosome Ensembl paralog pairs within a local
   pairwise genomic gap (default ``1 Mb``) are collapsed into a single locus
   by summing raw UMI counts and reference fractions onto the central member's
   coordinate, leaving intervening non-paralog genes untouched.

2. **Allele channel (high-identity paralog SNP masking):**
   Short reads from near-identical paralogs (cis or trans, default ``>= 90%``
   identity) can cross-map and create spurious heterozygous SNPs. Allele counts
   (``h1``, ``h2``) within ``+-snp_pad_bp`` of any high-identity paralog gene
   span are zeroed while preserving read-backed physical phase link structure.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from importlib import resources as pkg_resources
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from ..core.genome import DEFAULT_GENOME, get_genome
from ..core.provenance import ParalogProvenance
from ..io.bundle import CellBundle
from ..io.data import Grid
from ..io.loading import canonical_gene
from ..io.loading import chromosome as normalize_chromosome
from .evidence import PreparedDualEvidence, PreparedEvidence

# Hyper-polymorphic (HLA) and V(D)J-rearranging (IG/TCR) immune loci whose SNPs
# exhibit severe reference-mapping bias or physiological allelic exclusion in
# diploid cells; masked in dual mode alongside >=90% paralogs. Non-immune
# co-regulated clusters (HIST, KLK, VCX, MALAT1_NEAT1) retain germline SNPs.
#
# Dense wall-to-wall loci (HLA_CLASS_II, IGH/IGK/IGL, TRA_TRD/TRB) mask their
# full genomic envelope (capturing hyper-variable intergenic/readthrough HLA-DQ/DR
# haplotypes and V(D)J junctions), while dispersed HLA_CLASS_I (spanning ~1.7 Mb
# with an ~800 kb non-HLA housekeeping interior) masks per-gene spans only.
IMMUNE_SNP_ENVELOPE_CLUSTERS = frozenset(
    ("HLA_CLASS_II", "IGH", "IGK", "IGL", "TRA_TRD", "TRB")
)
IMMUNE_SNP_GENE_CLUSTERS = frozenset(("HLA_CLASS_I",))
IMMUNE_SNP_MASK_CLUSTERS = IMMUNE_SNP_ENVELOPE_CLUSTERS | IMMUNE_SNP_GENE_CLUSTERS


@dataclass(frozen=True)
class ParalogOptions:
    """Controls for tandem-paralog/co-regulated collapsing and SNP masking."""

    collapse_tandem: bool = True
    tandem_max_gap_bp: int = 1_000_000
    tandem_min_perc_id: float = 25.0
    collapse_coregulated: bool | None = None
    mask_paralog_snps: bool = True
    snp_min_perc_id: float = 90.0
    snp_pad_bp: int = 5_000

    def __post_init__(self):
        if not isinstance(self.collapse_tandem, bool):
            raise ValueError("collapse_tandem must be boolean")
        if self.collapse_coregulated is None:
            object.__setattr__(self, "collapse_coregulated", self.collapse_tandem)
        for flag in ("collapse_coregulated", "mask_paralog_snps"):
            if not isinstance(getattr(self, flag), bool):
                raise ValueError(f"{flag} must be boolean")
        for key in ("tandem_max_gap_bp", "snp_pad_bp"):
            val = getattr(self, key)
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
        for key in ("tandem_min_perc_id", "snp_min_perc_id"):
            val = getattr(self, key)
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not 0.0 <= float(val) <= 100.0
            ):
                raise ValueError(f"{key} must be in [0, 100]")


@dataclass(frozen=True)
class ParalogResource:
    """Bundled or user-supplied paralog annotations for a reference genome."""

    genome: str
    tandem_pairs: pd.DataFrame
    high_id_genes: dict[str, float]
    source: str = "custom"
    high_id_spans: tuple[tuple[str, int, int, float], ...] = ()
    coregulated_clusters: pd.DataFrame | None = None

    def __post_init__(self):
        required = {"gene_a", "gene_b", "gap_bp", "max_perc_id"}
        if not isinstance(self.tandem_pairs, pd.DataFrame) or not required.issubset(
            self.tandem_pairs.columns
        ):
            raise ValueError(
                f"tandem_pairs must be a DataFrame with columns {sorted(required)}"
            )
        if self.coregulated_clusters is not None:
            coreg_req = {"cluster_id", "gene_id"}
            if not isinstance(
                self.coregulated_clusters, pd.DataFrame
            ) or not coreg_req.issubset(self.coregulated_clusters.columns):
                raise ValueError(
                    f"coregulated_clusters must be a DataFrame with columns {sorted(coreg_req)}"
                )

    def counts_fingerprint(
        self,
        *,
        include_tandem: bool = True,
        include_coregulated: bool = True,
    ) -> str:
        """Content SHA-256 covering only the enabled counts-collapsing tables."""
        h = hashlib.sha256()
        h.update(f"counts:v1:{self.genome}\n".encode())
        pairs = self.tandem_pairs
        if include_tandem and not pairs.empty:
            has_names = {"gene_a_name", "gene_b_name"}.issubset(pairs.columns)
            has_chrom = "chrom" in pairs.columns
            rows = []
            for row in pairs.itertuples(index=False):
                ga = _strip_version(row.gene_a)
                gb = _strip_version(row.gene_b)
                na = str(row.gene_a_name) if has_names else ""
                nb = str(row.gene_b_name) if has_names else ""
                ch = normalize_chromosome(str(row.chrom)) if has_chrom else ""
                rows.append(
                    (
                        ga,
                        gb,
                        na,
                        nb,
                        ch,
                        int(row.gap_bp),
                        round(float(row.max_perc_id), 6),
                    )
                )
            rows.sort()
            h.update(json.dumps(rows, separators=(",", ":")).encode())
        if (
            include_coregulated
            and self.coregulated_clusters is not None
            and not self.coregulated_clusters.empty
        ):
            coreg = self.coregulated_clusters
            has_name = "gene_name" in coreg.columns
            has_chrom = "chrom" in coreg.columns
            crows = sorted(
                (
                    str(row.cluster_id),
                    _strip_version(row.gene_id),
                    str(row.gene_name) if has_name else "",
                    normalize_chromosome(str(row.chrom)) if has_chrom else "",
                )
                for row in coreg.itertuples(index=False)
            )
            h.update(b"\ncoreg:v1\n")
            h.update(json.dumps(crows, separators=(",", ":")).encode())
        return h.hexdigest()

    def immune_snp_spans(self) -> tuple[tuple[str, int, int], ...]:
        """Genomic intervals for hyper-polymorphic/V(D)J immune loci.

        Uses whole-locus envelopes for dense wall-to-wall immune clusters
        (``HLA_CLASS_II``, ``IGH``, ``IGK``, ``IGL``, ``TRA_TRD``, ``TRB``) and
        per-gene spans for dispersed ``HLA_CLASS_I`` so intervening non-HLA
        MHC housekeeping genes retain their germline SNPs.
        """
        coreg = self.coregulated_clusters
        if coreg is None or coreg.empty:
            return ()
        if not {"cluster_id", "chrom", "start", "end"}.issubset(coreg.columns):
            return ()
        sub = coreg[coreg["cluster_id"].astype(str).isin(IMMUNE_SNP_MASK_CLUSTERS)]
        if sub.empty:
            return ()
        spans: list[tuple[str, int, int]] = []
        for (cid, _), grp in sub.groupby(["cluster_id", "chrom"], sort=True):
            ch = normalize_chromosome(str(grp["chrom"].iloc[0]))
            if str(cid) in IMMUNE_SNP_GENE_CLUSTERS:
                for row in grp.itertuples(index=False):
                    st = int(row.start)
                    en = int(row.end)
                    if en > st >= 0:
                        spans.append((ch, st, en))
            else:
                st = int(pd.to_numeric(grp["start"]).min())
                en = int(pd.to_numeric(grp["end"]).max())
                if en > st >= 0:
                    spans.append((ch, st, en))
        spans.sort()
        return tuple(spans)

    def snp_fingerprint(self) -> str:
        """Content SHA-256 covering high-identity paralog and immune SNP mask annotations."""
        h = hashlib.sha256()
        h.update(f"snps:v1:{self.genome}\n".encode())
        genes_sorted = sorted(
            (_strip_version(k), round(float(v), 6))
            for k, v in self.high_id_genes.items()
        )
        spans_sorted = sorted(
            (normalize_chromosome(ch), int(st), int(en), round(float(pid), 6))
            for ch, st, en, pid in self.high_id_spans
        )
        payload: dict = {"genes": genes_sorted, "spans": spans_sorted}
        imm = self.immune_snp_spans()
        if imm:
            payload["immune_spans"] = [(ch, int(st), int(en)) for ch, st, en in imm]
        h.update(json.dumps(payload, separators=(",", ":")).encode())
        return h.hexdigest()

    def fingerprint(self) -> str:
        """Combined content SHA-256 across both tandem and high-identity tables."""
        h = hashlib.sha256()
        h.update(
            f"paralog-resource:v1:{self.counts_fingerprint()}:{self.snp_fingerprint()}".encode()
        )
        return h.hexdigest()


def counts_paralog_policy(
    options: ParalogOptions, resource: ParalogResource | None
) -> dict:
    """Canonical identity dict for the counts tandem/co-regulated collapsing policy."""
    if (
        not (options.collapse_tandem or options.collapse_coregulated)
        or resource is None
    ):
        return {"enabled": False}
    return {
        "enabled": True,
        "collapse_tandem": bool(options.collapse_tandem),
        "tandem_max_gap_bp": int(options.tandem_max_gap_bp),
        "tandem_min_perc_id": float(options.tandem_min_perc_id),
        "collapse_coregulated": bool(options.collapse_coregulated),
        "resource_sha256": resource.counts_fingerprint(
            include_tandem=bool(options.collapse_tandem),
            include_coregulated=bool(options.collapse_coregulated),
        ),
    }


def snp_paralog_policy(
    options: ParalogOptions, resource: ParalogResource | None
) -> dict:
    """Canonical identity dict for the dual high-identity paralog SNP mask policy."""
    if not options.mask_paralog_snps or resource is None:
        return {"enabled": False}
    return {
        "enabled": True,
        "snp_min_perc_id": float(options.snp_min_perc_id),
        "snp_pad_bp": int(options.snp_pad_bp),
        "resource_sha256": resource.snp_fingerprint(),
    }


def _recorded_counts_policy(prev_par: ParalogProvenance | dict) -> dict:
    if isinstance(prev_par, ParalogProvenance):
        pol = prev_par.counts_policy
        opts = prev_par.options or {}
        source = prev_par.source
    else:
        pol = prev_par.get("counts_policy")
        opts = prev_par.get("options") or {}
        source = prev_par.get("source")
    if isinstance(pol, dict):
        if not pol.get("enabled", False):
            return {"enabled": False}
        # Normalize legacy 0.4.0 policy dicts that lacked explicit tandem /
        # co-regulated booleans (0.4.0 always ran tandem-only collapsing).
        return {
            "enabled": True,
            "collapse_tandem": bool(pol.get("collapse_tandem", True)),
            "tandem_max_gap_bp": int(pol.get("tandem_max_gap_bp", 200_000)),
            "tandem_min_perc_id": float(pol.get("tandem_min_perc_id", 25.0)),
            "collapse_coregulated": bool(pol.get("collapse_coregulated", False)),
            "resource_sha256": pol.get("resource_sha256"),
        }
    return {
        "enabled": True,
        "collapse_tandem": bool(opts.get("collapse_tandem", True)),
        "tandem_max_gap_bp": int(opts.get("tandem_max_gap_bp", 200_000)),
        "tandem_min_perc_id": float(opts.get("tandem_min_perc_id", 25.0)),
        "collapse_coregulated": bool(opts.get("collapse_coregulated", False)),
        "resource_sha256": source,
    }


def _recorded_snp_policy(prev_par: ParalogProvenance | dict) -> dict:
    if isinstance(prev_par, ParalogProvenance):
        pol = prev_par.snp_policy
        opts = prev_par.options or {}
        source = prev_par.source
    else:
        pol = prev_par.get("snp_policy")
        opts = prev_par.get("options") or {}
        source = prev_par.get("source")
    if isinstance(pol, dict):
        return dict(pol)
    return {
        "enabled": True,
        "snp_min_perc_id": float(opts.get("snp_min_perc_id", 90.0)),
        "snp_pad_bp": int(opts.get("snp_pad_bp", 5_000)),
        "resource_sha256": source,
    }


def _strip_version(gene_id: str) -> str:
    return canonical_gene(gene_id)


def _parse_high_id_table(
    hi_df: pd.DataFrame,
) -> tuple[dict[str, float], tuple[tuple[str, int, int, float], ...]]:
    id_col = "gene_id" if "gene_id" in hi_df.columns else hi_df.columns[0]
    has_pid = "max_perc_id" in hi_df.columns
    has_name = "gene_name" in hi_df.columns
    has_spans = {"chrom", "start", "end"}.issubset(hi_df.columns)

    high_id_map: dict[str, float] = {}
    spans: list[tuple[str, int, int, float]] = []
    for row in hi_df.itertuples(index=False):
        gid = _strip_version(getattr(row, id_col))
        pid = float(row.max_perc_id) if has_pid else 100.0
        if gid:
            prev = high_id_map.get(gid)
            if prev is None or pid > prev:
                high_id_map[gid] = pid
        if has_name:
            name = row.gene_name
            if isinstance(name, str) and name:
                prev_n = high_id_map.get(name)
                if prev_n is None or pid > prev_n:
                    high_id_map[name] = pid
        if has_spans:
            ch = row.chrom
            st = row.start
            en = row.end
            if (
                isinstance(ch, str)
                and ch
                and pd.notna(st)
                and pd.notna(en)
                and str(st).strip() != ""
                and str(en).strip() != ""
            ):
                st_i = int(st)
                en_i = int(en)
                if st_i >= 0 and en_i >= st_i:
                    spans.append((normalize_chromosome(ch), st_i, en_i, pid))
    return high_id_map, tuple(spans)


def load_bundled_paralogs(genome: str = DEFAULT_GENOME) -> ParalogResource:
    """Load the lightweight Ensembl paralog tables bundled for ``genome``."""
    spec = get_genome(genome)
    if not spec.bundled_paralogs:
        raise ValueError(
            f"No bundled paralog resource for genome {genome!r}; supply a ParalogResource explicitly"
        )
    tandem_name, high_id_name, coreg_name = spec.bundled_paralogs
    data_root = pkg_resources.files("barcodecnv.data")
    tandem_ref = data_root.joinpath(tandem_name)
    with pkg_resources.as_file(tandem_ref) as tandem_path:
        tandem_df = pd.read_csv(
            tandem_path,
            sep="\t",
            dtype={"chrom": str, "gene_a_name": str, "gene_b_name": str},
            keep_default_na=False,
        )
    if high_id_name is not None:
        high_id_ref = data_root.joinpath(high_id_name)
        with pkg_resources.as_file(high_id_ref) as high_id_path:
            hi_df = pd.read_csv(
                high_id_path,
                sep="\t",
                dtype={"chrom": str, "gene_name": str},
                keep_default_na=False,
            )
        high_id_map, high_id_spans = _parse_high_id_table(hi_df)
    else:
        high_id_map, high_id_spans = {}, ()
    coreg_df: pd.DataFrame | None = None
    if coreg_name is not None:
        coreg_ref = data_root.joinpath(coreg_name)
        if coreg_ref.is_file():
            with pkg_resources.as_file(coreg_ref) as coreg_path:
                coreg_df = pd.read_csv(
                    coreg_path,
                    sep="\t",
                    dtype={
                        "cluster_id": str,
                        "gene_id": str,
                        "gene_name": str,
                        "chrom": str,
                    },
                    keep_default_na=False,
                )
    return ParalogResource(
        genome=spec.name,
        tandem_pairs=tandem_df,
        high_id_genes=high_id_map,
        source=f"bundled:ensembl_{spec.name}",
        high_id_spans=high_id_spans,
        coregulated_clusters=coreg_df,
    )


def load_paralog_resource(
    tandem_pairs_path: str | Path | None = None,
    high_id_genes_path: str | Path | None = None,
    *,
    genome: str = "custom",
) -> ParalogResource:
    """Load a custom paralog resource from TSV/TSV.GZ files."""
    if tandem_pairs_path is not None:
        tandem_df = pd.read_csv(
            tandem_pairs_path,
            sep="\t",
            dtype={"chrom": str},
            keep_default_na=False,
        )
    else:
        tandem_df = pd.DataFrame(
            columns=["gene_a", "gene_b", "chrom", "gap_bp", "max_perc_id"]
        )
    high_id_map: dict[str, float] = {}
    high_id_spans: tuple[tuple[str, int, int, float], ...] = ()
    if high_id_genes_path is not None:
        hi_df = pd.read_csv(
            high_id_genes_path,
            sep="\t",
            dtype={"chrom": str},
            keep_default_na=False,
        )
        high_id_map, high_id_spans = _parse_high_id_table(hi_df)
    return ParalogResource(
        genome=genome,
        tandem_pairs=tandem_df,
        high_id_genes=high_id_map,
        source=f"files:{tandem_pairs_path or ''};{high_id_genes_path or ''}",
        high_id_spans=high_id_spans,
    )


def tandem_paralog_clusters(
    gene_ids: tuple[str, ...] | list[str],
    chroms: tuple[str, ...] | list[str],
    starts: np.ndarray,
    ends: np.ndarray,
    resource: ParalogResource,
    *,
    max_gap_bp: int = 1_000_000,
    min_perc_id: float = 25.0,
    include_tandem: bool = True,
    include_coregulated: bool = True,
) -> list[tuple[int, tuple[int, ...]]]:
    """Identify local same-chromosome tandem paralog & co-regulated components.

    Matches both Ensembl IDs (version-stripped) and HGNC symbols when
    ``gene_a_name`` / ``gene_b_name`` / ``gene_name`` columns are present in
    ``resource``. Returns a sorted list of
    ``(representative_index, member_indices)`` for every connected component
    with at least two genes present in ``gene_ids``. The representative is
    chosen as the central member (closest to the median genomic midpoint of the
    cluster) so intervening non-cluster genes retain their original coordinates.
    """
    n_genes = len(gene_ids)
    has_tandem = include_tandem and not resource.tandem_pairs.empty
    has_coreg = (
        include_coregulated
        and resource.coregulated_clusters is not None
        and not resource.coregulated_clusters.empty
    )
    if n_genes < 2 or (not has_tandem and not has_coreg):
        return []

    base_to_indices: dict[str, list[int]] = {}
    for idx, gid in enumerate(gene_ids):
        base_to_indices.setdefault(_strip_version(gid), []).append(idx)

    norm_chroms = [normalize_chromosome(c) for c in chroms]
    starts_arr = np.asarray(starts, dtype=np.int64)
    ends_arr = np.asarray(ends, dtype=np.int64)

    parent = list(range(n_genes))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    def _connect(ix_a: list[int] | None, ix_b: list[int] | None) -> None:
        if not ix_a or not ix_b:
            return
        for i in ix_a:
            ci = norm_chroms[i]
            si, ei = int(starts_arr[i]), int(ends_arr[i])
            for j in ix_b:
                if i == j or norm_chroms[j] != ci:
                    continue
                sj, ej = int(starts_arr[j]), int(ends_arr[j])
                gap = max(0, max(si, sj) - min(ei, ej))
                if gap <= int(max_gap_bp):
                    union(i, j)

    if has_tandem:
        pairs = resource.tandem_pairs
        eligible = pairs[pairs["max_perc_id"] >= float(min_perc_id)]
        has_names = {"gene_a_name", "gene_b_name"}.issubset(eligible.columns)
        if has_names:
            for ga, gb, na, nb in zip(
                eligible["gene_a"],
                eligible["gene_b"],
                eligible["gene_a_name"],
                eligible["gene_b_name"],
            ):
                ix_a = base_to_indices.get(_strip_version(ga))
                if not ix_a and isinstance(na, str) and na:
                    ix_a = base_to_indices.get(na)
                if not ix_a:
                    continue
                ix_b = base_to_indices.get(_strip_version(gb))
                if not ix_b and isinstance(nb, str) and nb:
                    ix_b = base_to_indices.get(nb)
                _connect(ix_a, ix_b)
        else:
            for ga, gb in zip(eligible["gene_a"], eligible["gene_b"]):
                _connect(
                    base_to_indices.get(_strip_version(ga)),
                    base_to_indices.get(_strip_version(gb)),
                )

    if has_coreg:
        coreg = resource.coregulated_clusters
        assert coreg is not None
        has_cname = "gene_name" in coreg.columns
        by_cluster: dict[str, list[int]] = {}
        for row in coreg.itertuples(index=False):
            ix = base_to_indices.get(_strip_version(row.gene_id))
            if (
                not ix
                and has_cname
                and isinstance(row.gene_name, str)
                and row.gene_name
            ):
                ix = base_to_indices.get(row.gene_name)
            if ix:
                by_cluster.setdefault(str(row.cluster_id), []).extend(ix)
        for members in by_cluster.values():
            by_chr: dict[str, list[int]] = {}
            for idx in members:
                by_chr.setdefault(norm_chroms[idx], []).append(idx)
            for chr_members in by_chr.values():
                if len(chr_members) >= 2:
                    anchor = chr_members[0]
                    for other in chr_members[1:]:
                        union(anchor, other)

    groups: dict[int, list[int]] = {}
    for idx in range(n_genes):
        groups.setdefault(find(idx), []).append(idx)

    clusters: list[tuple[int, tuple[int, ...]]] = []
    for members in groups.values():
        if len(members) < 2:
            continue
        members_sorted = tuple(sorted(members))
        mids = 0.5 * (starts_arr[list(members_sorted)] + ends_arr[list(members_sorted)])
        # Pick the central member (lower median on even-sized clusters for determinism).
        order = np.argsort(mids, kind="stable")
        rep = int(members_sorted[int(order[(len(order) - 1) // 2])])
        clusters.append((rep, members_sorted))
    clusters.sort(key=lambda item: item[0])
    return clusters


def _collapse_counts_bundle(
    cb: CellBundle,
    clusters: list[tuple[int, tuple[int, ...]]],
) -> tuple[CellBundle, dict[str, list[str]], dict[str, list]]:
    """Sum expression counts and reference fractions across tandem clusters."""
    if not clusters:
        return cb, {}, {}

    n_genes = len(cb.gene_ids)
    starts = (
        cb.gene_starts if cb.gene_starts is not None else cb.grid.start[cb.gene_markers]
    )
    ends = cb.gene_ends if cb.gene_ends is not None else cb.grid.end[cb.gene_markers]
    keep_mask = np.ones(n_genes, dtype=bool)
    member_to_rep = np.arange(n_genes, dtype=np.int64)
    cluster_map: dict[str, list[str]] = {}
    removed_gene_spans: dict[str, list] = {}
    for rep, members in clusters:
        cluster_map[cb.gene_ids[rep]] = [cb.gene_ids[m] for m in members]
        for m in members:
            member_to_rep[m] = rep
            if m != rep:
                keep_mask[m] = False
                ch = normalize_chromosome(cb.grid.chrom[int(cb.gene_markers[m])])
                removed_gene_spans[cb.gene_ids[m]] = [ch, int(starts[m]), int(ends[m])]

    kept_old = np.flatnonzero(keep_mask)
    old_to_new = np.full(n_genes, -1, dtype=np.int64)
    old_to_new[kept_old] = np.arange(len(kept_old), dtype=np.int64)

    new_rows = old_to_new[member_to_rep]
    collapse_mat = sparse.csr_matrix(
        (
            np.ones(n_genes, dtype=np.int64),
            (new_rows, np.arange(n_genes, dtype=np.int64)),
        ),
        shape=(len(kept_old), n_genes),
    )
    expr_new = (collapse_mat @ cb.expression).tocsc()

    ref_new = np.zeros(len(kept_old), dtype=np.float64)
    np.add.at(ref_new, new_rows, cb.reference_fractions)

    old_markers = cb.gene_markers[kept_old]
    uniq_markers, inv_markers = np.unique(old_markers, return_inverse=True)
    new_grid = Grid(
        tuple(cb.grid.chrom[i] for i in uniq_markers),
        cb.grid.start[uniq_markers],
        cb.grid.end[uniq_markers],
    )
    new_gene_ids = tuple(cb.gene_ids[i] for i in kept_old)
    new_starts = cb.gene_starts[kept_old] if cb.gene_starts is not None else None
    new_ends = cb.gene_ends[kept_old] if cb.gene_ends is not None else None

    new_cb = replace(
        cb,
        grid=new_grid,
        gene_ids=new_gene_ids,
        gene_markers=inv_markers.astype(np.int64),
        reference_fractions=ref_new,
        expression=expr_new,
        gene_starts=new_starts,
        gene_ends=new_ends,
    )
    return new_cb, cluster_map, removed_gene_spans


def _genome_matches_resource(genome: str | None, resource: ParalogResource) -> bool:
    """Check whether a dataset's declared genome build matches the paralog resource."""
    if genome is None or not resource.genome:
        return True
    from ..io.loading import canonical_genome_build

    return (
        canonical_genome_build(genome).lower()
        == canonical_genome_build(resource.genome).lower()
    )


def _merged_paralog_snp_spans(
    cb: CellBundle,
    resource: ParalogResource,
    *,
    min_perc_id: float,
    pad_bp: int,
    extra_gene_spans: dict[str, list] | None = None,
    genome: str | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Build merged padded high-identity paralog & immune-locus intervals per chromosome."""
    immune_spans = resource.immune_snp_spans()
    if not resource.high_id_genes and not resource.high_id_spans and not immune_spans:
        return {}

    spans_by_chrom: dict[str, list[tuple[int, int]]] = {}
    matches_genome = _genome_matches_resource(genome, resource)
    if resource.high_id_spans and matches_genome:
        for ch, st, en, pid in resource.high_id_spans:
            if pid >= float(min_perc_id):
                spans_by_chrom.setdefault(normalize_chromosome(ch), []).append(
                    (max(0, int(st) - int(pad_bp)), int(en) + int(pad_bp))
                )
    if immune_spans and matches_genome:
        for ch, st, en in immune_spans:
            spans_by_chrom.setdefault(normalize_chromosome(ch), []).append(
                (max(0, int(st) - int(pad_bp)), int(en) + int(pad_bp))
            )

    starts = (
        cb.gene_starts if cb.gene_starts is not None else cb.grid.start[cb.gene_markers]
    )
    ends = cb.gene_ends if cb.gene_ends is not None else cb.grid.end[cb.gene_markers]
    for gi, gid in enumerate(cb.gene_ids):
        pid = resource.high_id_genes.get(_strip_version(gid))
        if pid is not None and pid >= float(min_perc_id):
            ch = normalize_chromosome(cb.grid.chrom[int(cb.gene_markers[gi])])
            a = max(0, int(starts[gi]) - int(pad_bp))
            z = int(ends[gi]) + int(pad_bp)
            spans_by_chrom.setdefault(ch, []).append((a, z))

    if extra_gene_spans:
        for gid, span in extra_gene_spans.items():
            pid = resource.high_id_genes.get(_strip_version(gid))
            if pid is not None and pid >= float(min_perc_id):
                ch, st, en = span
                a = max(0, int(st) - int(pad_bp))
                z = int(en) + int(pad_bp)
                spans_by_chrom.setdefault(normalize_chromosome(str(ch)), []).append(
                    (a, z)
                )

    merged: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for ch, ivs in spans_by_chrom.items():
        ivs.sort()
        m_starts, m_ends = [], []
        for a, z in ivs:
            if m_ends and a <= m_ends[-1]:
                m_ends[-1] = max(m_ends[-1], z)
            else:
                m_starts.append(a)
                m_ends.append(z)
        merged[ch] = (
            np.asarray(m_starts, dtype=np.int64),
            np.asarray(m_ends, dtype=np.int64),
        )
    return merged


def positions_in_paralog_mask(
    chroms,
    positions: np.ndarray,
    merged_spans: dict[str, tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Return boolean mask (True where locus falls inside any merged paralog span)."""
    pos = np.asarray(positions, dtype=np.int64)
    masked = np.zeros(len(pos), dtype=bool)
    if len(pos) == 0 or not merged_spans:
        return masked
    norm_chroms = np.array([normalize_chromosome(str(c)) for c in chroms])
    for ch, (m_starts, m_ends) in merged_spans.items():
        idx = np.flatnonzero(norm_chroms == ch)
        if not len(idx):
            continue
        p = pos[idx]
        hit_idx = np.searchsorted(m_starts, p, side="right") - 1
        in_span = (hit_idx >= 0) & (p <= m_ends[np.maximum(hit_idx, 0)])
        masked[idx[in_span]] = True
    return masked


def paralog_snp_mask_spans(
    source,
    *,
    require_persisted_when_masked: bool = False,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Extract persisted paralog SNP mask intervals from prepared evidence or provenance."""
    if isinstance(source, dict):
        prov = source
    else:
        prov = getattr(source, "provenance", None) or {}
    par = prov.get("paralogs") or {}
    if (
        require_persisted_when_masked
        and (
            bool(par.get("snps_masked_applied", False))
            or int(par.get("snps_masked", 0)) > 0
        )
        and "snp_mask_spans" not in par
    ):
        raise ValueError(
            "Prepared dual evidence records paralog SNP masking "
            f"(snps_masked={int(par.get('snps_masked', 0))}) without persisted "
            "snp_mask_spans (legacy development artifact); regenerate from the "
            "original unmasked prepared input before running infer_clonal_profile()."
        )
    raw_spans = par.get("snp_mask_spans")
    if not isinstance(raw_spans, dict) or not raw_spans:
        return {}
    merged: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for ch, ivs in raw_spans.items():
        if not ivs:
            continue
        arr = np.asarray(ivs, dtype=np.int64)
        if arr.ndim == 2 and arr.shape[1] == 2 and len(arr):
            merged[normalize_chromosome(str(ch))] = (arr[:, 0], arr[:, 1])
    return merged


def collapse_paralogs(
    prepared: PreparedEvidence,
    *,
    resource: ParalogResource | None = None,
    options: ParalogOptions = ParalogOptions(),
) -> PreparedEvidence:
    """Apply tandem-paralog count collapsing and high-identity paralog SNP masking.

    Idempotent for repeated calls with identical options and resource content,
    including when an already-collapsed ``PreparedCountsEvidence`` is upgraded
    to ``PreparedDualEvidence`` via ``preprocess(..., reuse=...)``: tandem count
    collapsing runs at most once, while high-identity SNP masking runs once on
    the dual alleles (using both remaining genes and pre-collapse spans recorded
    in ``provenance["paralogs"]["removed_gene_spans"]``). Rejects conflicting
    policies on already-collapsed or already-masked artifacts with
    ``ValueError``. Persists excluded mask intervals in
    ``provenance["paralogs"]["snp_mask_spans"]`` so downstream clonal LOH
    scoring excludes masked catalogue sites while keeping raw
    ``measured_alleles`` intact for audit. When SNP masking modifies alleles on
    an existing dual artifact, any cached ``ploidy`` estimate is cleared so
    callers can recompute it on the masked alleles.
    """
    if not isinstance(prepared, PreparedEvidence):
        raise TypeError("collapse_paralogs requires PreparedEvidence")
    if not isinstance(options, ParalogOptions):
        raise TypeError("options must be a ParalogOptions instance")

    is_dual = isinstance(prepared, PreparedDualEvidence)
    counts = prepared.counts_evidence
    prev_counts_par = counts.paralog_provenance
    prev_dual_par = (
        ParalogProvenance.from_dict(prepared.provenance.get("paralogs"))
        if is_dual
        else None
    )

    already_counts = bool(
        prev_counts_par is not None and prev_counts_par.counts_collapsed
    )
    already_snps = bool(prev_dual_par is not None and prev_dual_par.snps_masked_applied)

    want_counts = options.collapse_tandem or options.collapse_coregulated
    need_counts = want_counts and not already_counts
    need_snps = is_dual and options.mask_paralog_snps and not already_snps

    need_resource = (
        need_counts
        or need_snps
        or (already_counts and want_counts)
        or (is_dual and already_snps and options.mask_paralog_snps)
    )
    if resource is None and need_resource:
        resource = load_bundled_paralogs(prepared.genome)

    if already_counts:
        req_counts_pol = counts_paralog_policy(options, resource)
        rec_counts_pol = _recorded_counts_policy(prev_counts_par)
        if req_counts_pol != rec_counts_pol:
            raise ValueError(
                "Prepared counts were already tandem-paralog collapsed with a "
                "different policy; supply the original uncollapsed counts to run "
                "with these paralog settings."
            )

    if is_dual and already_snps:
        req_snp_pol = snp_paralog_policy(options, resource)
        rec_snp_pol = _recorded_snp_policy(prev_dual_par)
        if req_snp_pol != rec_snp_pol:
            raise ValueError(
                "Prepared dual alleles were already paralog SNP-masked with a "
                "different policy; supply the original unmasked dual evidence to "
                "run with these paralog settings."
            )

    if not need_counts and not need_snps:
        return prepared

    cb = counts.bundle
    extra_spans = (
        dict(prev_counts_par.removed_gene_spans)
        if (prev_counts_par is not None and prev_counts_par.removed_gene_spans)
        else None
    )
    masked_snps = int(prev_dual_par.snps_masked) if prev_dual_par is not None else 0
    snp_mask_spans_json: dict[str, list[list[int]]] = (
        dict(prev_dual_par.snp_mask_spans)
        if (prev_dual_par is not None and prev_dual_par.snp_mask_spans)
        else {}
    )
    new_alleles = prepared.alleles if is_dual else None
    alleles_modified = False
    recounted_molecule_audit = None
    if need_snps:
        merged_spans = _merged_paralog_snp_spans(
            cb,
            resource,
            min_perc_id=options.snp_min_perc_id,
            pad_bp=options.snp_pad_bp,
            extra_gene_spans=extra_spans,
            genome=prepared.genome,
        )
        snp_mask_spans_json = {
            ch: [[int(a), int(z)] for a, z in zip(st, en)]
            for ch, (st, en) in sorted(merged_spans.items())
        }
        if len(prepared.alleles.positions) and merged_spans:
            keep_snps = ~positions_in_paralog_mask(
                prepared.alleles.chromosomes, prepared.alleles.positions, merged_spans
            )
            masked_snps = int((~keep_snps).sum())
            if masked_snps > 0:
                if (
                    prepared.measured_alleles is not None
                    and prepared.measured_alleles.read_patterns is not None
                    and prepared.allele_derivation is not None
                ):
                    from .molecule_counting import apply_molecule_counting

                    recounted_bundle, recounted_molecule_audit = (
                        apply_molecule_counting(
                            prepared.bundle,
                            prepared.measured_alleles,
                            prepared.allele_derivation,
                            keep_loci=keep_snps,
                        )
                    )
                    new_alleles = replace(
                        prepared.alleles,
                        h1=recounted_bundle.h1,
                        h2=recounted_bundle.h2,
                        physical_transitions=recounted_bundle.loci.physical_transitions,
                    )
                else:
                    diag_h1 = sparse.diags(
                        keep_snps.astype(prepared.alleles.h1.dtype),
                        dtype=prepared.alleles.h1.dtype,
                        format="csc",
                    )
                    diag_h2 = sparse.diags(
                        keep_snps.astype(prepared.alleles.h2.dtype),
                        dtype=prepared.alleles.h2.dtype,
                        format="csc",
                    )
                    new_alleles = replace(
                        prepared.alleles,
                        h1=(diag_h1 @ prepared.alleles.h1).tocsc(),
                        h2=(diag_h2 @ prepared.alleles.h2).tocsc(),
                        physical_transitions=None,
                    )
                alleles_modified = True
        else:
            masked_snps = 0

    new_cb = None
    if need_counts:
        n_genes_before = len(cb.gene_ids)
        chroms = [cb.grid.chrom[int(m)] for m in cb.gene_markers]
        starts = (
            cb.gene_starts
            if cb.gene_starts is not None
            else cb.grid.start[cb.gene_markers]
        )
        ends = (
            cb.gene_ends if cb.gene_ends is not None else cb.grid.end[cb.gene_markers]
        )
        clusters = tandem_paralog_clusters(
            cb.gene_ids,
            chroms,
            starts,
            ends,
            resource,
            max_gap_bp=options.tandem_max_gap_bp,
            min_perc_id=options.tandem_min_perc_id,
            include_tandem=options.collapse_tandem,
            include_coregulated=options.collapse_coregulated,
        )
        new_cb, cluster_map, removed_gene_spans = _collapse_counts_bundle(cb, clusters)
        counts_par_obj = ParalogProvenance(
            applied=True,
            counts_collapsed=True,
            snps_masked_applied=False,
            source=resource.source,
            genome=resource.genome,
            resource_sha256=resource.fingerprint(),
            counts_policy=counts_paralog_policy(options, resource),
            options=asdict(options),
            genes_before=int(n_genes_before),
            genes_after=int(len(new_cb.gene_ids)),
            clusters_collapsed=int(len(cluster_map)),
            snps_masked=0,
            clusters=cluster_map,
            removed_gene_spans=removed_gene_spans,
        )
        counts_par_prov = counts_par_obj.to_dict(include_snp_fields=False)
    else:
        counts_par_obj = prev_counts_par or ParalogProvenance(
            applied=False,
            counts_collapsed=False,
            snps_masked_applied=False,
            source=resource.source,
            genome=resource.genome,
            resource_sha256=resource.fingerprint(),
            counts_policy=counts_paralog_policy(options, resource),
            options=asdict(options),
            genes_before=int(len(cb.gene_ids)),
            genes_after=int(len(cb.gene_ids)),
            clusters_collapsed=0,
            snps_masked=0,
        )
        counts_par_prov = counts_par_obj.to_dict(include_snp_fields=False)

    if is_dual:
        dual_par_prov = replace(
            counts_par_obj,
            applied=True,
            snps_masked_applied=bool(already_snps or need_snps),
            snps_masked=int(masked_snps),
            snp_mask_spans=snp_mask_spans_json,
            snp_policy=(
                snp_paralog_policy(options, resource)
                if (already_snps or need_snps)
                else {"enabled": False}
            ),
            options=asdict(options),
        ).to_dict(include_snp_fields=True)
        dual_only: dict[str, object] = {"paralogs": dual_par_prov}
        if recounted_molecule_audit is not None:
            dual_only["molecule_counting"] = recounted_molecule_audit
        return prepared._update_provenance(
            counts_only={"paralogs": counts_par_prov} if need_counts else None,
            dual_only=dual_only,
            bundle=new_cb,
            alleles=new_alleles,
            ploidy=None if alleles_modified else prepared.ploidy,
        )
    return prepared._update_provenance(
        counts_only={"paralogs": counts_par_prov},
        bundle=new_cb,
    )
