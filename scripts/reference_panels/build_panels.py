"""Build release-ready hg38/GENCODE-v44 expression reference panels for BarcodeCNV."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import issparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    DEFAULT_BCELLS_V1,
    DEFAULT_GTF,
    DEFAULT_GTF_SHA256,
    DEFAULT_GTF_URL,
    clean_dir,
    download_file,
    finalize_release_panel,
    load_nuclear_gtf,
    prefix_panel_profiles,
    sha256_file,
    strip_donor_prefix,
)

from barcodecnv import (  # noqa: E402
    ReferencePanel,
    merge_panels,
    panel_from_anndata,
    read_panel,
)
from barcodecnv.prep.resources import (  # noqa: E402
    EXPRESSION_PANELS,
    ensure_expression_panel,
)

LOG = logging.getLogger("build_panels")

BM_V4_VERSION = "a43d1b30-44d6-403d-b0fb-e5502d3f47cd"
BM_V4_URL = f"https://datasets.cellxgene.cziscience.com/{BM_V4_VERSION}.h5ad"
BM_V4_COLLECTION = (
    "https://cellxgene.cziscience.com/collections/2317da21-e990-4002-85e2-b75f94f78403"
)
BM_V4_DOI = "https://doi.org/10.1038/s41590-026-02668-3"

HLCA_VERSION = "688185ad-11c2-4172-a53a-f4f1f4076860"
HLCA_URL = f"https://datasets.cellxgene.cziscience.com/{HLCA_VERSION}.h5ad"
HLCA_COLLECTION = (
    "https://cellxgene.cziscience.com/collections/6f6d381a-7701-4781-935c-db10d30de293"
)
HLCA_DOI = "https://doi.org/10.1038/s41591-023-02327-2"

TABULA_IMMUNE_VERSION = "78b60b70-129a-4a6d-b15f-825b241eec66"
TABULA_IMMUNE_URL = (
    f"https://datasets.cellxgene.cziscience.com/{TABULA_IMMUNE_VERSION}.h5ad"
)
TABULA_COLLECTION = (
    "https://cellxgene.cziscience.com/collections/e5f58829-1a66-40b5-a624-9046778e74f5"
)
TABULA_DOI = "https://doi.org/10.1126/science.abl4896"

B_LINEAGE_TYPES = (
    "early pro-B cell",
    "precursor B cell",
    "immature B cell",
    "mature B cell",
    "plasma cell",
)
TABULA_HOLDOUT_DONORS = ("TSP1", "TSP6", "TSP7", "TSP20")
TABULA_5P_B_TYPES = ("B cell", "plasma cell")
HLCA_DONOR_PREFIX = (
    "homosapiens_None_2023_None_sikkemalisa_001_d10_1101_2022_03_10_483747"
)
BM_NICHE_EXCLUDE = (
    "mesenchymal stem cell of femoral bone marrow",
    "endothelial cell of sinusoid",
    "endothelial cell of arteriole",
    "blood vessel smooth muscle cell",
    "fibrochondrocyte",
    "marrow fibroblast",
)


def _is_nonneg_int_matrix(mat) -> bool:
    data = mat.data if issparse(mat) else np.asarray(mat)
    if data.size == 0:
        return True
    if not np.isfinite(data).all() or np.any(data < 0):
        return False
    return bool(np.max(np.abs(data - np.rint(data))) <= 1e-6)


def _sample_h5_matrix_rows(node, n_rows: int):
    """Read at most ``n_rows`` rows from an HDF5 matrix node without loading unused layers."""
    if isinstance(node, h5py.Group):
        try:
            from anndata.io import sparse_dataset
        except ImportError:  # pragma: no cover
            from anndata.experimental import sparse_dataset

        ds = sparse_dataset(node)
        if getattr(ds, "format", None) == "csc":
            # Read a bounded leading column slice to avoid scanning the full CSC matrix
            return ds[:, : min(256, ds.shape[1])][: min(n_rows, ds.shape[0]), :]
        return ds[: min(n_rows, ds.shape[0]), :]
    return node[: min(n_rows, node.shape[0]), :]


def _inspect_h5ad(
    h5ad_path: Path,
    *,
    obs_cols: tuple[str, ...],
) -> tuple[pd.DataFrame, bool, str | None]:
    """Read lightweight obs metadata directly from HDF5 and detect raw integer count storage."""
    try:
        from anndata.io import read_elem
    except ImportError:  # pragma: no cover
        from anndata.experimental import read_elem

    with h5py.File(h5ad_path, "r") as h5f:
        obs = read_elem(h5f["obs"])
        present_cols = [c for c in obs_cols if c in obs.columns]
        obs_df = obs[present_cols].copy()
        for c in present_cols:
            obs_df[c] = obs_df[c].astype(str)

        n_sample = min(64, len(obs_df))
        use_raw = False
        layer = None
        if (
            "raw" in h5f
            and isinstance(h5f["raw"], h5py.Group)
            and "X" in h5f["raw"]
            and h5f["raw"]["X"].attrs.get("encoding-type") != "null"
        ):
            sample = _sample_h5_matrix_rows(h5f["raw"]["X"], n_sample)
            if _is_nonneg_int_matrix(sample):
                use_raw = True
        if not use_raw and "layers" in h5f and isinstance(h5f["layers"], h5py.Group):
            layers_grp = h5f["layers"]
            for cand_layer in ("decontXcounts", "counts", "raw_counts", "raw"):
                if cand_layer in layers_grp:
                    sample = _sample_h5_matrix_rows(layers_grp[cand_layer], n_sample)
                    if _is_nonneg_int_matrix(sample):
                        layer = cand_layer
                        break
        if not use_raw and layer is None:
            if "X" not in h5f or h5f["X"].attrs.get("encoding-type") == "null":
                raise RuntimeError(
                    f"Could not find raw nonnegative integer counts in {h5ad_path}"
                )
            sample = _sample_h5_matrix_rows(h5f["X"], n_sample)
            if not _is_nonneg_int_matrix(sample):
                raise RuntimeError(
                    f"Could not find raw nonnegative integer counts in {h5ad_path}"
                )
        return obs_df, use_raw, layer


def _qualifying_assays(
    obs_df: pd.DataFrame,
    assay_specs: list[tuple[str, str, str]],
    *,
    base_mask: np.ndarray,
    min_cells: int,
) -> list[tuple[str, str, str]]:
    """Return assay specs that have at least one donor x cell_type or pooled group >= min_cells."""
    kept: list[tuple[str, str, str]] = []
    for assay, tag, capture in assay_specs:
        m = base_mask & (obs_df["assay"].to_numpy() == assay)
        if not np.any(m):
            continue
        sub = obs_df.loc[m, ["donor_id", "cell_type"]]
        donor_max = (
            int(sub.groupby(["donor_id", "cell_type"], observed=True).size().max())
            if len(sub)
            else 0
        )
        pooled_max = (
            int(sub.groupby("cell_type", observed=True).size().max()) if len(sub) else 0
        )
        if max(donor_max, pooled_max) >= min_cells:
            LOG.info(
                "  assay %-12s -> %d cells (%d donor-type groups, max pooled=%d)",
                assay,
                int(m.sum()),
                sub.groupby(["donor_id", "cell_type"], observed=True).ngroups,
                pooled_max,
            )
            kept.append((assay, tag, capture))
    return kept


def _extract_assay_subpanels(
    h5ad_path: Path,
    assay_specs: list[tuple[str, str, str]],
    *,
    base_filter: dict | np.ndarray | None = None,
    assay_series: pd.Series | None = None,
    include_pooled: bool = True,
    gtf_df: pd.DataFrame,
    min_cells: int,
    use_raw: bool,
    layer: str | None,
    metadata_base: dict[str, str],
    chunk_size: int,
) -> list[ReferencePanel]:
    panels: list[ReferencePanel] = []
    for assay, tag, capture in assay_specs:
        if isinstance(base_filter, np.ndarray):
            if assay_series is None:
                raise ValueError("assay_series required with boolean base_filter mask")
            fobs: dict | np.ndarray = base_filter & (assay_series.to_numpy() == assay)
        else:
            fobs = {**(base_filter or {}), "assay": assay}
        mmap = {**metadata_base, "capture": capture, "platform": assay}
        sub = panel_from_anndata(
            h5ad_path,
            groupby=["donor_id", "cell_type"],
            min_cells=min_cells,
            layer=layer,
            use_raw=use_raw,
            genes=gtf_df,
            filter_obs=fobs,
            include_pooled=include_pooled,
            id=tag,
            genome="hg38",
            annotation="GENCODE v44",
            metadata_map=mmap,
            chunk_size=chunk_size,
        )
        panels.append(prefix_panel_profiles(sub, tag))
    return panels


def _b_cells_v2_sources_md(
    v1_sources_md: str, bm_sha256: str, ts_sha256: str, gtf_sha256: str
) -> str:
    return (
        "# BarcodeCNV B-cell expression panel, version 2 (`b-cells-v2`)\n\n"
        "This panel extends `b-cells-v1` (Tabula Sapiens v2 3' + Human Tonsil Atlas 2.0) "
        "with normal adult human bone marrow B-lineage and plasma-cell pseudobulks "
        "(10x Genomics 3' v3 and Chromium GEM-X 3' v4) plus Tabula Sapiens v2 5' B-lineage "
        "pseudobulks (10x 5' v2, excluding reserved holdout donors `TSP1`, `TSP6`, `TSP7`, `TSP20`).\n"
        "Data are derived expression summaries distributed under "
        "[Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/).\n\n"
        "## Human Bone Marrow Hematopoietic and Niche Atlas (GEM-X 3' v4 & 3' v3)\n\n"
        "Publication: [doi:10.1038/s41590-026-02668-3](https://doi.org/10.1038/s41590-026-02668-3)\n"
        f"- CZ CELLxGENE Discover collection: {BM_V4_COLLECTION}\n"
        f"- Dataset version: `{BM_V4_VERSION}` (`sha256:{bm_sha256}`)\n"
        f"- Download URL: {BM_V4_URL}\n"
        "- Selection: `disease == 'normal'`, `assay in ('10x 3\\' v4', '10x 3\\' v3')`, "
        "`cell_type in ('early pro-B cell', 'precursor B cell', 'immature B cell', "
        "'mature B cell', 'plasma cell')`, `min_cells = 30`, per `(donor_id, cell_type)` "
        "plus cross-donor pooled profiles.\n\n"
        "## Tabula Sapiens v2 (5' B-lineage & plasma cells)\n\n"
        "The Tabula Sapiens Consortium, *The Tabula Sapiens: A multiple-organ, single-cell "
        "transcriptomic atlas of humans*, Science (2022), "
        "[doi:10.1126/science.abl4896](https://doi.org/10.1126/science.abl4896).\n"
        f"- CZ CELLxGENE Discover collection: {TABULA_COLLECTION}\n"
        f"- Dataset version: `{TABULA_IMMUNE_VERSION}` (`sha256:{ts_sha256}`)\n"
        f"- Download URL: {TABULA_IMMUNE_URL}\n"
        "- Selection: `assay == '10x 5\\' v2'`, `cell_type in ('B cell', 'plasma cell')`, "
        "excluding holdout donors (`TSP1`, `TSP6`, `TSP7`, `TSP20`), `min_cells = 100`, "
        "per `(donor_id, cell_type)`.\n\n"
        "## Gene Annotation\n\n"
        f"- GENCODE human release 44 (nuclear chromosomes, excluding `chrMT`): `sha256:{gtf_sha256}`\n\n"
        "## Upstream `b-cells-v1` Attributions Retained\n\n"
        + v1_sources_md.strip()
        + "\n"
    )


def _lung_epi_sources_md(hlca_sha256: str, gtf_sha256: str) -> str:
    return (
        "# BarcodeCNV Lung Epithelium expression panel, version 1 (`lung-epithelium-v1`)\n\n"
        "Derived pseudobulk normal human lung epithelial reference panel across 10x 3' and 5' "
        "droplet chemistries from the Human Lung Cell Atlas (HLCA Core), distributed under "
        "[Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/).\n\n"
        "## Human Lung Cell Atlas (HLCA Core)\n\n"
        "Sikkema et al., *An integrated cell atlas of the human lung in health and disease*, "
        "Nature Medicine (2023), [doi:10.1038/s41591-023-02327-2](https://doi.org/10.1038/s41591-023-02327-2).\n"
        f"- CZ CELLxGENE Discover collection: {HLCA_COLLECTION}\n"
        f"- Dataset version: `{HLCA_VERSION}` (`sha256:{hlca_sha256}`)\n"
        f"- Download URL: {HLCA_URL}\n"
        "- Selection: `disease == 'normal'`, `ann_level_1 == 'Epithelial'`, droplet 10x assays "
        "(`10x 3' v2`, `10x 3' v3`, `10x 5' v1`, `10x 5' v2`), `min_cells = 50`, per "
        "`(donor_id, cell_type)` plus per-assay cross-donor pooled profiles.\n\n"
        "## Gene Annotation\n\n"
        f"- GENCODE human release 44 (nuclear chromosomes, excluding `chrMT`): `sha256:{gtf_sha256}`\n"
    )


def _immune_sources_md(tabula_sha256: str, bm_sha256: str, gtf_sha256: str) -> str:
    return (
        "# BarcodeCNV Pan-Immune expression panel, version 1 (`immune-v1`)\n\n"
        "Derived pseudobulk normal human immune and bone-marrow hematopoietic reference panel "
        "combining Tabula Sapiens v2 (Immune compartment) and adult human bone marrow "
        "(including 10x GEM-X 3' v4 progenitors through mature/plasma lineages), distributed under "
        "[Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/).\n\n"
        "## Tabula Sapiens v2 (Immune)\n\n"
        "The Tabula Sapiens Consortium, *The Tabula Sapiens: A multiple-organ, single-cell "
        "transcriptomic atlas of humans*, Science (2022), "
        "[doi:10.1126/science.abl4896](https://doi.org/10.1126/science.abl4896).\n"
        f"- CZ CELLxGENE Discover collection: {TABULA_COLLECTION}\n"
        f"- Dataset version: `{TABULA_IMMUNE_VERSION}` (`sha256:{tabula_sha256}`)\n"
        f"- Download URL: {TABULA_IMMUNE_URL}\n"
        "- Selection: normal immune cells on 10x droplet chemistries (`10x 3' v3`, `10x 5' v2`), "
        "excluding Smart-seq2/Smart-seq3, `min_cells = 100`, per `(donor_id, cell_type)` plus "
        "per-assay cross-donor pooled profiles.\n\n"
        "## Human Bone Marrow Hematopoietic and Niche Atlas (GEM-X 3' v4 & 3' v3)\n\n"
        f"Publication: [doi:10.1038/s41590-026-02668-3]({BM_V4_DOI})\n"
        f"- CZ CELLxGENE Discover collection: {BM_V4_COLLECTION}\n"
        f"- Dataset version: `{BM_V4_VERSION}` (`sha256:{bm_sha256}`)\n"
        f"- Download URL: {BM_V4_URL}\n"
        "- Selection: `disease == 'normal'`, `assay in ('10x 3\\' v4', '10x 3\\' v3')`, "
        "`min_cells = 50`, per `(donor_id, cell_type)` plus per-assay cross-donor pooled profiles; "
        "non-immune stromal and vascular niche cell types (mesenchymal stem cell of femoral "
        "bone marrow, marrow fibroblast, fibrochondrocyte, endothelial cells, smooth muscle) "
        "are excluded.\n\n"
        "## Gene Annotation\n\n"
        f"- GENCODE human release 44 (nuclear chromosomes, excluding `chrMT`): `sha256:{gtf_sha256}`\n"
    )


def _resolve_b_cells_v1(explicit_dir: Path | None) -> Path:
    if explicit_dir is not None:
        return Path(explicit_dir)
    if DEFAULT_BCELLS_V1.is_dir():
        return DEFAULT_BCELLS_V1
    if "b-cells-v1" in EXPRESSION_PANELS:
        return ensure_expression_panel(
            Path.home() / ".local/share/barcodecnv/hg38", "b-cells-v1"
        )
    raise FileNotFoundError(
        "b-cells-v1 panel directory not found; pass --b-cells-v1 PATH"
    )


def build_all_panels(
    *,
    requested: set[str],
    out_dir: Path,
    tmp_dir: Path,
    gtf_path: Path,
    b_cells_v1_dir: Path | None,
    chunk_size: int,
    keep_downloads: bool,
) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    if not gtf_path.exists():
        download_file(DEFAULT_GTF_URL, gtf_path, expected_sha256=DEFAULT_GTF_SHA256)
    gtf_sha256 = sha256_file(gtf_path)
    gtf_df = load_nuclear_gtf(gtf_path)

    results: list[dict] = []
    bm_sha256 = ""
    p_v1: ReferencePanel | None = None
    v1_sources_md = ""
    bm_b_panels: list[ReferencePanel] = []
    bm_immune_subpanels: list[ReferencePanel] = []

    # 1. BM v4 H5AD serves both b-cells-v2 and the BM hematopoietic half of immune-v1.
    if "b-cells-v2" in requested or "immune-v1" in requested:
        bm_h5ad, bm_sha256 = download_file(BM_V4_URL, tmp_dir / "bm_v4.h5ad")
        bm_obs, bm_raw, bm_layer = _inspect_h5ad(
            bm_h5ad, obs_cols=("disease", "assay", "donor_id", "cell_type")
        )
        bm_normal = bm_obs["disease"].to_numpy() == "normal"

        if "b-cells-v2" in requested:
            LOG.info("Extracting BM B-lineage subpanels for b-cells-v2...")
            v1_dir = _resolve_b_cells_v1(b_cells_v1_dir)
            p_v1 = read_panel(v1_dir)
            v1_sources_md = (
                (v1_dir / "SOURCES.md").read_text(encoding="utf-8")
                if (v1_dir / "SOURCES.md").is_file()
                else ""
            )
            bm_b_assays = _qualifying_assays(
                bm_obs,
                [("10x 3' v4", "bm_3v4", "3prime"), ("10x 3' v3", "bm_3v3", "3prime")],
                base_mask=bm_normal
                & bm_obs["cell_type"].isin(B_LINEAGE_TYPES).to_numpy(),
                min_cells=30,
            )
            bm_b_panels = _extract_assay_subpanels(
                bm_h5ad,
                bm_b_assays,
                base_filter={"disease": "normal", "cell_type": B_LINEAGE_TYPES},
                gtf_df=gtf_df,
                min_cells=30,
                use_raw=bm_raw,
                layer=bm_layer,
                metadata_base={"study": "BM_CHIP_2026", "tissue": "bone_marrow"},
                chunk_size=chunk_size,
            )

        if "immune-v1" in requested:
            LOG.info("Extracting bone-marrow immune subpanels from BM v4...")
            bm_imm_mask = bm_normal & (
                ~bm_obs["cell_type"].isin(BM_NICHE_EXCLUDE).to_numpy()
            )
            bm_imm_assays = _qualifying_assays(
                bm_obs,
                [("10x 3' v4", "bm_3v4", "3prime"), ("10x 3' v3", "bm_3v3", "3prime")],
                base_mask=bm_imm_mask,
                min_cells=50,
            )
            bm_immune_subpanels = _extract_assay_subpanels(
                bm_h5ad,
                bm_imm_assays,
                base_filter=bm_imm_mask,
                assay_series=bm_obs["assay"],
                gtf_df=gtf_df,
                min_cells=50,
                use_raw=bm_raw,
                layer=bm_layer,
                metadata_base={"study": "BM_CHIP_2026", "tissue": "bone_marrow"},
                chunk_size=chunk_size,
            )

        if not keep_downloads:
            bm_h5ad.unlink(missing_ok=True)
            LOG.info("Deleted temporary H5AD %s", bm_h5ad)

    # 2. HLCA Core -> lung-epithelium-v1
    if "lung-epithelium-v1" in requested:
        LOG.info("Building lung-epithelium-v1...")
        hlca_h5ad, hlca_sha256 = download_file(HLCA_URL, tmp_dir / "hlca_core.h5ad")
        hlca_obs, hlca_raw, hlca_layer = _inspect_h5ad(
            hlca_h5ad,
            obs_cols=(
                "disease",
                "ann_level_1",
                "assay",
                "study",
                "donor_id",
                "cell_type",
            ),
        )
        hlca_base = (hlca_obs["disease"].to_numpy() == "normal") & (
            hlca_obs["ann_level_1"].to_numpy() == "Epithelial"
        )
        hlca_assays = _qualifying_assays(
            hlca_obs,
            [
                ("10x 3' v2", "hlca_3v2", "3prime"),
                ("10x 3' v3", "hlca_3v3", "3prime"),
                ("10x 5' v1", "hlca_5v1", "5prime"),
                ("10x 5' v2", "hlca_5v2", "5prime"),
            ],
            base_mask=hlca_base,
            min_cells=50,
        )
        if not hlca_assays:
            raise RuntimeError("No qualifying HLCA normal epithelial assays found")
        hlca_panels = _extract_assay_subpanels(
            hlca_h5ad,
            hlca_assays,
            base_filter={"disease": "normal", "ann_level_1": "Epithelial"},
            gtf_df=gtf_df,
            min_cells=50,
            use_raw=hlca_raw,
            layer=hlca_layer,
            metadata_base={"tissue": "lung"},
            chunk_size=chunk_size,
        )
        merged_lung = (
            hlca_panels[0]
            if len(hlca_panels) == 1
            else merge_panels(
                hlca_panels,
                id="lung-epithelium-v1",
                genome="hg38",
                annotation="GENCODE v44",
            )
        )
        merged_lung = strip_donor_prefix(merged_lung, HLCA_DONOR_PREFIX)
        prov_lung = {
            **merged_lung.provenance,
            "gene_universe": "nuclear GENCODE v44 Ensembl IDs (excluding chrMT)",
            "recipe": "scripts/reference_panels/build_panels.py:lung-epithelium-v1",
            "sources": [
                {
                    "key": "hlca_core",
                    "dataset_version": HLCA_VERSION,
                    "doi": HLCA_DOI,
                    "url": HLCA_URL,
                    "sha256": hlca_sha256,
                },
                {
                    "key": "gtf",
                    "url": DEFAULT_GTF_URL,
                    "sha256": gtf_sha256,
                },
            ],
        }
        merged_lung = replace(
            merged_lung, id="lung-epithelium-v1", provenance=prov_lung
        )
        panel_dir = out_dir / "lung-epithelium-v1"
        clean_dir(panel_dir)
        results.append(
            finalize_release_panel(
                merged_lung,
                panel_dir,
                sources_md=_lung_epi_sources_md(hlca_sha256, gtf_sha256),
                tar_path=out_dir / "lung-epithelium-v1.tar.gz",
            )
        )
        if not keep_downloads:
            hlca_h5ad.unlink(missing_ok=True)
            LOG.info("Deleted temporary H5AD %s", hlca_h5ad)

    # 3. Tabula Sapiens v2 Immune -> 5' B cells (for b-cells-v2) + immune-v1
    if "b-cells-v2" in requested or "immune-v1" in requested:
        LOG.info("Inspecting Tabula Sapiens v2 Immune for requested panels...")
        ts_h5ad, ts_sha256 = download_file(
            TABULA_IMMUNE_URL, tmp_dir / "tabula_immune_v2.h5ad"
        )
        ts_obs, ts_raw, ts_layer = _inspect_h5ad(
            ts_h5ad,
            obs_cols=("disease", "assay", "donor_id", "cell_type", "tissue"),
        )
        ts_filter: dict = {}
        if "disease" in ts_obs.columns and "normal" in set(ts_obs["disease"]):
            ts_base = ts_obs["disease"].to_numpy() == "normal"
            ts_filter["disease"] = "normal"
        else:
            ts_base = np.ones(len(ts_obs), dtype=bool)

        if "b-cells-v2" in requested:
            assert p_v1 is not None
            LOG.info(
                "Extracting Tabula Sapiens 5' v2 B/plasma profiles for b-cells-v2..."
            )
            ts_5p_b_mask = (
                ts_base
                & ts_obs["cell_type"].isin(TABULA_5P_B_TYPES).to_numpy()
                & (~ts_obs["donor_id"].isin(TABULA_HOLDOUT_DONORS).to_numpy())
            )
            ts_5p_b_panels = _extract_assay_subpanels(
                ts_h5ad,
                [("10x 5' v2", "ts_5v2", "5prime")],
                base_filter=ts_5p_b_mask,
                assay_series=ts_obs["assay"],
                include_pooled=False,
                gtf_df=gtf_df,
                min_cells=100,
                use_raw=ts_raw,
                layer=ts_layer,
                metadata_base={"study": "TabulaSapiens_v2"},
                chunk_size=chunk_size,
            )
            merged_b2 = merge_panels(
                [p_v1, *bm_b_panels, *ts_5p_b_panels],
                id="b-cells-v2",
                genome="hg38",
                annotation="GENCODE v44",
            )
            prov_b2 = {
                **merged_b2.provenance,
                "gene_universe": "intersection of b-cells-v1 with nuclear GENCODE v44 Ensembl IDs (excluding chrMT)",
                "recipe": "scripts/reference_panels/build_panels.py:b-cells-v2",
                "holdouts": {"Tabula": list(TABULA_HOLDOUT_DONORS)},
                "sources": [
                    {
                        "key": "b-cells-v1",
                        "origin": "Tabula Sapiens v2 + HCATonsilData 2.0",
                    },
                    {
                        "key": "bm_chip_2026",
                        "dataset_version": BM_V4_VERSION,
                        "doi": BM_V4_DOI,
                        "url": BM_V4_URL,
                        "sha256": bm_sha256,
                    },
                    {
                        "key": "tabula_sapiens_immune_v2",
                        "dataset_version": TABULA_IMMUNE_VERSION,
                        "doi": TABULA_DOI,
                        "url": TABULA_IMMUNE_URL,
                        "sha256": ts_sha256,
                    },
                    {
                        "key": "gtf",
                        "url": DEFAULT_GTF_URL,
                        "sha256": gtf_sha256,
                    },
                ],
            }
            merged_b2 = replace(merged_b2, provenance=prov_b2)
            panel_dir = out_dir / "b-cells-v2"
            clean_dir(panel_dir)
            results.append(
                finalize_release_panel(
                    merged_b2,
                    panel_dir,
                    sources_md=_b_cells_v2_sources_md(
                        v1_sources_md, bm_sha256, ts_sha256, gtf_sha256
                    ),
                    tar_path=out_dir / "b-cells-v2.tar.gz",
                )
            )

        if "immune-v1" in requested:
            LOG.info("Building immune-v1...")
            ts_assays = _qualifying_assays(
                ts_obs,
                [("10x 3' v3", "ts_3v3", "3prime"), ("10x 5' v2", "ts_5v2", "5prime")],
                base_mask=ts_base,
                min_cells=100,
            )
            if not ts_assays:
                raise RuntimeError(
                    "No qualifying Tabula Sapiens Immune 10x droplet assays found"
                )
            ts_panels = _extract_assay_subpanels(
                ts_h5ad,
                ts_assays,
                base_filter=ts_filter,
                gtf_df=gtf_df,
                min_cells=100,
                use_raw=ts_raw,
                layer=ts_layer,
                metadata_base={"study": "TabulaSapiens_v2"},
                chunk_size=chunk_size,
            )
            merged_immune = merge_panels(
                [*ts_panels, *bm_immune_subpanels],
                id="immune-v1",
                genome="hg38",
                annotation="GENCODE v44",
            )
            prov_immune = {
                **merged_immune.provenance,
                "gene_universe": "shared nuclear GENCODE v44 Ensembl IDs (excluding chrMT)",
                "recipe": "scripts/reference_panels/build_panels.py:immune-v1",
                "excluded_bm_niche_cell_types": list(BM_NICHE_EXCLUDE),
                "sources": [
                    {
                        "key": "tabula_sapiens_immune_v2",
                        "dataset_version": TABULA_IMMUNE_VERSION,
                        "doi": TABULA_DOI,
                        "url": TABULA_IMMUNE_URL,
                        "sha256": ts_sha256,
                    },
                    {
                        "key": "bm_chip_2026",
                        "dataset_version": BM_V4_VERSION,
                        "doi": BM_V4_DOI,
                        "url": BM_V4_URL,
                        "sha256": bm_sha256,
                    },
                    {
                        "key": "gtf",
                        "url": DEFAULT_GTF_URL,
                        "sha256": gtf_sha256,
                    },
                ],
            }
            merged_immune = replace(merged_immune, provenance=prov_immune)
            panel_dir = out_dir / "immune-v1"
            clean_dir(panel_dir)
            results.append(
                finalize_release_panel(
                    merged_immune,
                    panel_dir,
                    sources_md=_immune_sources_md(ts_sha256, bm_sha256, gtf_sha256),
                    tar_path=out_dir / "immune-v1.tar.gz",
                )
            )
        if not keep_downloads:
            ts_h5ad.unlink(missing_ok=True)
            LOG.info("Deleted temporary H5AD %s", ts_h5ad)

    # Write combined SHA256SUMS.txt and release_manifest.json
    sha_lines = [f"{r['tar_sha256']}  {Path(r['tar_path']).name}" for r in results]
    (out_dir / "SHA256SUMS.txt").write_text(
        "\n".join(sha_lines) + "\n", encoding="utf-8"
    )

    exp_panels_template = {
        r["id"]: [
            f"https://zenodo.org/records/<RECORD_ID>/files/{Path(r['tar_path']).name}",
            r["tar_sha256"],
        ]
        for r in results
    }
    manifest_payload = {
        "panels": results,
        "expression_panels_template": exp_panels_template,
    }
    (out_dir / "release_manifest.json").write_text(
        json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8"
    )
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--panels",
        nargs="+",
        choices=("b-cells-v2", "lung-epithelium-v1", "immune-v1"),
        default=["b-cells-v2", "lung-epithelium-v1", "immune-v1"],
        help="Panels to build",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("scratch/panel_releases"),
        help="Output staging directory for panels and .tar.gz archives",
    )
    p.add_argument(
        "--tmp-dir",
        type=Path,
        default=None,
        help="Temporary directory for downloaded .h5ad files (defaults to <out-dir>/_tmp_downloads)",
    )
    p.add_argument(
        "--gtf",
        type=Path,
        default=DEFAULT_GTF,
        help="Path to GENCODE v44 GTF (.gtf.gz)",
    )
    p.add_argument(
        "--b-cells-v1",
        type=Path,
        default=None,
        help="Path to existing b-cells-v1 panel directory",
    )
    p.add_argument(
        "--chunk-size",
        type=int,
        default=20_000,
        help="Cell chunk size for backed AnnData aggregation",
    )
    p.add_argument(
        "--keep-downloads",
        action="store_true",
        help="Retain downloaded .h5ad files after extraction",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args(argv)
    tmp_dir = args.tmp_dir or (args.out_dir / "_tmp_downloads")
    summaries = build_all_panels(
        requested=set(args.panels),
        out_dir=args.out_dir,
        tmp_dir=tmp_dir,
        gtf_path=args.gtf,
        b_cells_v1_dir=args.b_cells_v1,
        chunk_size=args.chunk_size,
        keep_downloads=args.keep_downloads,
    )
    if not args.keep_downloads and tmp_dir.exists() and not any(tmp_dir.iterdir()):
        tmp_dir.rmdir()
    print(json.dumps(summaries, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
