"""10x matrices and explicit annotation tables to the validated cell bundle."""

import gzip
import logging
from collections.abc import Mapping
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.sparse import csc_matrix

from ..core.genome import (
    build_matches_genome,
    canonical_genes,
    chromosome_key,
    extract_plink_map_build,
    get_genome,
)
from ..core.genome import (
    canonical_gene as canonical_gene,
)
from ..core.genome import (
    canonical_genome_build as canonical_genome_build,
)
from ..core.genome import (
    normalize_chromosome as chromosome,
)
from .bundle import CellBundle, nuclear_libraries
from .data import Grid, Loci
from .expression import ExpressionInput

LOG = logging.getLogger(__name__)


def table(path):
    if isinstance(path, pd.DataFrame):
        return path.copy().astype("string")
    import csv

    name = str(path).lower()
    if name.endswith((".tsv", ".tsv.gz")):
        return pd.read_csv(
            path,
            sep="\t",
            dtype=str,
            keep_default_na=False,
            quoting=csv.QUOTE_NONE,
        )
    if name.endswith((".csv", ".csv.gz")):
        return pd.read_csv(path, sep=",", dtype=str, keep_default_na=False)
    # For unknown extensions (.txt, etc.), sniff only tab vs comma on the first line
    # so 1-column headers like "cell" never sniff 'l' as a delimiter.
    p = Path(path)
    opener = gzip.open if name.endswith(".gz") else open
    with opener(p, "rt", encoding="utf-8") as fh:
        first_line = fh.readline()
    sep = "\t" if "\t" in first_line else ("," if "," in first_line else "\t")
    if sep == "\t":
        return pd.read_csv(
            path,
            sep="\t",
            dtype=str,
            keep_default_na=False,
            quoting=csv.QUOTE_NONE,
        )
    return pd.read_csv(path, sep=",", dtype=str, keep_default_na=False)


def read_10x(path):
    path = Path(path)
    if path.is_dir():

        def find(name):
            for candidate in (path / name, path / (name + ".gz")):
                if candidate.exists():
                    return candidate
            raise FileNotFoundError(f"missing {name} in {path}")

        features = pd.read_csv(
            find("features.tsv"),
            sep="\t",
            header=None,
            dtype=str,
            keep_default_na=False,
        )
        ids = pd.read_csv(
            find("barcodes.tsv"),
            sep="\t",
            header=None,
            dtype=str,
            keep_default_na=False,
        )[0].tolist()
        source = find("matrix.mtx")
        with (
            gzip.open(source, "rb") if source.suffix == ".gz" else source.open("rb")
        ) as f:
            counts = csc_matrix(mmread(f, spmatrix=False))
        keep = (
            features[2].eq("Gene Expression").to_numpy()
            if features.shape[1] >= 3
            else np.ones(len(features), bool)
        )
        genes = features[0][keep].tolist()
        counts = counts[keep]
    else:
        with h5py.File(path) as f:
            if "matrix" not in f or not isinstance(f["matrix"], h5py.Group):
                raise ValueError(
                    f"10x HDF5 file {path} is missing required group 'matrix'"
                )
            m = f["matrix"]
            for key in ("data", "indices", "indptr", "shape", "barcodes", "features"):
                if key not in m:
                    raise ValueError(
                        f"10x HDF5 file {path} is missing required entry 'matrix/{key}'"
                    )
            features = m["features"]
            if not isinstance(features, h5py.Group) or "id" not in features:
                raise ValueError(
                    f"10x HDF5 file {path} is missing required dataset 'matrix/features/id'"
                )
            counts = csc_matrix(
                (m["data"][:], m["indices"][:], m["indptr"][:]),
                shape=tuple(m["shape"][:]),
            )
            ids = m["barcodes"].asstr()[:].tolist()
            keep = (
                features["feature_type"].asstr()[:] == "Gene Expression"
                if "feature_type" in features
                else np.ones(counts.shape[0], bool)
            )
            genes = features["id"].asstr()[:][keep].tolist()
            counts = counts[keep]
    if len(set(ids)) != len(ids) or counts.shape != (len(genes), len(ids)):
        raise ValueError("10x axes disagree or cell IDs repeat")
    if (
        np.any(~np.isfinite(counts.data))
        or np.any(counts.data < 0)
        or np.any(counts.data != np.floor(counts.data))
    ):
        raise ValueError("10x counts must be nonnegative integers")
    return counts, canonical_genes(genes), ids


def read_expression(source):
    if isinstance(source, ExpressionInput):
        return source.counts, list(source.genes), list(source.cells)
    return read_10x(source)


_GENE_COLUMN_ALIASES = {
    "gene_id": "gene",
    "chrom": "chromosome",
    "gene_start": "start",
    "gene_end": "end",
    "gene_symbol": "gene_name",
    "gene_type": "gene_biotype",
}


def validate_gene_resource_genome(source, genome: str | None) -> None:
    """Reject a Resources annotation whose declared genome differs from ``genome``."""
    if (
        genome is not None
        and source is not None
        and hasattr(source, "genes")
        and hasattr(source, "genome")
        and canonical_genome_build(source.genome) != canonical_genome_build(genome)
    ):
        raise ValueError(
            f"annotation resources and prepared evidence genomes disagree "
            f"({source.genome!r} vs {genome!r})"
        )


def unwrap_gene_annotation(source, *, genome: str | None = None):
    """Validate a Resources handle's genome and return its underlying genes path/DataFrame."""
    if source is None:
        return None
    validate_gene_resource_genome(source, genome)
    if hasattr(source, "genes") and hasattr(source, "genome"):
        if source.genes is None:
            raise ValueError("resource handle has no gene annotation")
        return source.genes
    return source


def normalize_gene_annotation(
    source,
    *,
    require_gene: bool = True,
    require_spans: bool = False,
    genome: str | None = None,
) -> pd.DataFrame:
    """Read and normalize gene annotations from GTF, TSV/CSV, Resources, or DataFrame.

    Maps supported column aliases (``gene_id``/``chrom``/``gene_start``/``gene_end``/
    ``gene_symbol``/``gene_type``), normalizes chromosome names and canonical gene IDs,
    validates ``Resources.genome`` against ``genome`` when supplied, and validates
    positive 1-based ``int64`` coordinates whenever spans or positions are present.
    Missing file paths always raise ``FileNotFoundError``.
    """
    validate_gene_resource_genome(source, genome)
    if hasattr(source, "genes") and hasattr(source, "genome"):
        source = source.genes
    if isinstance(source, pd.DataFrame):
        result = source.copy()
    else:
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"gene annotation file not found: {source}")
        if path.name.lower().endswith((".gtf", ".gtf.gz")):
            import re

            rows = []
            with (
                gzip.open(path, "rt") if path.suffix.lower() == ".gz" else path.open()
            ) as f:
                for line in f:
                    if line.startswith("#"):
                        continue
                    fields = line.rstrip().split("\t")
                    if len(fields) != 9 or fields[2] != "gene":
                        continue
                    match = re.search(r'(?:^|[\s;])gene_id "([^"]+)"', fields[8])
                    if match:
                        attributes = dict(re.findall(r'(\w+) "([^"]*)"', fields[8]))
                        rows.append(
                            (
                                match[1],
                                fields[0],
                                int(fields[3]),
                                int(fields[4]),
                                attributes.get("gene_name"),
                                attributes.get(
                                    "gene_type", attributes.get("gene_biotype")
                                ),
                                fields[6],
                            )
                        )
            result = pd.DataFrame(
                rows,
                columns=[
                    "gene",
                    "chromosome",
                    "start",
                    "end",
                    "gene_name",
                    "gene_biotype",
                    "strand",
                ],
            )
        else:
            result = table(path)

    rename = {
        src: dst
        for src, dst in _GENE_COLUMN_ALIASES.items()
        if src in result.columns and dst not in result.columns
    }
    if rename:
        result = result.rename(columns=rename)

    if "chromosome" not in result.columns:
        if require_gene:
            raise ValueError("genes need gene and chromosome columns")
        raise ValueError("gene annotation must contain a chromosome column")
    if require_gene and "gene" not in result.columns:
        raise ValueError("genes need gene and chromosome columns")
    if "gene" in result.columns:
        if (
            result["gene"].isna().any()
            or result["gene"].astype(str).str.strip().eq("").any()
        ):
            raise ValueError("gene annotation contains missing or empty gene IDs")
        result["gene"] = canonical_genes(result["gene"].astype(str))
    if (
        result["chromosome"].isna().any()
        or result["chromosome"].astype(str).str.strip().eq("").any()
    ):
        raise ValueError("gene annotation contains missing or empty chromosome names")
    result["chromosome"] = result["chromosome"].astype(str).map(chromosome)

    has_start = "start" in result.columns
    has_end = "end" in result.columns
    if has_start != has_end:
        raise ValueError(
            "gene annotation requires both start and end coordinate columns"
        )
    if require_spans and not (has_start and has_end):
        raise ValueError(
            "gene annotation requires full start/end spans, not just positions"
        )
    if has_start and has_end:
        for key in ("start", "end"):
            values = pd.to_numeric(result[key], errors="raise").to_numpy(dtype=float)
            if (
                not np.isfinite(values).all()
                or np.any(values < 1)
                or np.any(values != np.floor(values))
            ):
                raise ValueError(
                    "gene start/end must be positive 1-based integer coordinates"
                )
            result[key] = values.astype(np.int64)
        if np.any(result["end"] < result["start"]):
            raise ValueError("gene end must not precede gene start")

    if "position" not in result.columns and has_start and has_end:
        result["position"] = (result["start"] + result["end"]) // 2
    if "position" in result.columns:
        pos_vals = pd.to_numeric(result["position"], errors="raise").to_numpy(
            dtype=float
        )
        if (
            not np.isfinite(pos_vals).all()
            or np.any(pos_vals < 1)
            or np.any(pos_vals != np.floor(pos_vals))
        ):
            raise ValueError("gene positions must be positive")
        result["position"] = pos_vals.astype(np.int64)
    elif require_gene:
        raise ValueError(
            "gene annotation requires start/end spans or a position column"
        )
    return result


def read_gene_coordinates(path, *, genome: str | None = None):
    return normalize_gene_annotation(
        path, require_gene=True, require_spans=False, genome=genome
    )


def read_map(path, *, genome: str | None = None):
    if isinstance(path, Mapping):
        files = list(dict.fromkeys(Path(p) for p in path.values()))
    else:
        path = Path(path)
        if path.is_dir():
            candidates = sorted(path.rglob("*.map"))
            if genome is not None:
                kept = []
                conflicting = []
                for candidate in candidates:
                    build_tok = extract_plink_map_build(candidate.name)
                    if build_tok is None or build_matches_genome(build_tok, genome):
                        kept.append(candidate)
                    else:
                        conflicting.append(candidate)
                if not kept and conflicting:
                    raise ValueError(
                        f"genetic map {conflicting[0].name!r} does not match "
                        f"requested genome {canonical_genome_build(genome)!r}"
                    )
                files = kept
            else:
                files = candidates
        else:
            files = [path]
    maps = {}
    for file in files:
        if genome is not None:
            build_tok = extract_plink_map_build(file.name)
            if build_tok is not None and not build_matches_genome(build_tok, genome):
                raise ValueError(
                    f"genetic map {file.name!r} does not match "
                    f"requested genome {canonical_genome_build(genome)!r}"
                )
        t = pd.read_csv(file, sep=r"\s+", header=None, dtype={0: str})
        for chrom, rows in t.groupby(0):
            key = chromosome(chrom)
            rows = rows.sort_values(3)
            positions = rows[3].to_numpy()
            cms = rows[2].to_numpy(dtype=float)
            if (
                np.any(np.diff(positions) <= 0)
                or np.any(np.diff(cms) < 0)
                or np.any(~np.isfinite(cms))
            ):
                raise ValueError("invalid genetic map")
            if key in maps and (
                not np.array_equal(maps[key][0], positions)
                or not np.array_equal(maps[key][1], cms)
            ):
                raise ValueError("conflicting chromosome maps")
            maps[key] = (positions, cms)
    if not maps:
        raise ValueError("empty genetic map")
    return maps


def reference_fractions(reference):
    """Validate and normalize a profile without selecting measurement genes."""
    r = (
        pd.DataFrame({"gene": list(reference), "fraction": list(reference.values())})
        if isinstance(reference, Mapping)
        else table(reference)
    )
    r["gene"] = canonical_genes(r.gene)
    key = "fraction" if "fraction" in r else "expression"
    values = pd.to_numeric(r[key]).to_numpy(float)
    if np.any(~np.isfinite(values)) or np.any(values < 0) or values.sum() <= 0:
        raise ValueError("invalid reference profile")
    if key == "expression":
        values = values / values.sum()
    if values.sum() > 1 + 1e-8:
        raise ValueError("reference fractions sum above one")
    fractions = dict(zip(r.gene, values))
    return fractions


def unambiguous_gene_name_aliases(genes, *, keep_gene_ids=None) -> dict[str, str]:
    """Return ``{gene_id: gene_name}`` for genes with an unambiguous 1-to-1 symbol."""
    gene_table = read_gene_coordinates(genes)
    if "gene_name" not in gene_table.columns or gene_table.empty:
        return {}
    valid = gene_table.gene_name.notna() & gene_table.gene_name.astype(str).ne("")
    sub = gene_table.loc[valid, ["gene", "gene_name"]].drop_duplicates()
    if sub.empty:
        return {}
    name_counts = sub.groupby("gene_name")["gene"].nunique()
    id_counts = sub.groupby("gene")["gene_name"].nunique()
    uniq_names = set(name_counts[name_counts == 1].index)
    uniq_ids = set(id_counts[id_counts == 1].index)
    keep = set(keep_gene_ids) if keep_gene_ids is not None else None
    aliases: dict[str, str] = {}
    for row in sub.itertuples(index=False):
        gid, gname = str(row.gene), str(row.gene_name)
        if gid == gname:
            continue
        if gname in uniq_names and gid in uniq_ids and (keep is None or gid in keep):
            aliases[gid] = gname
    return aliases


def nonprimary_features(annotation, genome):
    """Excluded IDs and unique aliases, with exact IDs taking precedence."""
    off = ~annotation.chromosome.map(chromosome).isin(
        get_genome(genome).primary_chromosomes
    )
    excluded = set(annotation.gene[off])
    if excluded and "gene_name" in annotation:
        names = annotation.gene_name
        excluded.update(
            set(names[off & names.notna() & ~names.duplicated(False)])
            - set(annotation.gene)
            - {""}
        )
    return excluded


def primary_fractions(fractions, excluded):
    """Condition a whole-assay profile on the same exposure as primary genes."""
    removed = sum(fractions.get(g, 0.0) for g in sorted(excluded))
    if removed <= 0:
        return fractions
    if removed >= 1:
        raise ValueError("no reference mass on primary chromosomes")
    return {k: v / (1 - removed) for k, v in fractions.items() if k not in excluded}


def primary_alleles(frame, genome):
    chrom = next((c for c in ("chromosome", "CHROM", "chrom") if c in frame), None)
    if chrom is None:
        return frame
    return frame[
        frame[chrom].map(chromosome).isin(get_genome(genome).primary_chromosomes)
    ].copy()


def rename_columns_safe(
    df: pd.DataFrame, aliases: dict[str, str], *, context: str = "table"
) -> pd.DataFrame:
    """Rename column aliases onto canonical names, rejecting conflicting duplicates."""
    if df.columns.duplicated().any():
        dups = df.columns[df.columns.duplicated()].unique().tolist()
        raise ValueError(f"{context} contains duplicate columns: {dups!r}")
    by_target: dict[str, list[str]] = {}
    for alias, target in aliases.items():
        by_target.setdefault(target, []).append(alias)
    rename_map: dict[str, str] = {}
    cols = list(df.columns)
    for target, alias_list in by_target.items():
        candidates = {target, *alias_list}
        present = [c for c in cols if c in candidates]
        if len(present) > 1:
            raise ValueError(
                f"{context} contains conflicting alias columns {present!r} for "
                f"{target!r}; keep only one"
            )
        if len(present) == 1 and present[0] != target:
            rename_map[present[0]] = target
    return df.rename(columns=rename_map) if rename_map else df


def load_cells(
    matrix,
    lineage_barcodes,
    genes,
    *,
    reference=None,
    alleles=None,
    genetic_map=None,
    genome=None,
):
    counts, gene_ids, cell_ids = read_expression(matrix)
    labels = rename_columns_safe(
        table(lineage_barcodes),
        {"cell_barcode": "cell", "lineage_barcode": "barcode"},
        context="cell table",
    )
    if not {"cell", "barcode"}.issubset(labels):
        raise ValueError("cell table needs cell and barcode columns")
    if labels.cell.duplicated().any():
        raise ValueError("duplicate cell annotations")
    ix = pd.Index(cell_ids).get_indexer(labels.cell)
    if np.any(ix < 0):
        raise ValueError("annotated cells are missing from expression matrix")
    counts = counts[:, ix]
    libraries = (
        matrix.libraries[ix]
        if isinstance(matrix, ExpressionInput)
        else np.asarray(counts.sum(axis=0)).ravel()
    )
    gene_table = read_gene_coordinates(genes, genome=genome)
    gene_id_to_idx = {g: i for i, g in enumerate(gene_ids)}
    gene_table = gene_table.drop_duplicates(subset=["gene"]).reset_index(drop=True)

    unambiguous_names: set[str] = set()
    if "gene_name" in gene_table.columns:
        valid_name = gene_table.gene_name.notna() & gene_table.gene_name.astype(str).ne(
            ""
        )
        name_counts = gene_table.loc[valid_name].groupby("gene_name")["gene"].nunique()
        unambiguous_names = set(name_counts[name_counts == 1].index)

    # Match each feature individually: prefer exact gene_id, then fall back to
    # unambiguous gene_name -> gene_id for features not already matched by ID.
    matched_rows: list[int] = []
    matched_input_idx: list[int] = []
    claimed_genes: set[str] = set()
    claimed_input_indices: set[int] = set()
    n_direct = 0
    n_by_name = 0
    # Pass 1: exact gene_id matches
    for row_i, row in enumerate(gene_table.itertuples(index=False)):
        idx = gene_id_to_idx.get(row.gene)
        if idx is not None and idx not in claimed_input_indices:
            matched_rows.append(row_i)
            matched_input_idx.append(idx)
            claimed_genes.add(row.gene)
            claimed_input_indices.add(idx)
            n_direct += 1
    # Pass 2: unambiguous gene_name matches for genes not already matched by ID
    if unambiguous_names:
        for row_i, row in enumerate(gene_table.itertuples(index=False)):
            if row.gene in claimed_genes:
                continue
            gname = getattr(row, "gene_name", None)
            if gname in unambiguous_names:
                idx = gene_id_to_idx.get(gname)
                if idx is not None and idx not in claimed_input_indices:
                    matched_rows.append(row_i)
                    matched_input_idx.append(idx)
                    claimed_genes.add(row.gene)
                    claimed_input_indices.add(idx)
                    n_by_name += 1
    if n_by_name > 0:
        LOG.info(
            "Matched %d/%d input genes via unambiguous gene_name -> gene_id mapping "
            "(direct gene_id matches: %d)",
            n_by_name,
            len(gene_ids),
            n_direct,
        )
    excluded = nonprimary_features(gene_table, genome)
    libraries = nuclear_libraries(
        libraries, counts, [i for i, g in enumerate(gene_ids) if g in excluded]
    )
    gene_table = gene_table.iloc[matched_rows].copy()
    gene_table["_input_idx"] = np.asarray(matched_input_idx, dtype=np.int64)

    gene_table = gene_table[
        gene_table.chromosome.isin(get_genome(genome).primary_chromosomes)
    ].copy()
    fractions = {}
    if reference is not None:
        raw_fractions = primary_fractions(reference_fractions(reference), excluded)
        for row in gene_table.itertuples(index=False):
            val = raw_fractions.get(row.gene, 0.0)
            if val <= 0 and unambiguous_names:
                gname = getattr(row, "gene_name", None)
                if gname in unambiguous_names:
                    val = raw_fractions.get(gname, 0.0)
            if val > 0:
                fractions[row.gene] = float(val)
        gene_table = gene_table[
            gene_table.gene.map(lambda g: fractions.get(g, 0) > 0)
        ].copy()

    if gene_table.empty:
        raise ValueError("no shared annotated genes with usable reference")
    if len(gene_ids) >= 500 and len(gene_table) < min(1000, int(0.2 * len(gene_ids))):
        LOG.warning(
            "Low gene annotation overlap: matched only %d/%d input genes (%.1f%%); "
            "check whether expression gene IDs match the annotation GTF.",
            len(gene_table),
            len(gene_ids),
            100.0 * len(gene_table) / max(len(gene_ids), 1),
        )
    order = sorted(
        range(len(gene_table)),
        key=lambda i: (
            chromosome_key(gene_table.iloc[i].chromosome),
            gene_table.iloc[i].position,
            gene_table.iloc[i].gene,
        ),
    )
    gene_table = gene_table.iloc[order]
    counts = counts[gene_table["_input_idx"].to_numpy(dtype=np.int64)]
    gene_keys = list(zip(gene_table.chromosome, gene_table.position))
    snp_keys = []
    snp_meta = []
    at = None
    if alleles is not None:
        at = rename_columns_safe(
            table(alleles),
            {
                "CHROM": "chromosome",
                "chrom": "chromosome",
                "POS": "position",
                "cM": "genetic_cm",
            },
            context="allele table",
        )
        if not {"cell", "chromosome", "position"}.issubset(at):
            raise ValueError("alleles need cell/chromosome/position columns")
        at = primary_alleles(at[at.cell.isin(labels.cell)], genome)
        at["chromosome"] = at.chromosome.map(chromosome)
        pos_raw = pd.to_numeric(at.position, errors="raise").to_numpy(dtype=float)
        if (
            not np.isfinite(pos_raw).all()
            or np.any(pos_raw < 1)
            or np.any(pos_raw != np.floor(pos_raw))
        ):
            raise ValueError(
                "allele positions must be positive 1-based integer coordinates"
            )
        at["position"] = pos_raw.astype(np.int64)
        if at.duplicated(subset=["cell", "chromosome", "position"]).any():
            raise ValueError(
                "duplicate allele rows for the same (cell, chromosome, position)"
            )
        if not {"h1", "h2"}.issubset(at):
            if not {"AD", "DP", "GT"}.issubset(at):
                raise ValueError("alleles need h1/h2 counts or phased Numbat AD/DP/GT")
            gt_vals = at.GT.astype(str)
            bad_gt = sorted(set(gt_vals) - {"0|1", "1|0"})
            if bad_gt:
                sample = ", ".join(repr(g) for g in bad_gt[:5])
                raise ValueError(
                    f"allele table GT column contains non-phased-heterozygous genotypes "
                    f"({sample}); filter the Numbat allele table to phased heterozygous "
                    "SNPs (GT in {'0|1', '1|0'}) before passing --alleles"
                )
            ad = pd.to_numeric(at.AD, errors="raise").to_numpy(dtype=float)
            dp = pd.to_numeric(at.DP, errors="raise").to_numpy(dtype=float)
            if (
                not np.isfinite(ad).all()
                or not np.isfinite(dp).all()
                or np.any(ad < 0)
                or np.any(dp < ad)
                or np.any(ad != np.floor(ad))
                or np.any(dp != np.floor(dp))
            ):
                raise ValueError(
                    "allele AD/DP counts must be valid nonnegative integers with AD <= DP"
                )
            ad_i = ad.astype(np.int64)
            dp_i = dp.astype(np.int64)
            at["h1"] = np.where(at.GT == "1|0", ad_i, dp_i - ad_i)
            at["h2"] = dp_i - at["h1"]
        else:
            for col in ("h1", "h2"):
                vals = pd.to_numeric(at[col], errors="raise").to_numpy(dtype=float)
                if (
                    not np.isfinite(vals).all()
                    or np.any(vals < 0)
                    or np.any(vals != np.floor(vals))
                ):
                    raise ValueError(
                        f"allele {col} counts must be finite nonnegative integers"
                    )
                at[col] = vals.astype(np.int64)
        for column, default in (("het", 1.0),):
            if column not in at:
                at[column] = default
            het_vals = pd.to_numeric(at[column], errors="raise").to_numpy(dtype=float)
            if (
                not np.isfinite(het_vals).all()
                or np.any(het_vals < 0.0)
                or np.any(het_vals > 1.0)
            ):
                raise ValueError("allele het values must be finite numbers in [0, 1]")
            at[column] = het_vals
        maps = read_map(genetic_map, genome=genome) if genetic_map else None
        snp_codes = None
        so = None
        if len(at):
            snp_codes, unique_snps = pd.MultiIndex.from_arrays(
                [at["chromosome"].to_numpy(), at["position"].to_numpy()]
            ).factorize(sort=False)
            het_arr = at["het"].to_numpy(dtype=float)
            first_mask = ~pd.Series(snp_codes).duplicated(keep="first").to_numpy()
            first_het = het_arr[first_mask]
            if not np.all(het_arr == first_het[snp_codes]):
                raise ValueError("inconsistent SNP metadata across cells")

            snp_chroms = unique_snps.get_level_values(0).to_numpy()
            snp_pos = unique_snps.get_level_values(1).to_numpy(dtype=np.int64)
            if maps is not None:
                unique_chroms = list(dict.fromkeys(snp_chroms))
                for chrom in unique_chroms:
                    if chrom not in maps:
                        raise ValueError(f"missing map for {chrom}")
                cm_arr = np.empty(len(snp_pos), dtype=float)
                for chrom in unique_chroms:
                    m = snp_chroms == chrom
                    cm_arr[m] = np.interp(snp_pos[m], *maps[chrom])
            else:
                if "genetic_cm" not in at:
                    raise ValueError(
                        "supply a genetic map or consistent per-SNP genetic_cm values"
                    )
                cm_raw = pd.to_numeric(at["genetic_cm"], errors="coerce").to_numpy(
                    dtype=float
                )
                bad = np.flatnonzero(~np.isfinite(cm_raw))
                if len(bad):
                    idx = int(bad[0])
                    raise ValueError(
                        f"allele table has missing/non-numeric genetic_cm at "
                        f"{at['chromosome'].iloc[idx]}:{at['position'].iloc[idx]}; "
                        "pass --genetic-map or provide complete per-SNP genetic_cm values"
                    )
                first_cm = cm_raw[first_mask]
                if not np.all(cm_raw == first_cm[snp_codes]):
                    raise ValueError(
                        "supply a genetic map or consistent per-SNP genetic_cm values"
                    )
                cm_arr = first_cm
            snp_keys = list(zip(snp_chroms.tolist(), snp_pos.tolist()))
            snp_meta = list(
                zip(first_het.astype(float).tolist(), cm_arr.astype(float).tolist())
            )
    keys = sorted(set(gene_keys + snp_keys), key=lambda k: (chromosome_key(k[0]), k[1]))
    index = {k: i for i, k in enumerate(keys)}
    grid = Grid(tuple(k[0] for k in keys), [k[1] for k in keys], [k[1] for k in keys])
    so = sorted(range(len(snp_keys)), key=lambda i: index[snp_keys[i]])
    snp_keys = [snp_keys[i] for i in so]
    snp_meta = [snp_meta[i] for i in so]
    loci = Loci(
        [index[k] for k in snp_keys],
        [k[1] for k in snp_keys],
        [x[1] for x in snp_meta],
    )
    shape = (len(loci), len(labels))
    a = b = csc_matrix(shape, dtype=np.int64)
    if at is not None and len(at):
        inv_so = np.empty(len(so), dtype=np.int64)
        inv_so[so] = np.arange(len(so), dtype=np.int64)
        rows = inv_so[snp_codes]
        cols = pd.Index(labels.cell).get_indexer(at.cell)
        a = csc_matrix((at.h1.to_numpy(dtype=np.int64), (rows, cols)), shape=shape)
        b = csc_matrix((at.h2.to_numpy(dtype=np.int64), (rows, cols)), shape=shape)
    gene_starts = gene_ends = None
    if {"start", "end"}.issubset(gene_table):
        gs = pd.to_numeric(gene_table.start, errors="coerce").to_numpy(dtype=float)
        ge = pd.to_numeric(gene_table.end, errors="coerce").to_numpy(dtype=float)
        if (
            np.isfinite(gs).all()
            and np.isfinite(ge).all()
            and np.all(gs >= 1)
            and np.all(ge >= gs)
        ):
            gene_starts = gs.astype(np.int64)
            gene_ends = ge.astype(np.int64)
    return CellBundle(
        grid,
        loci,
        tuple(gene_table.gene),
        np.array([index[k] for k in gene_keys]),
        np.array([fractions.get(g, 0.0) for g in gene_table.gene]),
        tuple(labels.cell),
        tuple(labels.barcode),
        libraries,
        counts,
        a,
        b,
        np.array([x[0] for x in snp_meta]),
        gene_starts=gene_starts,
        gene_ends=gene_ends,
    )
