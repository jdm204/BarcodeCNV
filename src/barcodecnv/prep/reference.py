"""Normal expression mixture fitting, ported from BarcodeCNV.Expression.

Global fitting adapts Numbat's fit_ref_sse: squared log-ratio error with free
softmax logits, matched fitting-gene normalization and fixed-budget Adam updates.
The opt-in regional method uses SciPy BFGS with nuisance scales and a geometric median.
"""

import hashlib
import json
import logging
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax

from ..core.genome import DEFAULT_GENOME, canonical_genome_build, get_genome
from ..io.expression import ExpressionInput
from ..io.loading import canonical_genes, read_gene_coordinates

LOG = logging.getLogger(__name__)


PANEL_METADATA_COLUMNS = (
    "id",
    "study",
    "donor",
    "tissue",
    "cell_type",
    "cell_state",
    "capture",
    "platform",
    "processing",
    "n_cells",
)


@dataclass(frozen=True)
class ReferencePanel:
    id: str
    genome: str
    annotation: str
    genes: tuple[str, ...]
    profiles: tuple[str, ...]
    expression: np.ndarray
    metadata: pd.DataFrame
    provenance: dict

    def __post_init__(self):
        genes = tuple(canonical_genes(self.genes))
        if not all(str(x).strip() for x in (self.id, self.genome, self.annotation)):
            raise ValueError("panel identity, genome and annotation are required")
        if not genes or any(not g.strip() for g in genes):
            raise ValueError("empty panel gene IDs")
        if (
            not self.profiles
            or len(set(self.profiles)) != len(self.profiles)
            or any(not p.strip() for p in self.profiles)
        ):
            raise ValueError("profile IDs must be nonempty and unique")
        matrix = np.array(self.expression, dtype=float, copy=True)
        if matrix.shape != (len(genes), len(self.profiles)):
            raise ValueError("panel matrix axes disagree")
        if not np.isfinite(matrix).all() or (matrix < 0).any():
            raise ValueError("panel values must be finite and nonnegative")
        if not np.allclose(matrix.sum(axis=0), 1, atol=1e-8, rtol=1e-6):
            raise ValueError(
                "panel fractions must sum to one on their measured gene universe"
            )
        matrix.flags.writeable = False
        object.__setattr__(self, "genome", canonical_genome_build(self.genome))
        object.__setattr__(self, "genes", genes)
        object.__setattr__(self, "expression", matrix)
        object.__setattr__(
            self, "metadata", _normalize_panel_metadata(self.metadata, self.profiles)
        )

    def save(self, out, *, compression="gzip") -> Path:
        """Write this panel in schema-1 HDF5/TSV/TOML format with SHA-256 manifest."""
        return write_panel(out, self, compression=compression)


def collapse_panel_paralogs(
    panel: ReferencePanel, clusters: Mapping[str, object]
) -> ReferencePanel:
    """Sum reference panel rows across collapsed tandem-paralog clusters.

    Matches the row aggregation performed by ``collapse_paralogs()`` on a
    prepared expression bundle so fitting a panel against collapsed counts
    never compares summed multi-gene counts to single-gene panel fractions.
    """
    if not clusters:
        return panel
    lookup = {g: i for i, g in enumerate(panel.genes)}
    n_genes, n_profiles = panel.expression.shape
    keep_mask = np.ones(n_genes, dtype=bool)
    expr = np.array(panel.expression, dtype=float, copy=True)
    extra_genes: list[str] = []
    extra_rows: list[np.ndarray] = []

    for raw_rep, raw_members in clusters.items():
        rep = canonical_genes([str(raw_rep)])[0]
        members = list(dict.fromkeys(canonical_genes([str(m) for m in raw_members])))
        present = [m for m in members if m in lookup]
        if not present:
            continue
        summed = np.zeros(n_profiles, dtype=float)
        for m in present:
            idx = lookup[m]
            summed += panel.expression[idx]
            if m != rep:
                keep_mask[idx] = False
        if rep in lookup:
            expr[lookup[rep]] = summed
        else:
            extra_genes.append(rep)
            extra_rows.append(summed)

    kept_idx = np.flatnonzero(keep_mask)
    if len(kept_idx) == n_genes and not extra_genes:
        return panel
    new_genes = tuple(panel.genes[i] for i in kept_idx) + tuple(extra_genes)
    if extra_rows:
        new_expr = np.vstack([expr[kept_idx], np.stack(extra_rows, axis=0)])
    else:
        new_expr = expr[kept_idx]
    return ReferencePanel(
        id=panel.id,
        genome=panel.genome,
        annotation=panel.annotation,
        genes=new_genes,
        profiles=panel.profiles,
        expression=new_expr,
        metadata=panel.metadata.copy(),
        provenance={**panel.provenance, "paralog_clusters_collapsed": len(clusters)},
    )


def read_panel(directory):
    """Read the existing Julia schema-1 HDF5/TSV/TOML panel, checking hashes."""
    directory = Path(directory).resolve()
    manifest = tomllib.loads((directory / "dataset.toml").read_text())
    if manifest.get("complete") is not True or manifest.get("version") != 1:
        raise ValueError("incomplete or unsupported panel dataset")
    files = manifest.get("files", {})
    if not {"expression.h5", "profiles.tsv", "panel.toml"} <= files.keys():
        raise ValueError("panel integrity manifest omits required members")
    for name, digest in files.items():
        path = (directory / name).resolve()
        if (
            Path(name).is_absolute()
            or ".." in Path(name).parts
            or not path.is_relative_to(directory)
        ):
            raise ValueError("invalid panel dataset member")
        with path.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                raise ValueError(f"panel checksum mismatch: {name}")
    spec = tomllib.loads((directory / "panel.toml").read_text())
    if spec["schema_version"] != 1 or spec["units"] != "fraction":
        raise ValueError("unsupported expression panel schema or units")
    metadata = pd.read_csv(
        directory / "profiles.tsv", sep="\t", dtype=str, keep_default_na=False
    )
    fields = {
        "id",
        "study",
        "donor",
        "tissue",
        "cell_type",
        "cell_state",
        "capture",
        "platform",
        "processing",
        "n_cells",
    }
    if set(metadata.columns) != fields:
        raise ValueError("incomplete expression profile metadata")
    sizes = metadata.n_cells[metadata.n_cells != ""]
    if len(sizes) and (
        (pd.to_numeric(sizes) <= 0).any() or (pd.to_numeric(sizes) % 1 != 0).any()
    ):
        raise ValueError("known profile cell counts must be positive integers")
    with h5py.File(directory / "expression.h5") as f:
        profiles = tuple(f["profile_ids"].asstr()[:])
        if profiles != tuple(metadata.id):
            raise ValueError("profile metadata differs from matrix column order")
        genes = tuple(f["gene_ids"].asstr()[:])
        gene_symbols = tuple(f["gene_symbols"].asstr()[:])
        if len(gene_symbols) != len(genes):
            raise ValueError("gene labels and IDs differ")
        # HDF5.jl reverses dimensions on disk; do not guess orientation from shape
        # (square panels would silently pass an incorrect heuristic).
        matrix = f["expression"][:].T
    provenance = dict(
        source=str(directory),
        files=files,
        source_provenance=spec.get("provenance", {}),
        gene_symbols=list(gene_symbols),
    )
    return ReferencePanel(
        spec["id"],
        spec["genome"],
        spec["annotation"],
        genes,
        profiles,
        matrix,
        metadata,
        provenance,
    )


_BARE_TOML_KEY = re.compile(r"^[A-Za-z0-9_-]+$")


def _toml_key(name: str) -> str:
    s = str(name)
    return s if _BARE_TOML_KEY.match(s) else json.dumps(s)


def _toml_scalar(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return None
        return repr(float(value))
    if isinstance(value, (str, Path)):
        return json.dumps(str(value))
    if isinstance(value, (list, tuple)):
        items = []
        for item in value:
            formatted = _toml_scalar(item)
            if formatted is None:
                return None
            items.append(formatted)
        return "[" + ", ".join(items) + "]"
    return json.dumps(str(value))


def _dump_toml_table(
    data: Mapping,
    lines: list[str],
    prefix: tuple[str, ...] = (),
    *,
    emit_header: bool = True,
):
    scalars = []
    subtables = []
    array_tables = []
    for key, val in data.items():
        if val is None:
            continue
        if isinstance(val, Mapping):
            subtables.append((str(key), val))
        elif (
            isinstance(val, (list, tuple))
            and len(val) > 0
            and all(isinstance(v, Mapping) for v in val)
        ):
            array_tables.append((str(key), val))
        else:
            rendered = _toml_scalar(val)
            if rendered is not None:
                scalars.append((str(key), rendered))
    if prefix and emit_header:
        lines.append("[" + ".".join(_toml_key(k) for k in prefix) + "]")
    for k, v in scalars:
        lines.append(f"{_toml_key(k)} = {v}")
    for k, sub in subtables:
        if lines and lines[-1] != "":
            lines.append("")
        _dump_toml_table(sub, lines, (*prefix, k))
    for k, arr in array_tables:
        item_prefix = (*prefix, k)
        header = "[[" + ".".join(_toml_key(p) for p in item_prefix) + "]]"
        for item in arr:
            if lines and lines[-1] != "":
                lines.append("")
            lines.append(header)
            _dump_toml_table(item, lines, item_prefix, emit_header=False)


def _dump_toml(data: Mapping) -> str:
    lines: list[str] = []
    _dump_toml_table(data, lines)
    return "\n".join(lines) + "\n"


def _normalize_panel_metadata(
    metadata: pd.DataFrame, profiles: tuple[str, ...]
) -> pd.DataFrame:
    if metadata is None or len(metadata) == 0:
        df = pd.DataFrame({"id": list(profiles)})
    else:
        df = metadata.copy()
        if "id" not in df.columns:
            if len(df) != len(profiles):
                raise ValueError("panel metadata without 'id' must match profile count")
            df["id"] = list(profiles)
        else:
            df["id"] = df["id"].astype(str)
            if set(df["id"]) != set(profiles) or len(df) != len(profiles):
                raise ValueError("panel metadata IDs must match panel profiles")
            df = df.set_index("id").loc[list(profiles)].reset_index()

    out = pd.DataFrame(index=range(len(profiles)))
    for col in PANEL_METADATA_COLUMNS:
        if col not in df.columns:
            out[col] = ""
            continue
        if col == "n_cells":
            vals = []
            for v in df[col]:
                if pd.isna(v) or str(v).strip() == "":
                    vals.append("")
                else:
                    num = float(v)
                    if not np.isfinite(num) or num <= 0 or num % 1 != 0:
                        raise ValueError(
                            "known profile cell counts must be positive integers"
                        )
                    vals.append(str(int(round(num))))
            out[col] = vals
        else:
            out[col] = ["" if pd.isna(v) else str(v) for v in df[col]]
    return out


def write_panel(directory, panel: ReferencePanel, *, compression="gzip") -> Path:
    """Write a ReferencePanel in schema-1 HDF5/TSV/TOML format with SHA-256 manifest."""
    if not isinstance(panel, ReferencePanel):
        raise TypeError("panel must be a ReferencePanel")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)

    metadata = _normalize_panel_metadata(panel.metadata, panel.profiles)
    metadata.to_csv(directory / "profiles.tsv", sep="\t", index=False)

    raw_syms = (
        panel.provenance.get("gene_symbols")
        if isinstance(panel.provenance, Mapping)
        else None
    )
    if raw_syms is not None and len(raw_syms) == len(panel.genes):
        gene_symbols = [str(s) for s in raw_syms]
    else:
        gene_symbols = list(panel.genes)

    with h5py.File(directory / "expression.h5", "w") as handle:
        ds_kwargs = {"dtype": np.float64}
        if compression == "gzip":
            ds_kwargs.update(compression="gzip", compression_opts=4)
        elif compression:
            ds_kwargs["compression"] = compression
        handle.create_dataset("expression", data=panel.expression.T, **ds_kwargs)
        str_dtype = h5py.string_dtype()
        handle.create_dataset("gene_ids", data=list(panel.genes), dtype=str_dtype)
        handle.create_dataset("gene_symbols", data=gene_symbols, dtype=str_dtype)
        handle.create_dataset("profile_ids", data=list(panel.profiles), dtype=str_dtype)

    prov_clean = {}
    if isinstance(panel.provenance, Mapping):
        is_reloaded = "files" in panel.provenance
        for k, v in panel.provenance.items():
            if k in ("gene_symbols", "files") or (is_reloaded and k == "source"):
                continue
            prov_clean[str(k)] = v
    panel_spec = {
        "schema_version": 1,
        "units": "fraction",
        "id": panel.id,
        "genome": panel.genome,
        "annotation": panel.annotation,
    }
    if prov_clean:
        panel_spec["provenance"] = prov_clean
    (directory / "panel.toml").write_text(_dump_toml(panel_spec))

    file_hashes = {}
    for name in ("expression.h5", "panel.toml", "profiles.tsv"):
        with (directory / name).open("rb") as fh:
            file_hashes[name] = hashlib.file_digest(fh, "sha256").hexdigest()
    manifest = {"complete": True, "version": 1, "files": file_hashes}
    (directory / "dataset.toml").write_text(_dump_toml(manifest))
    return directory


def _global_loss_gradient(matrix, log_observed, weights):
    """Matched-normalization log error and its gradient in softmax logits."""
    fitted = matrix @ weights
    if np.any(fitted <= 0):
        raise ValueError("nonpositive mixture prediction on fitting genes")
    total = fitted.sum()
    residual = np.log(fitted / total) - log_observed
    gradient_weights = (2 / len(residual)) * (
        matrix.T @ (residual / fitted) - matrix.sum(axis=0) * (residual.sum() / total)
    )
    gradient = weights * (gradient_weights - weights @ gradient_weights)
    return float(np.mean(residual**2)), gradient


def global_weights(matrix, observed, *, max_iter=2000):
    """Fit mixture shape on selected genes using Optimisers.jl's Adam settings.

    Normalize the mixture, not individual columns: weights retain their meaning
    on the full panel universe when fitting-gene coverage differs by profile.
    """
    logits = np.zeros(matrix.shape[1])
    first = logits.copy()
    second = logits.copy()
    log_observed = np.log(observed)
    beta1_power, beta2_power = 0.9, 0.999
    for _ in range(max_iter):
        weights = softmax(logits)
        _, gradient = _global_loss_gradient(matrix, log_observed, weights)
        first = 0.9 * first + 0.1 * gradient
        second = 0.999 * second + (1 - 0.999) * gradient**2
        logits -= (
            0.05
            * (first / (1 - beta1_power))
            / (np.sqrt(second / (1 - beta2_power)) + 1e-8)
        )
        beta1_power *= 0.9
        beta2_power *= 0.999
    return softmax(logits)


def _pln_loss_gradient(
    matrix,
    log_observed_floored,
    weights,
    log_offset,
    *,
    floor=2e-6,
    inlier_var=0.25,
    outlier_var=6.25,
    outlier_prob=0.05,
):
    """Floored two-component Gaussian-mixture NLL and gradients in logits and log_offset."""
    fitted = matrix @ weights
    exp_offset = float(np.exp(log_offset))
    fc = fitted + floor * exp_offset
    if np.any(fc <= 0):
        raise ValueError("nonpositive floored mixture prediction on fitting genes")
    residual = np.log(fc) - log_offset - log_observed_floored
    log_c_in = np.log(1.0 - outlier_prob) - 0.5 * np.log(2.0 * np.pi * inlier_var)
    log_c_out = np.log(outlier_prob) - 0.5 * np.log(2.0 * np.pi * outlier_var)
    l_in = log_c_in - 0.5 * (residual**2) / inlier_var
    l_out = log_c_out - 0.5 * (residual**2) / outlier_var
    m_max = np.maximum(l_in, l_out)
    e_in = np.exp(l_in - m_max)
    e_out = np.exp(l_out - m_max)
    denom = e_in + e_out
    p_in = e_in / denom
    nll = -float(np.mean(m_max + np.log(denom)))
    psi = residual * (p_in / inlier_var + (1.0 - p_in) / outlier_var)
    grad_weights = (matrix.T @ (psi / fc)) / len(residual)
    grad_logits = weights * (grad_weights - weights @ grad_weights)
    grad_offset = -float(np.mean(psi * (fitted / fc)))
    return nll, grad_logits, grad_offset


def pln_weights(
    matrix,
    observed,
    *,
    max_iter=2000,
    floor=2e-6,
    inlier_var=0.25,
    outlier_var=6.25,
    outlier_prob=0.05,
):
    """Fit mixture weights and scale offset under a PLN outlier-mixture objective."""
    observed = np.asarray(observed, dtype=float)
    log_observed_floored = np.log(observed + floor)
    k = matrix.shape[1]
    w0 = np.full(k, 1.0 / k, dtype=float)
    f0 = matrix @ w0
    pos = (f0 > 0) & (observed > 0)
    if np.any(pos):
        mu = float(np.median(np.log(f0[pos] / observed[pos])))
    else:
        mu = float(
            np.log(max(float(f0.sum()), 1e-12) / max(float(observed.sum()), 1e-12))
        )
    mu = float(np.clip(mu, -20.0, 20.0))

    if k == 1:
        w1 = np.ones(1, dtype=float)
        m, v = 0.0, 0.0
        b1p, b2p = 0.9, 0.999
        for _ in range(min(int(max_iter), 200)):
            _, _, g_mu = _pln_loss_gradient(
                matrix,
                log_observed_floored,
                w1,
                mu,
                floor=floor,
                inlier_var=inlier_var,
                outlier_var=outlier_var,
                outlier_prob=outlier_prob,
            )
            m = 0.9 * m + 0.1 * g_mu
            v = 0.999 * v + 0.001 * (g_mu**2)
            mu -= 0.05 * (m / (1.0 - b1p)) / (np.sqrt(v / (1.0 - b2p)) + 1e-8)
            mu = float(np.clip(mu, -20.0, 20.0))
            b1p *= 0.9
            b2p *= 0.999
        return w1, mu

    theta = np.r_[np.zeros(k, dtype=float), mu]
    first = np.zeros_like(theta)
    second = np.zeros_like(theta)
    b1p, b2p = 0.9, 0.999
    for _ in range(max_iter):
        weights = softmax(theta[:-1])
        _, g_logits, g_mu = _pln_loss_gradient(
            matrix,
            log_observed_floored,
            weights,
            float(theta[-1]),
            floor=floor,
            inlier_var=inlier_var,
            outlier_var=outlier_var,
            outlier_prob=outlier_prob,
        )
        grad = np.r_[g_logits, g_mu]
        first = 0.9 * first + 0.1 * grad
        second = 0.999 * second + 0.001 * (grad**2)
        theta -= 0.05 * (first / (1.0 - b1p)) / (np.sqrt(second / (1.0 - b2p)) + 1e-8)
        theta[-1] = float(np.clip(theta[-1], -20.0, 20.0))
        b1p *= 0.9
        b2p *= 0.999
    return softmax(theta[:-1]), float(theta[-1])


def fit_mixture(matrix, observed, *, max_iter=2000):
    k = matrix.shape[1]
    log_y = np.log(observed)

    def objective(x):
        weights = softmax(np.r_[x[: k - 1], 0.0])
        fitted = matrix @ weights
        residual = np.log(fitted) - log_y + x[-1]
        gradient_weights = matrix.T @ (residual / fitted) / len(observed)
        gradient = (weights * (gradient_weights - weights @ gradient_weights))[: k - 1]
        return 0.5 * np.mean(residual**2), np.r_[gradient, residual.mean()]

    initial = np.zeros(k)
    initial[-1] = np.mean(log_y - np.log(matrix @ np.full(k, 1 / k)))
    result = minimize(
        objective,
        initial,
        method="BFGS",
        jac=True,
        options={"gtol": 1e-7, "maxiter": max_iter},
    )
    converged = bool(result.success and np.max(np.abs(result.jac)) <= 1e-7)
    return softmax(np.r_[result.x[: k - 1], 0.0]), converged


def consensus(votes):
    center = votes.mean(axis=1)
    for _ in range(1000):
        weights = 1 / np.maximum(np.linalg.norm(votes - center[:, None], axis=0), 1e-6)
        following = votes @ weights / weights.sum()
        if np.linalg.norm(following - center) < 1e-8:
            return following
        center = following
    return center


def contiguous_bins(chromosomes, width, offset=0):
    if width < 2 or not 0 <= offset < width:
        raise ValueError("invalid regional bin width or offset")
    bins = []
    tail = min(25, width)
    chromosomes = np.asarray(chromosomes)
    for chrom in dict.fromkeys(chromosomes):
        indices = np.flatnonzero(chromosomes == chrom)
        starts = sorted(
            set([0, *range(offset if offset else width, len(indices), width)])
        )
        local = [
            indices[start:end]
            for start, end in zip(starts, starts[1:] + [len(indices)])
        ]
        if len(local) > 1 and len(local[0]) < tail:
            local[1] = np.r_[local[0], local[1]]
            local.pop(0)
        if len(local) > 1 and len(local[-1]) < tail:
            local[-2] = np.r_[local[-2], local[-1]]
            local.pop()
        bins.extend(local)
    return bins


def regional_weights(matrix, observed, chromosomes, *, bin_genes=200, max_iter=2000):
    if bin_genes < 2:
        raise ValueError("regional bin_genes must be at least two")
    if matrix.shape[1] == 1:
        return np.ones(1), dict(informative_bins=[0, 0], failed_bins=0)
    results = []
    informative = []
    failures = 0
    for offset in (0, bin_genes // 2):
        votes = []
        for indices in contiguous_bins(chromosomes, bin_genes, offset):
            selected = indices[observed[indices] > 0]
            if len(selected) < 2:
                continue
            shapes = np.log(matrix[selected])
            shapes -= shapes.mean(axis=0)
            if np.max(np.abs(shapes - shapes[:, [0]])) <= 1e-8:
                continue
            weights, converged = fit_mixture(
                matrix[selected], observed[selected], max_iter=max_iter
            )
            failures += not converged
            votes.append(weights)
        if not votes:
            raise ValueError(
                "regional reference mixture is unidentified: no informative bins in a boundary layout"
            )
        informative.append(len(votes))
        results.append(consensus(np.array(votes).T))
    if failures:
        raise RuntimeError(
            f"regional reference fitting did not converge in {failures} bins; increase --reference-iterations"
        )
    return np.mean(results, axis=0), dict(
        informative_bins=informative, failed_bins=failures
    )


@dataclass(frozen=True)
class PanelSummary:
    """Compact panel metadata retained in prepared.h5 without the full expression matrix."""

    id: str
    genome: str
    annotation: str
    profiles: tuple[str, ...]
    metadata: pd.DataFrame
    provenance: dict


@dataclass(frozen=True)
class FittedReference:
    panel: ReferencePanel | PanelSummary
    profile: dict
    weights: dict
    audit: dict

    def save(self, out) -> Path:
        """Export profile, mixture weights and audit to a new directory."""
        write_fit(out, self)
        return Path(out)


def fit_reference(
    panel,
    gene_ids,
    counts,
    genes,
    *,
    genome,
    method="pln",
    min_cpm=2.0,
    max_iter=2000,
    bin_genes=200,
):
    if canonical_genome_build(genome) != canonical_genome_build(panel.genome):
        raise ValueError(
            f"assay genome {genome} differs from panel genome {panel.genome}"
        )
    if method not in ("pln", "global", "regional_consensus"):
        raise ValueError("unknown reference fitting method")
    if not np.isfinite(min_cpm) or min_cpm < 0 or max_iter < 1 or bin_genes < 1:
        raise ValueError("invalid reference fitting settings")
    ids = canonical_genes(gene_ids)
    pooled = np.asarray(counts, dtype=float)
    if (
        pooled.shape != (len(ids),)
        or not np.isfinite(pooled).all()
        or np.any(pooled < 0)
    ):
        raise ValueError(
            "reference fitting needs one nonnegative finite pooled count per assay gene"
        )
    annotation = genes.set_index("gene")
    if not annotation.index.is_unique:
        raise ValueError("duplicate normalized annotation gene IDs")
    unambiguous_name_to_id: dict[str, str] = {}
    if "gene_name" in genes.columns:
        valid_name = genes["gene_name"].notna() & genes["gene_name"].astype(str).ne("")
        sub = genes.loc[valid_name, ["gene", "gene_name"]]
        counts_by_name = sub.groupby("gene_name")["gene"].nunique()
        unique_names = set(counts_by_name[counts_by_name == 1].index)
        if unique_names:
            for g_id, g_name in sub.itertuples(index=False):
                if g_name in unique_names:
                    unambiguous_name_to_id[str(g_name)] = str(g_id)
    lookup = {g: i for i, g in enumerate(panel.genes)}
    resolved_ids = list(ids)
    claimed_panel_ids = {g for g in ids if g in lookup}
    n_mapped_by_name = 0
    if unambiguous_name_to_id:
        for i, gene in enumerate(ids):
            if gene in lookup:
                continue
            mapped = unambiguous_name_to_id.get(gene)
            if (
                mapped is not None
                and mapped in lookup
                and mapped not in claimed_panel_ids
            ):
                resolved_ids[i] = mapped
                claimed_panel_ids.add(mapped)
                n_mapped_by_name += 1
        if n_mapped_by_name > 0:
            LOG.info(
                "Reference fitting: matched %d assay gene symbols to panel Ensembl IDs "
                "via unambiguous gene_name mapping",
                n_mapped_by_name,
            )
    overlap = [g for g in resolved_ids if g in lookup]
    absent = [ids[i] for i, g in enumerate(resolved_ids) if g not in lookup]
    obs_total = float(pooled.sum())
    selected = []
    rows = []
    for i, gene in enumerate(resolved_ids):
        if gene not in lookup:
            continue
        if method == "regional_consensus" and gene not in annotation.index:
            raise ValueError(f"assay/reference gene absent from annotation: {gene}")
        j = lookup[gene]
        if method == "pln":
            if panel.expression[j].max() <= 0:
                continue
            obs_cpm = (pooled[i] / obs_total * 1e6) if obs_total > 0 else 0.0
            if panel.expression[j].max() * 1e6 <= min_cpm and obs_cpm <= min_cpm:
                continue
        elif panel.expression[j].mean() * 1e6 <= min_cpm or (
            method == "global" and pooled[i] == 0
        ):
            continue
        selected.append(i)
        rows.append(j)
    if len(selected) < 2:
        raise ValueError("fewer than two expressed genes overlap assay and reference")
    observed_sub = pooled[selected]
    if observed_sub.sum() <= 0:
        raise ValueError("no observed expression overlaps the reference")
    matrix = panel.expression[rows]
    details = {}
    if method == "pln":
        fit_umi_total = float(observed_sub.sum())
        if fit_umi_total < 10_000:
            LOG.warning(
                "PLN reference fitting received shallow pooled depth on fitting genes "
                "(%.0f UMIs < 10,000; %.0f total pooled UMIs); "
                "sampling zeros on low-expression genes can bias weights—consider higher "
                "pooling or --reference-method global.",
                fit_umi_total,
                obs_total,
            )
        observed_full = observed_sub / obs_total
        floor = 2e-6
        weights, log_offset = pln_weights(
            matrix, observed_full, max_iter=max_iter, floor=floor
        )
        nll, grad_logits, grad_offset = _pln_loss_gradient(
            matrix,
            np.log(observed_full + floor),
            weights,
            log_offset,
            floor=floor,
        )
        floored_residuals = (
            np.log(matrix @ weights + floor * np.exp(log_offset))
            - log_offset
            - np.log(observed_full + floor)
        )
        centered_residuals = floored_residuals - floored_residuals.mean()
        positive = (observed_sub > 0) & ((matrix @ weights) > 0)
        if np.any(positive):
            obs_pos = observed_sub[positive] / observed_sub[positive].sum()
            loss, _ = _global_loss_gradient(matrix[positive], np.log(obs_pos), weights)
        else:
            loss = 0.0
        details["termination"] = "fixed_iteration_budget; not a convergence guarantee"
        details["objective"] = "pln_outlier_mixture_with_floored_log_offset"
        details["pooled_umi_total"] = float(obs_total)
        details["fitting_umi_total"] = fit_umi_total
        details["pln_nll"] = float(nll)
        details["floored_msle"] = float(np.mean(centered_residuals**2))
        details["median_abs_log_error"] = float(np.median(np.abs(floored_residuals)))
        details["mad_log_error"] = float(
            np.median(np.abs(floored_residuals - np.median(floored_residuals)))
        )
        details["log_offset"] = float(log_offset)
        details["logit_gradient_max_abs"] = float(np.max(np.abs(grad_logits)))
        details["offset_gradient_abs"] = float(abs(grad_offset))
        details["mean_squared_log_error"] = float(loss)
        gene_count = int(np.count_nonzero(positive))
    elif method == "global":
        observed = observed_sub / observed_sub.sum()
        floored_matrix = np.maximum(matrix, 1e-12)
        weights = global_weights(floored_matrix, observed, max_iter=max_iter)
        details["termination"] = "fixed_iteration_budget; not a convergence guarantee"
        loss, gradient = _global_loss_gradient(
            floored_matrix, np.log(observed), weights
        )
        details["mean_squared_log_error"] = loss
        details["logit_gradient_max_abs"] = float(np.max(np.abs(gradient)))
        details["objective"] = (
            "mean_squared_log_error_after_normalizing_observed_and_mixture_on_fitting_genes"
        )
        gene_count = int(np.count_nonzero(observed))
    else:
        observed = observed_sub / observed_sub.sum()
        chosen = annotation.loc[[resolved_ids[i] for i in selected]]
        positions = chosen.start if "start" in chosen else chosen.position
        # Match Julia's lexicographic chromosome, gene-start, ID ordering.
        order = sorted(
            range(len(chosen)),
            key=lambda i: (
                chosen.chromosome.iloc[i],
                int(positions.iloc[i]),
                chosen.index[i],
            ),
        )
        weights, details = regional_weights(
            np.maximum(matrix[order], 1e-12),
            observed[order],
            chosen.chromosome.iloc[order],
            bin_genes=bin_genes,
            max_iter=max_iter,
        )
        # Report the same global diagnostic for regional fits, without changing
        # their objective. As for global fitting, exclude unobserved genes and
        # normalize both profiles on the genes contributing to the error.
        positive = observed > 0
        loss, _ = _global_loss_gradient(
            np.maximum(matrix[positive], 1e-12), np.log(observed[positive]), weights
        )
        details["mean_squared_log_error"] = loss
        gene_count = int(np.count_nonzero(observed))
    details["mean_squared_log_error_gene_count"] = gene_count
    if method == "pln":
        LOG.info(
            "Reference fitting error: %.4f (floored mean squared natural-log error "
            "across %d genes; median |log error| %.4f; %.0f fitting-gene UMIs).",
            details["floored_msle"],
            len(selected),
            details["median_abs_log_error"],
            details["fitting_umi_total"],
        )
    else:
        comparison = "above" if loss > 1 else "below" if loss < 1 else "equal to"
        if loss > 2:
            interpretation = "Severe mismatch (above the provisional cutoff of 2)."
        elif loss > 1:
            interpretation = "Reference mismatch regime."
        else:
            interpretation = "This does not guarantee a well-matched reference."
        LOG.info(
            "Reference fitting error: %.4f (mean squared natural-log error; "
            "%s the provisional cutoff of 1). %s",
            loss,
            comparison,
            interpretation,
        )
    audit = dict(
        method=method,
        min_cpm=min_cpm,
        max_iter=max_iter,
        bin_genes=bin_genes,
        genome=genome,
        fitting_gene_ids=[resolved_ids[i] for i in selected],
        overlap_gene_ids=overlap,
        absent_gene_ids=absent,
        panel_id=panel.id,
        panel_annotation=panel.annotation,
        panel_provenance=panel.provenance,
        normalization=(
            "observed and predicted mixture aligned with floored log-offset on fitting genes; output retains full measured universe"
            if method == "pln"
            else "observed and predicted mixture normalized on fitting genes; output retains full measured universe"
            if method == "global"
            else "observed normalized on fitting genes; regional nuisance scales; output retains full measured universe"
        ),
        **details,
    )
    return FittedReference(
        panel,
        dict(zip(panel.genes, panel.expression @ weights)),
        dict(zip(panel.profiles, weights)),
        audit,
    )


def fit_from_expression(expression, genes, panel, **options):
    """Fit selected expression counts; paths are accepted only as resource adapters."""
    if not isinstance(expression, ExpressionInput):
        raise TypeError("expression must be an ExpressionInput")
    panel = panel if isinstance(panel, ReferencePanel) else read_panel(panel)
    pooled = np.asarray(expression.counts.astype(np.float64).sum(axis=1)).ravel()
    coordinates = read_gene_coordinates(
        genes, genome=options.get("genome") or panel.genome
    )
    fitted = fit_reference(panel, expression.genes, pooled, coordinates, **options)
    inputs = dict(
        matrix=expression.provenance(),
        selected_cells=len(expression.cells),
        cells_sha256=hashlib.sha256(
            expression.cell_table().to_csv(index=False).encode()
        ).hexdigest(),
        genes_sha256=hashlib.sha256(
            coordinates.to_csv(index=False).encode()
        ).hexdigest(),
        pooled_counts_sha256=hashlib.sha256(pooled.astype("<f8").tobytes()).hexdigest(),
    )
    return replace(fitted, audit={**fitted.audit, "assay_inputs": inputs})


def resolve_reference(
    expression,
    genes,
    *,
    reference=None,
    reference_panel=None,
    config=None,
    genome=DEFAULT_GENOME,
    reference_method="pln",
    reference_min_cpm=2.0,
    reference_iterations=2000,
    reference_bin_genes=200,
):
    """Return a profile and optional fit; shared by preparation and BAM processing."""
    from .resources import resolve_expression_panel

    if reference is not None and reference_panel is not None:
        raise ValueError("use either reference or reference_panel, not both")
    if isinstance(reference, FittedReference):
        if canonical_genome_build(reference.panel.genome) != canonical_genome_build(
            genome
        ):
            raise ValueError("fitted reference build differs from genome")
        return reference.profile, reference
    if reference_panel is None:
        return reference, None
    panel = (
        reference_panel
        if isinstance(reference_panel, ReferencePanel)
        else resolve_expression_panel(reference_panel, config, genome=genome)
    )
    fitted = fit_from_expression(
        expression,
        genes,
        panel,
        genome=genome,
        method=reference_method,
        min_cpm=reference_min_cpm,
        max_iter=reference_iterations,
        bin_genes=reference_bin_genes,
    )
    return fitted.profile, fitted


def write_fit(directory, fitted):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(
        dict(gene=list(fitted.profile), fraction=list(fitted.profile.values()))
    ).to_csv(directory / "reference.tsv", sep="\t", index=False)
    metadata = fitted.panel.metadata.copy()
    metadata["weight"] = [fitted.weights[p] for p in metadata.id]
    metadata.to_csv(directory / "weights.tsv", sep="\t", index=False)
    audit = dict(fitted.audit)
    for name in ("fitting_gene_ids", "overlap_gene_ids", "absent_gene_ids"):
        values = audit.pop(name)
        (directory / f"{name}.txt").write_text("".join(g + "\n" for g in values))
        audit[name + "_count"] = len(values)
    (directory / "fit.json").write_text(
        json.dumps(audit, indent=2, allow_nan=False, default=str) + "\n"
    )


def _reference_arg(value):
    return "self" if value == "self" else Path(value)


def add_reference_arguments(command, *, required=False, panel_only=False, genome=True):
    group = command.add_mutually_exclusive_group(required=required)
    if not panel_only:
        group.add_argument(
            "--reference",
            type=_reference_arg,
            help="pre-fitted gene/fraction profile, or 'self' for a barcode-balanced cohort self-reference",
        )
    group.add_argument(
        "--reference-panel",
        type=Path,
        help="expression panel directory or installed panel name (e.g. b-cells-v2, lung-epithelium-v1, immune-v1); fit to selected cells",
    )
    if genome:
        command.add_argument(
            "--genome",
            default=DEFAULT_GENOME,
            help=f"assay genome; must equal panel genome (default: {DEFAULT_GENOME})",
        )
    command.add_argument(
        "--reference-method",
        choices=["pln", "global", "regional_consensus"],
        default="pln",
    )
    command.add_argument("--reference-min-cpm", type=float, default=2.0)
    command.add_argument(
        "--reference-iterations",
        type=int,
        default=2000,
        help="global Adam update budget / regional BFGS limit",
    )
    command.add_argument("--reference-bin-genes", type=int, default=200)


def cohort_self_reference(
    source, *, pseudocount: float = 0.05, sex_info=None, genome=None
) -> dict[str, float]:
    """Build a barcode-balanced cohort self-reference gene fraction profile.

    Pools UMI counts and library sizes per barcode, computes regularized gene
    expression fractions ``(Y_{b,g} + pseudocount) / (L_b + pseudocount * G)``,
    averages equally across active barcodes (so no single dominant clone owns
    the baseline), and zeros unobserved cohort genes while preserving whole-assay
    library scale (capping total fraction at 1).

    When donor sex indicates ``chrY`` presence (``XY``), genes on ``chrY`` and
    associated PAR regions are anchored to their corresponding Y-intact barcode
    subset (per :meth:`GenomeSpec.sex_reference_arm`) so majority loss of Y is
    not inverted into a false gain.
    """
    from ..io.bundle import CellBundle
    from .evidence import PreparedEvidence
    from .sex_chromosomes import infer_donor_sex, resolve_sex_info

    if isinstance(source, PreparedEvidence):
        bundle = source.bundle
        resolved_genome = source.genome if genome is None else genome
        if sex_info is None:
            sex_info = resolve_sex_info(source)
    elif isinstance(source, CellBundle):
        bundle = source
        resolved_genome = DEFAULT_GENOME if genome is None else genome
        if sex_info is None:
            sex_info = infer_donor_sex(bundle, genome=resolved_genome)
    else:
        raise TypeError("cohort_self_reference requires PreparedEvidence or CellBundle")
    spec = get_genome(resolved_genome)
    if (
        isinstance(pseudocount, (bool, np.bool_))
        or not isinstance(pseudocount, (int, float, np.integer, np.floating))
        or not np.isfinite(pseudocount)
        or pseudocount < 0
    ):
        raise ValueError("pseudocount must be a finite nonnegative real number")

    gene_ids = list(bundle.gene_ids)
    n_genes = len(gene_ids)
    if n_genes == 0:
        raise ValueError("cohort_self_reference requires at least one gene")

    expr = bundle.expression
    b_labels = np.asarray(bundle.barcode_labels)
    uniq_bcs = list(bundle.barcodes)
    bc_to_idx = {bc: i for i, bc in enumerate(uniq_bcs)}
    cell_bc = np.array([bc_to_idx[bc] for bc in b_labels], dtype=np.int64)
    libs = np.asarray(bundle.libraries, dtype=np.float64)

    yp_intact = set(sex_info.yp_intact_barcodes) if sex_info.y_present else set()
    yq_intact = set(sex_info.yq_intact_barcodes) if sex_info.y_present else set()
    track_yp = bool(yp_intact)
    track_yq = bool(yq_intact)

    bc_frac_sum = np.zeros(n_genes, dtype=np.float64)
    yp_frac_sum = np.zeros(n_genes, dtype=np.float64) if track_yp else None
    yq_frac_sum = np.zeros(n_genes, dtype=np.float64) if track_yq else None
    n_active = 0
    n_yp = 0
    n_yq = 0
    for bi, bc in enumerate(uniq_bcs):
        cols = np.flatnonzero(cell_bc == bi)
        if not len(cols):
            continue
        lib_b = float(libs[cols].sum())
        if lib_b <= 0:
            continue
        cnt_b = np.asarray(expr[:, cols].sum(axis=1), dtype=np.float64).ravel()
        frac_b = (cnt_b + float(pseudocount)) / (lib_b + float(pseudocount) * n_genes)
        bc_frac_sum += frac_b
        n_active += 1
        if track_yp and bc in yp_intact:
            yp_frac_sum += frac_b
            n_yp += 1
        if track_yq and bc in yq_intact:
            yq_frac_sum += frac_b
            n_yq += 1
    if n_active == 0:
        raise ValueError("cohort_self_reference requires at least one active barcode")

    total_cnt = np.asarray(expr.sum(axis=1), dtype=np.float64).ravel()
    profile_arr = np.where(total_cnt > 0, bc_frac_sum / n_active, 0.0)

    if n_yp > 0 or n_yq > 0:
        chroms = np.asarray(bundle.grid.chrom)[bundle.gene_markers]
        starts, ends = bundle.gene_spans(dtype=np.float64)
        arms = [
            spec.sex_reference_arm(c, s, e) for c, s, e in zip(chroms, starts, ends)
        ]
        if n_yp > 0:
            yp_mask = np.array([arm == "yp" for arm in arms], dtype=bool)
            if np.any(yp_mask):
                profile_arr[yp_mask] = np.where(
                    total_cnt[yp_mask] > 0,
                    yp_frac_sum[yp_mask] / n_yp,
                    0.0,
                )
        if n_yq > 0:
            yq_mask = np.array([arm == "yq" for arm in arms], dtype=bool)
            if np.any(yq_mask):
                profile_arr[yq_mask] = np.where(
                    total_cnt[yq_mask] > 0,
                    yq_frac_sum[yq_mask] / n_yq,
                    0.0,
                )

    total_frac = float(profile_arr.sum())
    if total_frac <= 0:
        raise ValueError("cohort_self_reference found no positive gene counts")
    if total_frac > 1.0:
        profile_arr /= total_frac
    return {g: float(v) for g, v in zip(gene_ids, profile_arr) if v > 0}
