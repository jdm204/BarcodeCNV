"""Layer 1: Nuisance-marginalised segment log-likelihoods for clone grouping.

Builds ``(Q_mu, B, R, S)`` segment log-likelihood tensors by marginalizing:
- Gene-level CN-independent allelic imbalance (exact 2x2 log-semiring transfer
  matrices over locus-unit gene islands),
- Per-barcode nuclear RNA baseline centering,
- Per-barcode heavy-tailed Student-t (or Gaussian) regional RNA drift,
- Bounded cohort-shared segment reference offsets,
- Optional automatic cohort self-reference fallback under severe external
  reference mismatch.
"""

import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit, logsumexp
from scipy.stats import betabinom

from ..calling.depth import poilog_logpmf
from ..calling.depth_controls import DepthOptions
from ..calling.joint import JointWorkspace
from ..calling.model import allele_terms, nb_logpmf
from ..calling.phase_paths import compress_phase
from ..calling.region_states import _state_configuration_groups
from ..io.evidence import cohort_self_reference, with_self_reference
from ..io.loading import chromosome as normalize_chromosome
from ..io.loading import read_gene_coordinates

LOG = logging.getLogger("barcodecnv")

# ---------------------------------------------------------------------------
# Quadrature rules (fixed, exact positive weights)
# ---------------------------------------------------------------------------


def _ase_quadrature(n_nodes):
    """Beta(0.5, 0.5) quadrature on (0, 1) via p = sin^2(theta)."""
    nodes, weights = leggauss(n_nodes)
    theta = (nodes + 1.0) * (np.pi / 4.0)
    p = np.clip(np.sin(theta) ** 2, 1e-4, 1.0 - 1e-4)
    return p, np.log(weights / 2.0)


def _reference_quadrature(sd, bound, n_nodes):
    """Quadrature for cohort reference offset mu_ref ~ N(0, sd^2) on [-bound, bound]."""
    if sd <= 0 or n_nodes <= 1:
        return np.array([0.0]), np.array([0.0])
    if bound is not None:
        t, w = leggauss(n_nodes)
        mu = float(bound) * t
        log_w = np.log(w) - 0.5 * (mu / float(sd)) ** 2
        log_w -= logsumexp(log_w)
        return mu, log_w
    x_mu, w_mu = hermgauss(n_nodes)
    return np.sqrt(2.0) * float(sd) * x_mu, np.log(w_mu / np.sqrt(np.pi))


def _drift_quadrature(sd, df, bound, n_nodes):
    """Quadrature for per-barcode segment RNA drift (Student-t or Gaussian).

    For Student-t(df, scale=sd) truncated to [-bound, bound], substitutes
    ``delta = sd * sqrt(df) * tan(theta)`` so the transformed density is
    proportional to ``cos(theta)^(df - 1)``, integrated smoothly by
    Gauss-Legendre quadrature across both core and heavy tails.
    """
    if sd <= 0 or n_nodes <= 1:
        return np.array([0.0]), np.array([0.0])
    if df is not None:
        c = float(sd) * np.sqrt(float(df))
        theta_max = np.arctan(float(bound) / c)
        t, w = leggauss(n_nodes)
        theta = theta_max * t
        delta = c * np.tan(theta)
        log_w = np.log(w) + (float(df) - 1.0) * np.log(np.cos(theta))
        log_w -= logsumexp(log_w)
        return delta, log_w
    x_d, w_d = hermgauss(n_nodes)
    return np.sqrt(2.0) * float(sd) * x_d, np.log(w_d / np.sqrt(np.pi))


def _quad_2state(n=6):
    nodes, weights = leggauss(n)
    return (nodes + 1.0) / 2.0, np.log(weights / 2.0)


def _quad_3state():
    """9-point positive Duffy-transform quadrature on the 2-simplex for Dirichlet(1,1,1)."""
    nu, wu = leggauss(3)
    nv, wv = leggauss(3)
    u = (nu + 1.0) / 2.0
    v = (nv + 1.0) / 2.0
    pts, wts = [], []
    for i in range(len(u)):
        for j in range(len(v)):
            pts.append((1.0 - u[i], u[i] * (1.0 - v[j]), u[i] * v[j]))
            wts.append(2.0 * u[i] * (wu[i] / 2.0) * (wv[j] / 2.0))
    pts = np.asarray(pts, dtype=np.float64)
    wts = np.asarray(wts, dtype=np.float64)
    wts /= wts.sum()
    return pts, np.log(wts)


_P2, _LW2 = _quad_2state(6)
_P3, _LW3 = _quad_3state()


# ---------------------------------------------------------------------------
# Locus-unit gene islands
# ---------------------------------------------------------------------------


def _load_gene_islands(genes, *, require_spans=False):
    if genes is None:
        return None
    if isinstance(genes, pd.DataFrame):
        table = genes.copy()
    else:
        path = Path(genes).resolve()
        if not path.is_file():
            if require_spans:
                raise FileNotFoundError(f"gene annotation file not found: {genes}")
            return None
        table = read_gene_coordinates(path)
    if "chromosome" not in table:
        if require_spans:
            raise ValueError("gene annotation must contain a chromosome column")
        return None
    start_col = "gene_start" if "gene_start" in table else "start"
    end_col = "gene_end" if "gene_end" in table else "end"
    if start_col not in table or end_col not in table:
        if require_spans:
            raise ValueError(
                "gene annotation must contain start/end coordinate columns"
            )
        return None
    table = table[["chromosome", start_col, end_col]].copy()
    table["chromosome"] = table["chromosome"].map(normalize_chromosome)
    islands = {}
    for chrom, grp in table.groupby("chromosome"):
        starts, ends = [], []
        for a, z in (
            grp[[start_col, end_col]]
            .drop_duplicates()
            .sort_values(start_col)
            .itertuples(index=False, name=None)
        ):
            a, z = int(a), int(z)
            if ends and a <= ends[-1]:
                ends[-1] = max(ends[-1], z)
            else:
                starts.append(a)
                ends.append(z)
        islands[chrom] = (
            np.asarray(starts, dtype=np.int64),
            np.asarray(ends, dtype=np.int64),
        )
    return islands or None


def _bundle_gene_islands(bundle):
    """Build merged per-chromosome gene intervals directly from bundle gene spans."""
    if bundle.gene_starts is None or bundle.gene_ends is None:
        return None
    chroms = [normalize_chromosome(bundle.grid.chrom[i]) for i in bundle.gene_markers]
    table = pd.DataFrame(
        {
            "chromosome": chroms,
            "start": bundle.gene_starts,
            "end": bundle.gene_ends,
        }
    )
    return _load_gene_islands(table)


def _provenance_genes_path(calls):
    prov = getattr(getattr(calls, "prepared", None), "provenance", None)
    if not isinstance(prov, dict):
        return None
    for source in (prov, prov.get("counts")):
        if not isinstance(source, dict):
            continue
        entry = (source.get("inputs") or {}).get("genes")
        if isinstance(entry, dict) and entry.get("path"):
            path = Path(entry["path"]).resolve()
            if path.is_file():
                return path
    return None


def _locus_unit_spans(positions, chrom, islands, *, flank_bp: int = 0):
    if islands is None or chrom not in islands or not len(islands[chrom][0]):
        return np.arange(len(positions), dtype=np.int64), np.arange(
            1, len(positions) + 1, dtype=np.int64
        )
    starts, ends = islands[chrom]
    idx = np.searchsorted(starts, positions, side="right") - 1
    inside = (idx >= 0) & (positions <= ends[np.maximum(idx, 0)])
    unit = 2 * idx + (~inside)
    flank = max(0, int(flank_bp))
    if flank > 0 and np.any(~inside):
        out = np.flatnonzero(~inside)
        pos_out = positions[out]
        left_idx = idx[out]
        right_idx = left_idx + 1
        d_left = np.where(
            left_idx >= 0,
            pos_out - ends[np.maximum(left_idx, 0)],
            np.iinfo(np.int64).max,
        )
        d_right = np.where(
            right_idx < len(starts),
            starts[np.minimum(right_idx, len(starts) - 1)] - pos_out,
            np.iinfo(np.int64).max,
        )
        attach_left = (d_left <= flank) & (d_left <= d_right)
        attach_right = (d_right <= flank) & (d_right < d_left)
        unit[out[attach_left]] = 2 * left_idx[attach_left]
        unit[out[attach_right]] = 2 * right_idx[attach_right]
    bounds = np.r_[0, np.flatnonzero(np.diff(unit)) + 1, len(positions)]
    return bounds[:-1].astype(np.int64), bounds[1:].astype(np.int64)


# ---------------------------------------------------------------------------
# Layer 1: Exact locus-unit ASE marginalization + RNA drift & ref offset
# ---------------------------------------------------------------------------


@njit(cache=True)
def _unit_transfer(emissions, phase):
    """Exact 2x2 log-semiring transfer matrix across a locus unit."""
    n, k, _ = emissions.shape
    mat = np.full((k, 2, 2), -np.inf)
    for s in range(k):
        mat[s, 0, 0] = 0.0
        mat[s, 1, 1] = 0.0
    for i in range(n):
        p00, p01 = phase[i, 0, 0], phase[i, 0, 1]
        p10, p11 = phase[i, 1, 0], phase[i, 1, 1]
        for s in range(k):
            e0, e1 = emissions[i, s, 0], emissions[i, s, 1]
            for a in range(2):
                u, v = mat[s, a, 0], mat[s, a, 1]
                mat[s, a, 0] = np.logaddexp(u + p00, v + p10) + e0
                mat[s, a, 1] = np.logaddexp(u + p01, v + p11) + e1
    return mat


@njit(cache=True)
def _robust_allele_segment(
    allele_em, ase_em, ase_log_w, phase, phase_init, u_starts, u_ends, eps_af
):
    """Exact marginalization over all 2^L locus-unit ASE outlier subsets with phase continuity."""
    b_count, _, k_count, _ = allele_em.shape
    q_count = len(ase_log_w)
    u_count = len(u_starts)
    out = np.empty((b_count, k_count))
    use_out = eps_af > 0.0
    log_in = np.log1p(-eps_af) if use_out else 0.0
    log_out = np.log(eps_af) if use_out else -np.inf

    bridges = np.empty((u_count, 2, 2))
    for u in range(u_count):
        lo, hi = u_starts[u], u_ends[u]
        bmat = np.full((2, 2), -np.inf)
        bmat[0, 0] = 0.0
        bmat[1, 1] = 0.0
        for i in range(lo, hi):
            p00, p01 = phase[i, 0, 0], phase[i, 0, 1]
            p10, p11 = phase[i, 1, 0], phase[i, 1, 1]
            for a in range(2):
                x0, x1 = bmat[a, 0], bmat[a, 1]
                bmat[a, 0] = np.logaddexp(x0 + p00, x1 + p10)
                bmat[a, 1] = np.logaddexp(x0 + p01, x1 + p11)
        bridges[u] = bmat

    for b in range(b_count):
        fwd = np.empty((k_count, 2))
        for s in range(k_count):
            fwd[s, 0] = phase_init[0]
            fwd[s, 1] = phase_init[1]
        for u in range(u_count):
            lo, hi = u_starts[u], u_ends[u]
            has_obs = False
            for i in range(lo, hi):
                for s in range(k_count):
                    if allele_em[b, i, s, 0] != 0.0 or allele_em[b, i, s, 1] != 0.0:
                        has_obs = True
                        break
                if has_obs:
                    break
            bmat = bridges[u]
            if not has_obs:
                for s in range(k_count):
                    f0, f1 = fwd[s, 0], fwd[s, 1]
                    fwd[s, 0] = np.logaddexp(f0 + bmat[0, 0], f1 + bmat[1, 0])
                    fwd[s, 1] = np.logaddexp(f0 + bmat[0, 1], f1 + bmat[1, 1])
                continue

            in_mat = _unit_transfer(allele_em[b, lo:hi], phase[lo:hi])
            if use_out:
                c_vals = np.empty(q_count)
                for q in range(q_count):
                    m00, m01 = 0.0, -np.inf
                    m10, m11 = -np.inf, 0.0
                    for i in range(lo, hi):
                        if i == lo:
                            p00, p01, p10, p11 = 0.0, -np.inf, -np.inf, 0.0
                        else:
                            p00, p01 = phase[i, 0, 0], phase[i, 0, 1]
                            p10, p11 = phase[i, 1, 0], phase[i, 1, 1]
                        e0, e1 = ase_em[b, i, q, 0], ase_em[b, i, q, 1]
                        n00 = np.logaddexp(m00 + p00, m01 + p10) + e0
                        n01 = np.logaddexp(m00 + p01, m01 + p11) + e1
                        n10 = np.logaddexp(m10 + p00, m11 + p10) + e0
                        n11 = np.logaddexp(m10 + p01, m11 + p11) + e1
                        m00, m01, m10, m11 = n00, n01, n10, n11
                    t0 = np.logaddexp(m00, m01)
                    t1 = np.logaddexp(m10, m11)
                    c_vals[q] = ase_log_w[q] + np.logaddexp(t0, t1) - np.log(2.0)
                mx = np.max(c_vals)
                c_out = mx + np.log(np.sum(np.exp(c_vals - mx)))
                for s in range(k_count):
                    f0, f1 = fwd[s, 0], fwd[s, 1]
                    t00 = np.logaddexp(
                        log_in + in_mat[s, 0, 0], log_out + c_out + bmat[0, 0]
                    )
                    t01 = np.logaddexp(
                        log_in + in_mat[s, 0, 1], log_out + c_out + bmat[0, 1]
                    )
                    t10 = np.logaddexp(
                        log_in + in_mat[s, 1, 0], log_out + c_out + bmat[1, 0]
                    )
                    t11 = np.logaddexp(
                        log_in + in_mat[s, 1, 1], log_out + c_out + bmat[1, 1]
                    )
                    fwd[s, 0] = np.logaddexp(f0 + t00, f1 + t10)
                    fwd[s, 1] = np.logaddexp(f0 + t01, f1 + t11)
            else:
                for s in range(k_count):
                    f0, f1 = fwd[s, 0], fwd[s, 1]
                    fwd[s, 0] = np.logaddexp(f0 + in_mat[s, 0, 0], f1 + in_mat[s, 1, 0])
                    fwd[s, 1] = np.logaddexp(f0 + in_mat[s, 0, 1], f1 + in_mat[s, 1, 1])
        for s in range(k_count):
            out[b, s] = np.logaddexp(fwd[s, 0], fwd[s, 1])
    return out


@njit(cache=True)
def _robust_allele_segment_loio(
    allele_em, ase_em, ase_log_w, phase, phase_init, u_starts, u_ends, eps_af
):
    """Exact O(B * U * K) full + leave-one-island-out allele log-likelihoods."""
    b_count, _, k_count, _ = allele_em.shape
    q_count = len(ase_log_w)
    u_count = len(u_starts)
    out = np.empty((b_count, k_count))
    loio = np.empty((b_count, u_count, k_count))
    use_out = eps_af > 0.0
    log_in = np.log1p(-eps_af) if use_out else 0.0
    log_out = np.log(eps_af) if use_out else -np.inf

    bridges = np.empty((u_count, 2, 2))
    for u in range(u_count):
        lo, hi = u_starts[u], u_ends[u]
        bmat = np.full((2, 2), -np.inf)
        bmat[0, 0] = 0.0
        bmat[1, 1] = 0.0
        for i in range(lo, hi):
            p00, p01 = phase[i, 0, 0], phase[i, 0, 1]
            p10, p11 = phase[i, 1, 0], phase[i, 1, 1]
            for a in range(2):
                x0, x1 = bmat[a, 0], bmat[a, 1]
                bmat[a, 0] = np.logaddexp(x0 + p00, x1 + p10)
                bmat[a, 1] = np.logaddexp(x0 + p01, x1 + p11)
        bridges[u] = bmat

    prefix = np.empty((u_count, k_count, 2))
    mats = np.empty((u_count, k_count, 2, 2))
    bwd = np.empty((k_count, 2))

    for b in range(b_count):
        fwd = np.empty((k_count, 2))
        for s in range(k_count):
            fwd[s, 0] = phase_init[0]
            fwd[s, 1] = phase_init[1]
        for u in range(u_count):
            for s in range(k_count):
                prefix[u, s, 0] = fwd[s, 0]
                prefix[u, s, 1] = fwd[s, 1]
            lo, hi = u_starts[u], u_ends[u]
            has_obs = False
            for i in range(lo, hi):
                for s in range(k_count):
                    if allele_em[b, i, s, 0] != 0.0 or allele_em[b, i, s, 1] != 0.0:
                        has_obs = True
                        break
                if has_obs:
                    break
            bmat = bridges[u]
            if not has_obs:
                for s in range(k_count):
                    mats[u, s, 0, 0] = bmat[0, 0]
                    mats[u, s, 0, 1] = bmat[0, 1]
                    mats[u, s, 1, 0] = bmat[1, 0]
                    mats[u, s, 1, 1] = bmat[1, 1]
                    f0, f1 = fwd[s, 0], fwd[s, 1]
                    fwd[s, 0] = np.logaddexp(f0 + bmat[0, 0], f1 + bmat[1, 0])
                    fwd[s, 1] = np.logaddexp(f0 + bmat[0, 1], f1 + bmat[1, 1])
                continue

            in_mat = _unit_transfer(allele_em[b, lo:hi], phase[lo:hi])
            if use_out:
                c_vals = np.empty(q_count)
                for q in range(q_count):
                    m00, m01 = 0.0, -np.inf
                    m10, m11 = -np.inf, 0.0
                    for i in range(lo, hi):
                        if i == lo:
                            p00, p01, p10, p11 = 0.0, -np.inf, -np.inf, 0.0
                        else:
                            p00, p01 = phase[i, 0, 0], phase[i, 0, 1]
                            p10, p11 = phase[i, 1, 0], phase[i, 1, 1]
                        e0, e1 = ase_em[b, i, q, 0], ase_em[b, i, q, 1]
                        n00 = np.logaddexp(m00 + p00, m01 + p10) + e0
                        n01 = np.logaddexp(m00 + p01, m01 + p11) + e1
                        n10 = np.logaddexp(m10 + p00, m11 + p10) + e0
                        n11 = np.logaddexp(m10 + p01, m11 + p11) + e1
                        m00, m01, m10, m11 = n00, n01, n10, n11
                    t0 = np.logaddexp(m00, m01)
                    t1 = np.logaddexp(m10, m11)
                    c_vals[q] = ase_log_w[q] + np.logaddexp(t0, t1) - np.log(2.0)
                mx = np.max(c_vals)
                c_out = mx + np.log(np.sum(np.exp(c_vals - mx)))
                for s in range(k_count):
                    f0, f1 = fwd[s, 0], fwd[s, 1]
                    t00 = np.logaddexp(
                        log_in + in_mat[s, 0, 0], log_out + c_out + bmat[0, 0]
                    )
                    t01 = np.logaddexp(
                        log_in + in_mat[s, 0, 1], log_out + c_out + bmat[0, 1]
                    )
                    t10 = np.logaddexp(
                        log_in + in_mat[s, 1, 0], log_out + c_out + bmat[1, 0]
                    )
                    t11 = np.logaddexp(
                        log_in + in_mat[s, 1, 1], log_out + c_out + bmat[1, 1]
                    )
                    mats[u, s, 0, 0] = t00
                    mats[u, s, 0, 1] = t01
                    mats[u, s, 1, 0] = t10
                    mats[u, s, 1, 1] = t11
                    fwd[s, 0] = np.logaddexp(f0 + t00, f1 + t10)
                    fwd[s, 1] = np.logaddexp(f0 + t01, f1 + t11)
            else:
                for s in range(k_count):
                    f0, f1 = fwd[s, 0], fwd[s, 1]
                    t00, t01 = in_mat[s, 0, 0], in_mat[s, 0, 1]
                    t10, t11 = in_mat[s, 1, 0], in_mat[s, 1, 1]
                    mats[u, s, 0, 0] = t00
                    mats[u, s, 0, 1] = t01
                    mats[u, s, 1, 0] = t10
                    mats[u, s, 1, 1] = t11
                    fwd[s, 0] = np.logaddexp(f0 + t00, f1 + t10)
                    fwd[s, 1] = np.logaddexp(f0 + t01, f1 + t11)

        for s in range(k_count):
            out[b, s] = np.logaddexp(fwd[s, 0], fwd[s, 1])
            bwd[s, 0] = 0.0
            bwd[s, 1] = 0.0

        for u in range(u_count - 1, -1, -1):
            bmat = bridges[u]
            for s in range(k_count):
                p0, p1 = prefix[u, s, 0], prefix[u, s, 1]
                q0 = np.logaddexp(p0 + bmat[0, 0], p1 + bmat[1, 0])
                q1 = np.logaddexp(p0 + bmat[0, 1], p1 + bmat[1, 1])
                loio[b, u, s] = np.logaddexp(q0 + bwd[s, 0], q1 + bwd[s, 1])
                bw0, bw1 = bwd[s, 0], bwd[s, 1]
                bwd[s, 0] = np.logaddexp(mats[u, s, 0, 0] + bw0, mats[u, s, 0, 1] + bw1)
                bwd[s, 1] = np.logaddexp(mats[u, s, 1, 0] + bw0, mats[u, s, 1, 1] + bw1)
    return out, loio


def _build_ase_terms(alleles, p_grid, concentration, allele_logit_bias):
    frac = np.clip(expit(logit(p_grid) + allele_logit_bias), 1e-6, 1.0 - 1e-6)
    aa = frac * concentration
    bb = (1.0 - frac) * concentration
    tot = alleles.h1 + alleles.h2
    terms = np.empty((len(tot), len(p_grid), 2), dtype=np.float64)
    terms[:, :, 0] = alleles.het[:, None] * betabinom.logpmf(
        alleles.h1[:, None], tot[:, None], aa, bb
    )
    terms[:, :, 1] = alleles.het[:, None] * betabinom.logpmf(
        alleles.h2[:, None], tot[:, None], aa, bb
    )
    return terms


DEFAULT_STAGE1_OUTLIER_PROBABILITY = 0.30
DEFAULT_LAYER1_OUTLIER_PROBABILITY = 0.05


def _depth_options_from_calls(calls, threads):
    meta = calls.metadata.get("depth_options", {})
    layer1_p_out = calls.metadata.get("layer1_depth_outlier_probability")
    if layer1_p_out is None:
        layer1_p_out = meta.get(
            "outlier_probability",
            calls.metadata.get(
                "depth_outlier_probability", DEFAULT_LAYER1_OUTLIER_PROBABILITY
            ),
        )
    return DepthOptions(
        outlier_probability=float(layer1_p_out),
        outlier_log_sd=meta.get(
            "outlier_log_sd",
            calls.metadata.get("depth_outlier_log_sd", 3.0),
        ),
        likelihood_threads=threads,
    )


def _is_self_referenced_prepared(prepared) -> bool:
    prov = getattr(prepared, "provenance", None)
    if not isinstance(prov, dict):
        return False
    for source in (prov, prov.get("counts")):
        if not isinstance(source, dict):
            continue
        ref = source.get("reference")
        if isinstance(ref, dict) and (
            ref.get("kind") == "cohort_self_reference"
            or ref.get("source") == "cohort_self_reference"
        ):
            return True
    return False


def _estimate_reference_alpha(
    bundle, model, profile, *, depth_opts, center_offset: bool = False
) -> float:
    """Fast 1D MLE of per-gene depth dispersion alpha under a reference profile."""
    if profile is None:
        ref_bundle = bundle
    else:
        values = [profile.get(g, 0.0) for g in bundle.gene_ids]
        ref_bundle = replace(bundle, reference_fractions=values)
    g = ref_bundle.prepared().genes
    keep = (g.expected > 0) & (g.weight > 0)
    if not np.any(keep):
        return 0.08
    cnt = g.count[keep]
    exp = g.expected[keep]
    wt = g.weight[keep]
    if len(cnt) > 40_000:
        step = len(cnt) // 40_000
        cnt, exp, wt = cnt[::step], exp[::step], wt[::step]

    if center_offset:
        pos = cnt > 0
        if np.any(pos):
            log_ratio = np.log(cnt[pos] / exp[pos])
            mu_hat = float(np.clip(np.median(log_ratio), -2.0, 2.0))
            exp = exp * float(np.exp(mu_hat))

    p_out = depth_opts.outlier_probability
    out_ll = (
        poilog_logpmf(
            cnt, exp, depth_opts.outlier_log_sd, threads=depth_opts.likelihood_threads
        )
        if p_out > 0
        else None
    )

    def nll(log_sigma: float) -> float:
        sigma = float(np.exp(log_sigma))
        if model.depth_family == "pln":
            ll = poilog_logpmf(cnt, exp, sigma, threads=depth_opts.likelihood_threads)
        else:
            ll = nb_logpmf(cnt, exp, float(np.expm1(sigma * sigma)))
        if p_out > 0:
            ll = np.logaddexp(np.log1p(-p_out) + ll, np.log(p_out) + out_ll)
        return -float(np.dot(wt, ll))

    opt = minimize_scalar(
        nll,
        bounds=(float(np.log(0.05)), float(np.log(1.8))),
        method="bounded",
        options={"xatol": 1e-2, "maxiter": 16},
    )
    sigma_hat = float(np.exp(opt.x))
    return float(np.expm1(sigma_hat * sigma_hat))


def _estimate_self_reference_alpha(bundle, model, self_profile, *, depth_opts) -> float:
    """Fast 1D MLE of per-gene depth dispersion alpha under a cohort self-reference."""
    return _estimate_reference_alpha(bundle, model, self_profile, depth_opts=depth_opts)


def resolve_inference_reference(
    prepared,
    model,
    *,
    depth_outlier_probability: float | None,
    joint_depth_calibration: str,
    likelihood_threads: int,
    grouping_options,
):
    """Resolve reference, Stage-1/Layer-1 outlier rates, calibration mode, and alpha floor.

    Runs identically for counts-only and dual evidence before Stage-1 boundary
    calling so that:
    1. Cohort self-references lock calibration to ``noise_only`` (preventing
       CN-offset aliasing such as 2N->4N at ``mu = -log(2)``) and apply the
       Stage-1 ``self_reference_min_alpha`` floor.
    2. External references whose gene-level dispersion exceeds the cohort
       self-reference by at least ``mismatch_alpha_ratio`` (and exceeds
       ``mismatch_alpha_threshold``) fall back to cohort self-reference before
       Stage 1 for both counts and dual evidence.
    3. When ``depth_outlier_probability`` is ``None`` (auto), Stage-1 boundary
       search uses ``0.50`` to cap single-gene DE leverage below the breakpoint
       penalty, while Layer-1 segment evidence uses ``0.05`` alongside its
       segment-level Student-t RNA drift and gene-island ASE marginalisation.

    Returns ``(resolved_prepared, stage1_depth_opts, calibration_mode, stage1_min_alpha, ref_diag)``.
    """
    from ..prep.sex_chromosomes import (
        anchor_external_chry_reference,
        resolve_sex_info,
    )

    sex_info = resolve_sex_info(prepared)
    bundle = prepared.bundle
    b_count = len(bundle.barcodes)
    cal_self = (
        "noise_only" if joint_depth_calibration == "auto" else joint_depth_calibration
    )
    cal_ext = (
        "offset_and_noise"
        if joint_depth_calibration == "auto"
        else joint_depth_calibration
    )
    p_stage1_self = (
        DEFAULT_STAGE1_OUTLIER_PROBABILITY
        if depth_outlier_probability is None
        else float(depth_outlier_probability)
    )
    p_check = (
        DEFAULT_LAYER1_OUTLIER_PROBABILITY
        if depth_outlier_probability is None
        else float(depth_outlier_probability)
    )
    stage1_self_opts = DepthOptions(
        p_stage1_self, likelihood_threads=likelihood_threads
    )
    stage1_ext_opts = DepthOptions(p_check, likelihood_threads=likelihood_threads)
    check_opts = stage1_ext_opts
    self_floor = float(grouping_options.self_reference_min_alpha)

    mode = grouping_options.reference_mode
    is_self_input = _is_self_referenced_prepared(prepared)
    has_ext_ref = (not is_self_input) and float(bundle.reference_fractions.sum()) > 0

    def _finish_external(prep, diag):
        if sex_info.y_present:
            prep, patched = anchor_external_chry_reference(prep, sex_info)
            if patched and isinstance(diag, dict):
                diag = {**diag, "external_chry_anchored": True}
        return prep, stage1_ext_opts, cal_ext, 0.0, diag

    if mode == "external":
        if not has_ext_ref:
            raise ValueError(
                "reference_mode='external' requires an external expression reference, "
                "but the prepared input has no external reference or uses a cohort "
                "self-reference. Pass reference=... to infer() (or --reference / "
                "--reference-panel during preprocess/run), or use "
                "reference_mode='auto' or 'self'."
            )
        return _finish_external(
            prepared,
            dict(
                reference_mode_used="external",
                external_alpha=None,
                self_reference_alpha=None,
                reference_mismatch_detected=False,
            ),
        )

    if is_self_input:
        return (
            prepared,
            stage1_self_opts,
            cal_self,
            self_floor,
            dict(
                reference_mode_used="self_input",
                external_alpha=None,
                self_reference_alpha=None,
                reference_mismatch_detected=False,
            ),
        )

    if mode == "self":
        self_prep = with_self_reference(prepared, sex_info=sex_info)
        return (
            self_prep,
            stage1_self_opts,
            cal_self,
            self_floor,
            dict(
                reference_mode_used="self",
                external_alpha=None,
                self_reference_alpha=None,
                reference_mismatch_detected=False,
            ),
        )

    # mode == "auto"
    if not has_ext_ref:
        self_prep = with_self_reference(prepared, sex_info=sex_info)
        return (
            self_prep,
            stage1_self_opts,
            cal_self,
            self_floor,
            dict(
                reference_mode_used="self_fallback",
                external_alpha=None,
                self_reference_alpha=None,
                reference_mismatch_detected=True,
            ),
        )

    if b_count < 3:
        return _finish_external(
            prepared,
            dict(
                reference_mode_used="external",
                external_alpha=None,
                self_reference_alpha=None,
                reference_mismatch_detected=False,
            ),
        )

    # mode == "auto" with an external reference present: unified dispersion check
    alpha_ext = _estimate_reference_alpha(
        bundle, model, None, depth_opts=check_opts, center_offset=True
    )
    if alpha_ext <= grouping_options.mismatch_alpha_threshold:
        return _finish_external(
            prepared,
            dict(
                reference_mode_used="external",
                external_alpha=alpha_ext,
                self_reference_alpha=None,
                reference_mismatch_detected=False,
            ),
        )

    try:
        self_profile = cohort_self_reference(bundle, sex_info=sex_info)
    except ValueError:
        return _finish_external(
            prepared,
            dict(
                reference_mode_used="external",
                external_alpha=alpha_ext,
                self_reference_alpha=None,
                reference_mismatch_detected=False,
            ),
        )
    alpha_self = _estimate_self_reference_alpha(
        bundle, model, self_profile, depth_opts=check_opts
    )
    ratio = alpha_ext / max(alpha_self, 0.02)
    if ratio >= grouping_options.mismatch_alpha_ratio:
        LOG.warning(
            "External reference dispersion (alpha=%.3f) exceeds cohort "
            "self-reference (alpha=%.3f) by %.1fx; falling back to cohort "
            "self-reference before boundary calling and clone grouping.",
            alpha_ext,
            alpha_self,
            ratio,
        )
        return (
            with_self_reference(prepared, sex_info=sex_info),
            stage1_self_opts,
            cal_self,
            self_floor,
            dict(
                reference_mode_used="self_fallback",
                external_alpha=alpha_ext,
                self_reference_alpha=alpha_self,
                reference_mismatch_detected=True,
            ),
        )
    return _finish_external(
        prepared,
        dict(
            reference_mode_used="external",
            external_alpha=alpha_ext,
            self_reference_alpha=alpha_self,
            reference_mismatch_detected=False,
        ),
    )


def _extract_discovery_reference(calls) -> dict:
    """Summarize the reference and depth parameters used during Stage-1 discovery."""
    existing = calls.metadata.get("discovery_reference")
    if isinstance(existing, dict):
        return dict(existing)
    counts = (
        calls.prepared.counts if hasattr(calls.prepared, "counts") else calls.prepared
    )
    ref_prov = counts.provenance.get("reference")
    is_self = _is_self_referenced_prepared(calls.prepared)
    has_ref = float(calls.prepared.bundle.reference_fractions.sum()) > 0
    mode = "self" if is_self else ("external" if has_ref else "none")
    info = {
        "mode": mode,
        "source": ref_prov.get("source") if isinstance(ref_prov, dict) else None,
        "kind": ref_prov.get("kind") if isinstance(ref_prov, dict) else None,
        "alpha": (
            float(calls.parameters.alpha) if calls.parameters is not None else None
        ),
        "mu": (
            float(getattr(calls.parameters, "mu", 0.0))
            if calls.parameters is not None
            else None
        ),
    }
    if getattr(counts, "reference_fit", None) is not None:
        fit_meta = getattr(counts.reference_fit, "metadata", None)
        if isinstance(fit_meta, dict) and fit_meta.get("panel"):
            info["panel"] = fit_meta["panel"]
    return info


def _resolve_grouping_calls(calls, options):
    """Select external or cohort self-reference for Layer-1/Layer-2 grouping."""
    alpha_ext = float(calls.parameters.alpha)
    b_count = len(calls.barcodes)
    pre_diag = calls.metadata.get("reference_resolution")
    is_self_input = _is_self_referenced_prepared(calls.prepared)
    has_ext_ref = (not is_self_input) and (
        float(calls.prepared.bundle.reference_fractions.sum()) > 0
    )

    if options.reference_mode == "external":
        if not has_ext_ref:
            raise ValueError(
                "reference_mode='external' requires an external expression reference, "
                "but these calls have no external reference or use a cohort "
                "self-reference. Refit with an external reference or use "
                "reference_mode='auto' or 'self'."
            )
        return (
            calls,
            False,
            dict(
                reference_mode_used="external",
                external_alpha=alpha_ext,
                self_reference_alpha=None,
                reference_mismatch_detected=False,
            ),
        )

    if is_self_input:
        alpha_use = max(alpha_ext, options.self_reference_min_alpha)
        if abs(alpha_use - alpha_ext) > 1e-12:
            working = replace(
                calls,
                parameters=replace(calls.parameters, alpha=alpha_use),
                state_evidence=None,
            )
        else:
            working = calls
        if isinstance(pre_diag, dict):
            diag = dict(pre_diag)
            if diag.get("self_reference_alpha") is None:
                diag["self_reference_alpha"] = alpha_ext
            return working, True, diag
        return (
            working,
            True,
            dict(
                reference_mode_used="self_input",
                external_alpha=None,
                self_reference_alpha=alpha_ext,
                reference_mismatch_detected=False,
            ),
        )

    if (
        isinstance(pre_diag, dict)
        and options.reference_mode == "auto"
        and pre_diag.get("reference_mode_used") == "external"
    ):
        diag = dict(pre_diag)
        if diag.get("external_alpha") is None:
            diag["external_alpha"] = alpha_ext
        return calls, False, diag

    if options.reference_mode == "auto" and b_count < 3 and has_ext_ref:
        return (
            calls,
            False,
            dict(
                reference_mode_used="external",
                external_alpha=alpha_ext,
                self_reference_alpha=None,
                reference_mismatch_detected=False,
            ),
        )

    if (
        options.reference_mode == "auto"
        and has_ext_ref
        and alpha_ext <= options.mismatch_alpha_threshold
    ):
        return (
            calls,
            False,
            dict(
                reference_mode_used="external",
                external_alpha=alpha_ext,
                self_reference_alpha=None,
                reference_mismatch_detected=False,
            ),
        )

    # Either reference_mode == "self", missing external reference, or alpha_ext > threshold
    from ..prep.sex_chromosomes import resolve_sex_info

    sex_info = resolve_sex_info(calls.prepared)
    if options.reference_mode == "self":
        self_profile = cohort_self_reference(calls.prepared.bundle, sex_info=sex_info)
    else:
        try:
            self_profile = cohort_self_reference(
                calls.prepared.bundle, sex_info=sex_info
            )
        except ValueError:
            return (
                calls,
                False,
                dict(
                    reference_mode_used="external",
                    external_alpha=alpha_ext,
                    self_reference_alpha=None,
                    reference_mismatch_detected=False,
                ),
            )

    depth_opts = _depth_options_from_calls(calls, options.threads)
    alpha_self = _estimate_self_reference_alpha(
        calls.prepared.bundle, calls.model, self_profile, depth_opts=depth_opts
    )

    if options.reference_mode == "self":
        discovery_ref = _extract_discovery_reference(calls)
        self_prep = with_self_reference(calls.prepared, sex_info=sex_info)
        alpha_use = max(alpha_self, options.self_reference_min_alpha)
        working = replace(
            calls,
            prepared=self_prep,
            parameters=replace(calls.parameters, alpha=alpha_use, mu=0.0),
            state_evidence=None,
            metadata={
                **calls.metadata,
                "discovery_reference": discovery_ref,
                "grouping_reference_override": dict(
                    reference_mode_used="self",
                    alpha=float(alpha_use),
                    mu=0.0,
                ),
            },
        )
        return (
            working,
            True,
            dict(
                reference_mode_used="self",
                external_alpha=alpha_ext if has_ext_ref else None,
                self_reference_alpha=alpha_self,
                reference_mismatch_detected=False,
                discovery_reference=discovery_ref,
            ),
        )

    # reference_mode == "auto" with alpha_ext > threshold or missing external reference
    ratio = alpha_ext / max(alpha_self, 0.02)
    if (not has_ext_ref) or ratio >= options.mismatch_alpha_ratio:
        if has_ext_ref:
            LOG.warning(
                "External reference dispersion (alpha=%.3f) exceeds cohort "
                "self-reference (alpha=%.3f) by %.1fx; falling back to cohort "
                "self-reference for clone grouping.",
                alpha_ext,
                alpha_self,
                ratio,
            )
        discovery_ref = _extract_discovery_reference(calls)
        self_prep = with_self_reference(calls.prepared, sex_info=sex_info)
        alpha_use = max(alpha_self, options.self_reference_min_alpha)
        working = replace(
            calls,
            prepared=self_prep,
            parameters=replace(calls.parameters, alpha=alpha_use, mu=0.0),
            state_evidence=None,
            metadata={
                **calls.metadata,
                "discovery_reference": discovery_ref,
                "grouping_reference_override": dict(
                    reference_mode_used="self_fallback",
                    alpha=float(alpha_use),
                    mu=0.0,
                ),
            },
        )
        return (
            working,
            True,
            dict(
                reference_mode_used="self_fallback",
                external_alpha=alpha_ext if has_ext_ref else None,
                self_reference_alpha=alpha_self,
                reference_mismatch_detected=bool(has_ext_ref),
                discovery_reference=discovery_ref,
            ),
        )

    return (
        calls,
        False,
        dict(
            reference_mode_used="external",
            external_alpha=alpha_ext,
            self_reference_alpha=alpha_self,
            reference_mismatch_detected=False,
        ),
    )


def _ploidy_shifted_prior(
    state_prior, folds_un, state_groups, model, dual, baseline_ploidy
):
    """Center the baseline state prior mass on ``baseline_ploidy`` preserving entropy."""
    prior = np.asarray(state_prior, dtype=np.float64).copy()
    model_ploidy = float(model.baseline_ploidy)
    if abs(float(baseline_ploidy) - model_ploidy) < 1e-6:
        return prior
    target_fold = float(baseline_ploidy) / model_ploidy
    matches = [k for k, f in enumerate(folds_un) if abs(float(f) - target_fold) < 1e-6]
    if not matches:
        return prior
    if dual and len(matches) > 1:
        # Prefer the most balanced haplotype state (smallest |h1 - h2|) at target ploidy
        def imbalance(k_u):
            st = model.states[state_groups[k_u][0]]
            return abs(int(st.h1) - int(st.h2))

        target_idx = min(matches, key=imbalance)
    else:
        target_idx = matches[0]
    base_idx = int(np.argmax(prior))
    if target_idx != base_idx:
        prior[base_idx], prior[target_idx] = prior[target_idx], prior[base_idx]
    return prior


def compute_allele_channel(
    calls,
    included_indices,
    islands=None,
    *,
    ase_nodes: int = 9,
    ase_outlier_probability: float = 0.05,
    gene_island_pad_bp: int = 25_000,
    threads: int = 8,
    data=None,
    depth_opts=None,
    state_groups=None,
    orient_prior=None,
    marker_to_seg=None,
    marker_to_local=None,
    loio_groups=None,
    loio_baseline: str | None = None,
):
    """Compute gene-island-robust allele-only log-likelihoods ``(B, R, K_un)``.

    When ``loio_groups`` (list of member-barcode index arrays per clone) and
    ``loio_baseline`` (baseline state label) are supplied, also returns
    ``af_loio_min`` of shape ``(G, R, K_un)`` holding the exact minimum pooled
    allele log-BF against ``loio_baseline`` after dropping any single active
    gene island for each clone.
    """
    bundle = calls.prepared.bundle
    model = calls.model
    params = calls.parameters
    dual = calls.kind == "dual"
    b_count = len(bundle.barcodes)
    r_count = len(included_indices)
    if state_groups is None:
        state_labels, state_groups = _state_configuration_groups(model, dual)
    else:
        state_labels, _ = _state_configuration_groups(model, dual)
    k_un = len(state_labels)
    af_ll = np.zeros((b_count, r_count, k_un), dtype=np.float64)
    want_loio = loio_groups is not None
    if want_loio:
        g_count = len(loio_groups)
        af_loio_min = np.zeros((g_count, r_count, k_un), dtype=np.float64)
        base_u = (
            state_labels.index(loio_baseline)
            if (loio_baseline is not None and loio_baseline in state_labels)
            else 0
        )
    if not dual or r_count == 0:
        return (
            (state_labels, af_ll, af_loio_min) if want_loio else (state_labels, af_ll)
        )

    if data is None:
        sex_meta = (
            calls.metadata.get("sex")
            or getattr(calls.prepared, "provenance", {}).get("sex")
            or {}
        )
        sex_karyotype = (
            sex_meta.get("karyotype") if isinstance(sex_meta, dict) else None
        )
        data = bundle.prepared(sex_karyotype=sex_karyotype)
    if depth_opts is None:
        depth_opts = _depth_options_from_calls(calls, threads)
    if orient_prior is None:
        orient_prior = np.asarray(model.initial, dtype=np.float64)
    if islands is None:
        islands = _bundle_gene_islands(bundle)
        if not islands:
            genes_path = _provenance_genes_path(calls)
            if genes_path is not None:
                islands = _load_gene_islands(genes_path)

    pos = bundle.grid.start
    seg_rows = [calls.segments.iloc[i] for i in included_indices]
    seg_markers = [np.asarray(row.marker_indices, dtype=int) for row in seg_rows]
    if marker_to_seg is None or marker_to_local is None:
        marker_to_seg = np.full(len(pos), -1, dtype=int)
        marker_to_local = np.full(len(pos), -1, dtype=int)
        for r, ix in enumerate(seg_markers):
            marker_to_seg[ix] = r
            marker_to_local[ix] = np.arange(len(ix), dtype=int)

    work = JointWorkspace(
        data,
        model,
        params,
        depth_options=depth_opts,
        shared_phase=calls.shared_phase,
        phase_paths=calls.phase_paths,
    )
    a_terms = allele_terms(data, model, params)
    p_ase, ase_log_w = _ase_quadrature(ase_nodes)
    ase_t = _build_ase_terms(
        data.alleles,
        p_ase,
        model.allele_concentration,
        params.allele_logit_bias,
    )
    obs_markers = data.loci.marker[data.alleles.locus]
    obs_groups = data.alleles.group
    obs_seg = marker_to_seg[obs_markers]
    valid_obs = obs_seg >= 0
    obs_idx = np.flatnonzero(valid_obs)
    order = obs_idx[np.argsort(obs_seg[obs_idx], kind="stable")]
    seg_sorted = obs_seg[order]
    seg_starts = np.searchsorted(seg_sorted, np.arange(r_count), side="left")
    seg_ends = np.searchsorted(seg_sorted, np.arange(r_count), side="right")

    shared_markers = data.loci.marker[work.shared_loci]
    has_shared_pot = bool(np.any(work.shared_potential != 0))
    if has_shared_pot:
        shared_seg = marker_to_seg[shared_markers]

    k_or = len(model.states)
    ident = np.array([[[0.0, -np.inf], [-np.inf, 0.0]]])

    flank_bp = int(gene_island_pad_bp)
    for r, (row, ix) in enumerate(zip(seg_rows, seg_markers)):
        m_len = len(ix)
        if m_len == 0:
            continue
        chrom = normalize_chromosome(row.chromosome)
        u_starts, u_ends = _locus_unit_spans(pos[ix], chrom, islands, flank_bp=flank_bp)
        seg_ph = compress_phase(work.phase_transitions, ix)
        ph = np.concatenate([ident, seg_ph], axis=0)
        seg_obs = order[seg_starts[r] : seg_ends[r]]
        al_em = np.zeros((b_count, m_len, k_or, 2), dtype=np.float64)
        as_em = np.zeros((b_count, m_len, len(p_ase), 2), dtype=np.float64)
        if len(seg_obs):
            gb = obs_groups[seg_obs]
            lm = marker_to_local[obs_markers[seg_obs]]
            np.add.at(al_em, (gb, lm), a_terms[seg_obs])
            np.add.at(as_em, (gb, lm), ase_t[seg_obs])
        if has_shared_pot:
            sp_idx = np.flatnonzero(shared_seg == r)
            if len(sp_idx):
                lm_sp = marker_to_local[shared_markers[sp_idx]]
                al_em[:, lm_sp] += work.shared_potential[sp_idx][None, :, None, :]
        if want_loio:
            af_or, loio_or = _robust_allele_segment_loio(
                al_em,
                as_em,
                ase_log_w,
                ph,
                work.phase_initial[ix[0]],
                u_starts,
                u_ends,
                ase_outlier_probability,
            )
            u_count = len(u_starts)
            loio_un = np.empty((b_count, u_count, k_un), dtype=np.float64)
            for k_u, ids in enumerate(state_groups):
                w = orient_prior[ids]
                w = w / w.sum() if w.sum() else np.ones(len(ids)) / len(ids)
                lw = np.log(w)
                af_ll[:, r, k_u] = logsumexp(af_or[:, ids] + lw, axis=1)
                loio_un[:, :, k_u] = logsumexp(loio_or[:, :, ids] + lw, axis=2)

            # Active gene islands per barcode from actual allele observations
            obs_u = np.zeros((b_count, u_count), dtype=bool)
            if len(seg_obs):
                gb = obs_groups[seg_obs]
                lm = marker_to_local[obs_markers[seg_obs]]
                u_ids = np.searchsorted(u_ends, lm, side="right")
                valid_u = u_ids < u_count
                if np.any(valid_u):
                    obs_u[gb[valid_u], u_ids[valid_u]] = True

            for gi, g_ix in enumerate(loio_groups):
                if len(g_ix) == 0:
                    continue
                act_u = np.flatnonzero(obs_u[g_ix].any(axis=0))
                if len(act_u) <= 1:
                    af_loio_min[gi, r, :] = 0.0
                else:
                    # Exact pooled LOIO log-BF against loio_baseline for each active island
                    pooled_drop = loio_un[g_ix][:, act_u, :].sum(
                        axis=0
                    )  # (U_act, K_un)
                    bf_drop = pooled_drop - pooled_drop[:, base_u : base_u + 1]
                    af_loio_min[gi, r, :] = np.min(bf_drop, axis=0)
        else:
            af_or = _robust_allele_segment(
                al_em,
                as_em,
                ase_log_w,
                ph,
                work.phase_initial[ix[0]],
                u_starts,
                u_ends,
                ase_outlier_probability,
            )
            for k_u, ids in enumerate(state_groups):
                w = orient_prior[ids]
                w = w / w.sum() if w.sum() else np.ones(len(ids)) / len(ids)
                af_ll[:, r, k_u] = logsumexp(af_or[:, ids] + np.log(w), axis=1)

    return (state_labels, af_ll, af_loio_min) if want_loio else (state_labels, af_ll)


def _build_evidence_channels(
    calls, included_indices, islands, options, *, ploidy_grid=None
):
    """Precompute RNA spline + allele segment log-likelihoods once across ploidies."""
    from ..prep.sex_chromosomes import haploid_depth_folds, is_haploid_sex_region

    bundle = calls.prepared.bundle
    sex_meta = (
        calls.metadata.get("sex")
        or getattr(calls.prepared, "provenance", {}).get("sex")
        or {}
    )
    sex_karyotype = sex_meta.get("karyotype") if isinstance(sex_meta, dict) else None
    data = bundle.prepared(sex_karyotype=sex_karyotype)
    model = calls.model
    params = calls.parameters
    dual = calls.kind == "dual"
    b_count = len(bundle.barcodes)
    r_count = len(included_indices)
    pos = bundle.grid.start

    state_labels, state_groups = _state_configuration_groups(model, dual)
    orient_prior = np.asarray(model.initial, dtype=np.float64)
    state_prior = np.array([orient_prior[ids].sum() for ids in state_groups])
    folds_un = np.array([model.depth_folds[ids[0]] for ids in state_groups])
    unique_folds, fold_inv = np.unique(folds_un, return_inverse=True)
    log_unique_folds = np.log(unique_folds)

    mu_nodes, mu_log_w = _reference_quadrature(
        options.reference_bias_sd, options.reference_bias_bound, options.reference_nodes
    )
    delta_nodes, delta_log_w = _drift_quadrature(
        options.rna_drift_sd,
        options.rna_drift_df,
        options.rna_drift_bound,
        options.drift_nodes,
    )

    seg_rows = [calls.segments.iloc[i] for i in included_indices]
    seg_is_hap = np.array(
        [
            is_haploid_sex_region(
                str(row.chromosome),
                float(row.start),
                float(row.end),
                sex_karyotype
                if sex_karyotype is not None
                else ("XY" if str(row.chromosome) in ("chrY", "Y") else None),
                baseline_ploidy=int(model.baseline_ploidy),
            )
            for row in seg_rows
        ],
        dtype=bool,
    )
    use_hap_chry = bool(np.any(seg_is_hap) and int(model.baseline_ploidy) == 2)
    if use_hap_chry:
        hap_folds_un = haploid_depth_folds(
            folds_un, baseline_ploidy=int(model.baseline_ploidy)
        )
        hap_unique, hap_fold_inv = np.unique(hap_folds_un, return_inverse=True)
        log_hap_unique = np.log(hap_unique)
    else:
        hap_fold_inv = None
        log_hap_unique = None
    seg_markers = [np.asarray(row.marker_indices, dtype=int) for row in seg_rows]
    marker_to_seg = np.full(len(pos), -1, dtype=int)
    marker_to_local = np.full(len(pos), -1, dtype=int)
    for r, ix in enumerate(seg_markers):
        marker_to_seg[ix] = r
        marker_to_local[ix] = np.arange(len(ix), dtype=int)

    # --- RNA channel ---
    g = data.genes
    keep = (g.expected > 0) & (g.weight > 0) & (marker_to_seg[g.marker] >= 0)
    g_count = g.count[keep]
    g_expected = g.expected[keep]
    g_weight = g.weight[keep]
    g_group = g.group[keep]
    g_seg = marker_to_seg[g.marker[keep]]

    bc_offset = np.zeros(b_count, dtype=np.float64)
    if options.center_barcodes and len(g_count):
        seg_obs = np.zeros((b_count, r_count), dtype=np.float64)
        seg_exp = np.zeros((b_count, r_count), dtype=np.float64)
        np.add.at(seg_obs, (g_group, g_seg), g_count)
        np.add.at(seg_exp, (g_group, g_seg), g_expected)
        good_seg = seg_exp.mean(axis=0) > 20.0
        if good_seg.sum() >= 5:
            lr = np.log((seg_obs[:, good_seg] + 1.0) / (seg_exp[:, good_seg] + 1.0))
            seg_med = np.median(lr, axis=0)
            bc_offset = np.median(lr - seg_med[None, :], axis=1)
            bc_offset -= np.median(bc_offset)

    depth_opts = _depth_options_from_calls(calls, options.threads)
    p_out = depth_opts.outlier_probability
    out_sd = depth_opts.outlier_log_sd
    adj_expected = g_expected * np.exp(bc_offset[g_group])

    model_ploidy = float(model.baseline_ploidy)
    ploidies = (
        (model_ploidy,) if not ploidy_grid else tuple(float(v) for v in ploidy_grid)
    )
    ploidy_shifts = [float(np.log(model_ploidy / b0)) for b0 in ploidies]

    exact_rna = (
        options.rna_drift_sd == 0.0
        and options.reference_bias_sd == 0.0
        and len(ploidies) == 1
        and abs(ploidy_shifts[0]) < 1e-12
    )
    if exact_rna:
        if use_hap_chry:
            all_log_f = np.unique(np.concatenate([log_unique_folds, log_hap_unique]))
            xi_grid = all_log_f
        else:
            xi_grid = log_unique_folds
    else:
        min_lf = (
            min(float(log_unique_folds.min()), float(log_hap_unique.min()))
            if use_hap_chry
            else float(log_unique_folds.min())
        )
        max_lf = (
            max(float(log_unique_folds.max()), float(log_hap_unique.max()))
            if use_hap_chry
            else float(log_unique_folds.max())
        )
        xi_lo = float(
            min_lf + min(ploidy_shifts) + mu_nodes.min() + delta_nodes.min() - 0.1
        )
        xi_hi = float(
            max_lf + max(ploidy_shifts) + mu_nodes.max() + delta_nodes.max() + 0.1
        )
        n_xi = max(12, int(np.ceil((xi_hi - xi_lo) / 0.18)) + 1)
        xi_grid = np.linspace(xi_lo, xi_hi, n_xi)

    rna_seg_xi = np.zeros((b_count, r_count, len(xi_grid)), dtype=np.float64)
    if len(g_count):
        out_ll = (
            poilog_logpmf(g_count, adj_expected, out_sd, threads=options.threads)
            if p_out > 0
            else None
        )
        sigma = np.sqrt(np.log1p(params.alpha))
        for k_xi, xi in enumerate(xi_grid):
            rate = adj_expected * np.exp(params.mu + xi)
            if model.depth_family == "pln":
                ll = poilog_logpmf(g_count, rate, sigma, threads=options.threads)
            else:
                ll = nb_logpmf(g_count, rate, params.alpha)
            if p_out > 0:
                ll = np.logaddexp(np.log1p(-p_out) + ll, np.log(p_out) + out_ll)
            np.add.at(rna_seg_xi[:, :, k_xi], (g_group, g_seg), g_weight * ll)

    spline = None if exact_rna else CubicSpline(xi_grid, rna_seg_xi, axis=-1)

    # --- Allele channel (dual mode) ---
    _, af_ll = compute_allele_channel(
        calls,
        included_indices,
        islands=islands,
        ase_nodes=options.ase_nodes,
        ase_outlier_probability=options.ase_outlier_probability,
        gene_island_pad_bp=int(getattr(options, "gene_island_pad_bp", 0)),
        threads=options.threads,
        data=data,
        depth_opts=depth_opts,
        state_groups=state_groups,
        orient_prior=orient_prior,
        marker_to_seg=marker_to_seg,
        marker_to_local=marker_to_local,
    )

    return dict(
        exact_rna=exact_rna,
        rna_seg_xi=rna_seg_xi,
        spline=spline,
        xi_grid=xi_grid,
        af_ll=af_ll,
        mu_nodes=mu_nodes,
        mu_log_w=mu_log_w,
        delta_nodes=delta_nodes,
        delta_log_w=delta_log_w,
        log_unique_folds=log_unique_folds,
        folds_un=folds_un,
        fold_inv=fold_inv,
        seg_is_chry=seg_is_hap,
        use_hap_chry=use_hap_chry,
        log_hap_unique=log_hap_unique,
        hap_fold_inv=hap_fold_inv,
        state_labels=state_labels,
        state_groups=state_groups,
        state_prior=state_prior,
        bc_offset=bc_offset,
        model=model,
        dual=dual,
    )


def _assemble_ll_grid(channels, *, baseline_ploidy: float | None = None):
    """Assemble ``(ll_grid, ll_shift, state_prior)`` for a candidate baseline ploidy."""
    model_ploidy = float(channels["model"].baseline_ploidy)
    if baseline_ploidy is None:
        baseline_ploidy = model_ploidy
    mu_nodes = channels["mu_nodes"]
    delta_nodes = channels["delta_nodes"]
    delta_log_w = channels["delta_log_w"]
    log_unique_folds = channels["log_unique_folds"]
    af_ll = channels["af_ll"]
    q_mu = len(mu_nodes)
    b_count, r_count, k_un = af_ll.shape
    use_hap = (
        bool(channels.get("use_hap_chry")) and abs(float(baseline_ploidy) - 2.0) < 1e-12
    )
    seg_is_chry = channels.get("seg_is_chry")

    rna_ll = np.empty((q_mu, b_count, r_count, len(log_unique_folds)), dtype=np.float64)
    if channels["exact_rna"] and abs(float(baseline_ploidy) - model_ploidy) < 1e-12:
        if use_hap:
            xi_grid = channels["xi_grid"]
            dip_cols = np.searchsorted(xi_grid, log_unique_folds)
            rna_ll[0] = channels["rna_seg_xi"][:, :, dip_cols]
        else:
            rna_ll[0] = channels["rna_seg_xi"]
    else:
        spline = channels["spline"]
        xi_lo, xi_hi = channels["xi_grid"][0], channels["xi_grid"][-1]
        p_shift = float(np.log(model_ploidy / float(baseline_ploidy)))
        for q_idx, mu_q in enumerate(mu_nodes):
            for f_idx, lf in enumerate(log_unique_folds):
                targets = np.clip(lf + p_shift + mu_q + delta_nodes, xi_lo, xi_hi)
                rna_ll[q_idx, :, :, f_idx] = logsumexp(
                    spline(targets) + delta_log_w[None, None, :], axis=-1
                )

    raw_ll = rna_ll[:, :, :, channels["fold_inv"]] + af_ll[None, :, :, :]

    if use_hap and seg_is_chry is not None and np.any(seg_is_chry):
        y_segs = np.flatnonzero(seg_is_chry)
        log_hap_unique = channels["log_hap_unique"]
        hap_fold_inv = channels["hap_fold_inv"]
        hap_rna = np.empty(
            (q_mu, b_count, len(y_segs), len(log_hap_unique)), dtype=np.float64
        )
        if channels["exact_rna"] and abs(float(baseline_ploidy) - model_ploidy) < 1e-12:
            xi_grid = channels["xi_grid"]
            hap_cols = np.searchsorted(xi_grid, log_hap_unique)
            hap_rna[0] = channels["rna_seg_xi"][:, y_segs][:, :, hap_cols]
        else:
            spline = channels["spline"]
            xi_lo, xi_hi = channels["xi_grid"][0], channels["xi_grid"][-1]
            p_shift = float(np.log(model_ploidy / float(baseline_ploidy)))
            for q_idx, mu_q in enumerate(mu_nodes):
                for f_idx, lf in enumerate(log_hap_unique):
                    targets = np.clip(lf + p_shift + mu_q + delta_nodes, xi_lo, xi_hi)
                    hap_rna[q_idx, :, :, f_idx] = logsumexp(
                        spline(targets)[:, y_segs, :] + delta_log_w[None, None, :],
                        axis=-1,
                    )
        raw_ll[:, :, y_segs, :] = (
            hap_rna[:, :, :, hap_fold_inv] + af_ll[None, :, y_segs, :]
        )
    ll_shift = raw_ll.max(axis=(0, 3), keepdims=True)
    ll_grid = raw_ll - ll_shift
    state_prior = _ploidy_shifted_prior(
        channels["state_prior"],
        channels["folds_un"],
        channels["state_groups"],
        channels["model"],
        channels["dual"],
        baseline_ploidy,
    )
    return ll_grid, ll_shift.squeeze(axis=(0, 3)), state_prior


def _compute_robust_segment_evidence(
    calls, included_indices, islands, options, *, baseline_ploidy: float | None = None
):
    """Build (Q, B, R_inc, S_unordered) nuisance-marginalised log-likelihoods."""
    ploidy = (
        float(calls.model.baseline_ploidy)
        if baseline_ploidy is None
        else float(baseline_ploidy)
    )
    channels = _build_evidence_channels(
        calls, included_indices, islands, options, ploidy_grid=(ploidy,)
    )
    ll_grid, _, state_prior = _assemble_ll_grid(channels, baseline_ploidy=ploidy)
    return (
        ll_grid,
        channels["mu_log_w"],
        channels["state_labels"],
        state_prior,
        channels["bc_offset"],
    )
