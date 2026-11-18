"""Experimental conditional reference-error and zero-reference approximation.

This is NOT a validated gene-shared likelihood. Review of commit 5ca9c91 found
spurious absolute evidence from zero-reference genes, clonal evidence growing
with barcode count despite reference uncertainty, and small-cohort CN bias.
It remains opt-in for comparison; see RETHINK_TODO workstream 1 and
tests/test_reference_depth_contract.py. Fixing these requires joint state
scoring, not simply modifying the denominator of independent barcode terms.

The working (barcode, marker, state) table combines:

1. Cohort-total vs. external reference: evaluates Y_{g,.} against E_{g,.} exp(mu) f
   under combined gene-shared reference error variance and cohort count noise
   plus a gene-level outlier mixture, apportioned across barcodes by reference
   exposure share w_{g,b}. This limits that component's weight, but DOES NOT
   limit the reference information reintroduced through the contrast component.
2. Within-cohort barcode-relative contrast: evaluates Y_{g,b} conditionally on a
   smooth empirical-Bayes cohort segment mean fold f_hat_m via the proportions
   w_{g,b} f / (w_{g,b} f + (1 - w_{g,b}) f_hat_m). The fixed cohort mean is NOT
   a leave-one-barcode-out mean; these terms are not a joint conditional
   likelihood and can invent absolute support even where rho_g = 0.

Because DepthWorkspace feeds fit_shared_boundaries, TotalCNWorkspace, JointWorkspace,
and assess_region_states, identical nuisance assumptions carry through boundary
search, segment likelihoods, clone grouping, and clone state calling.
"""

import warnings

import numpy as np
from scipy.special import gammaln, logsumexp

from .depth import poilog_logpmf
from .hmm import HMMEngine
from .model import nb_logpmf

REFERENCE_MODEL_VERSION = "conditional_cohort_total_plus_contrast_v2"


class ReferenceApproximationWarning(UserWarning):
    """An explicitly enabled reference approximation has known model failures."""


def _fast_nb_logpmf(counts, log_fact, mean, alpha):
    """Allocation-light NB2 log-PMF reusing precomputed gammaln(counts + 1)."""
    mean = np.maximum(mean, 1e-300)
    if np.ndim(alpha) == 0 and alpha == 0:
        return np.where(counts > 0, counts * np.log(mean), 0.0) - mean - log_fact
    alpha_pos = np.maximum(alpha, 1e-12)
    r = 1.0 / alpha_pos
    denom = r + mean
    return (
        gammaln(counts + r)
        - gammaln(r)
        - log_fact
        + r * np.log(r / denom)
        + np.where(counts > 0, counts * np.log(mean / denom), 0.0)
    )


def _structured_genes(data):
    """Project GeneCounts records onto a dense (B, G) group × gene layout."""
    b_count = len(data.group_ids)
    g = data.genes
    n_rec = len(g.count)
    if n_rec == 0:
        return (
            np.empty((b_count, 0), dtype=np.int64),
            np.empty((b_count, 0), dtype=np.float64),
            np.empty((b_count, 0), dtype=np.float64),
            np.empty(0, dtype=np.int64),
        )
    if g.gene is not None:
        _, gene_inv = np.unique(g.gene, return_inverse=True)
        g_count = int(gene_inv.max()) + 1
        if (
            n_rec == b_count * g_count
            and np.array_equal(g.group, np.repeat(np.arange(b_count), g_count))
            and np.array_equal(gene_inv, np.tile(np.arange(g_count), b_count))
        ):
            return (
                g.count.reshape(b_count, g_count),
                g.expected.reshape(b_count, g_count),
                g.weight.reshape(b_count, g_count),
                g.marker[:g_count],
            )
        markers = np.zeros(g_count, dtype=np.int64)
        markers[gene_inv] = g.marker
    else:
        if b_count > 0 and n_rec % b_count == 0:
            g_cand = n_rec // b_count
            if np.array_equal(
                g.group, np.repeat(np.arange(b_count), g_cand)
            ) and np.array_equal(g.marker, np.tile(g.marker[:g_cand], b_count)):
                return (
                    g.count.reshape(b_count, g_cand),
                    g.expected.reshape(b_count, g_cand),
                    g.weight.reshape(b_count, g_cand),
                    g.marker[:g_cand],
                )
        markers, gene_inv = np.unique(g.marker, return_inverse=True)
        g_count = len(markers)

    counts = np.zeros((b_count, g_count), dtype=np.int64)
    expected = np.zeros((b_count, g_count), dtype=np.float64)
    weights = np.zeros((b_count, g_count), dtype=np.float64)
    np.add.at(counts, (g.group, gene_inv), g.count)
    np.add.at(expected, (g.group, gene_inv), g.expected)
    np.add.at(weights, (g.group, gene_inv), g.weight)
    return counts, expected, weights, markers


def usable_gene_markers(data, options, *, shared_reference=False):
    """Identify markers with depth information for the chosen likelihood.

    The joint likelihood conditions a reference-free gene on its cohort count
    total and barcode exposures. It can use that contrast on a wholly
    reference-free dataset. The conditional approximation needs a reference
    anchor elsewhere in the dataset.
    """
    usable_m = np.zeros(len(data.grid), dtype=bool)
    g = data.genes
    ref_keep = (g.expected > 0) & (g.weight > 0)
    usable_m[g.marker[ref_keep]] = True
    if (
        (shared_reference or np.any(ref_keep))
        and options.rescue_zero_reference
        and len(data.group_ids) >= 2
        and data.exposures is not None
    ):
        counts, expected, weights, markers = _structured_genes(data)
        if counts.shape[1]:
            active = weights > 0
            e_tot = np.sum(expected * active, axis=0)
            y_tot = np.sum(counts * active, axis=0)
            rescued = (e_tot == 0) & (y_tot > 0) & (np.sum(active, axis=0) >= 2)
            usable_m[markers[rescued]] = True
    return usable_m


def depth_observation_counts(data, options):
    """Return (reference_backed_observations, rescued_zero_ref_observations)."""
    g = data.genes
    ref_obs = int(np.count_nonzero((g.expected > 0) & (g.weight > 0)))
    rescued_obs = 0
    if (
        ref_obs > 0
        and options.rescue_zero_reference
        and len(data.group_ids) >= 2
        and data.exposures is not None
    ):
        counts, expected, weights, _ = _structured_genes(data)
        if counts.shape[1]:
            active = weights > 0
            e_tot = np.sum(expected * active, axis=0)
            y_tot = np.sum(counts * active, axis=0)
            rescued = (e_tot == 0) & (y_tot > 0) & (np.sum(active, axis=0) >= 2)
            rescued_obs = int(np.count_nonzero(active[:, rescued]))
    return ref_obs, rescued_obs


class ReferenceDepthCache:
    """Parameter-invariant structures and outlier log-PMFs for DepthWorkspace."""

    def __init__(self, data, options):
        warnings.warn(
            "The conditional shared-reference approximation has known CN and "
            "likelihood calibration failures, including spurious absolute "
            "evidence from zero-reference genes. It is disabled by default; "
            "see RETHINK_TODO workstream 1.",
            ReferenceApproximationWarning,
            stacklevel=2,
        )
        self.data = data
        self.options = options
        self.b_count, self.m_count = data.shape
        counts, expected, weights, markers = _structured_genes(data)
        self.counts = counts
        self.expected = expected
        self.weights = weights
        self.markers = markers
        self.g_count = counts.shape[1]

        active = weights > 0
        self.y_tot = np.sum(counts * active, axis=0)
        self.e_tot = np.sum(expected * active, axis=0)
        self.has_ref = (self.e_tot > 0) & np.any(active, axis=0)
        if (
            np.any(self.has_ref)
            and options.rescue_zero_reference
            and self.b_count >= 2
            and data.exposures is not None
        ):
            self.rescued = (
                (~self.has_ref) & (self.y_tot > 0) & (np.sum(active, axis=0) >= 2)
            )
        else:
            self.rescued = np.zeros(self.g_count, dtype=bool)
        self.usable = self.has_ref | self.rescued

        w = np.zeros((self.b_count, self.g_count), dtype=np.float64)
        if np.any(self.has_ref):
            w[:, self.has_ref] = (
                expected[:, self.has_ref] * active[:, self.has_ref]
            ) / self.e_tot[self.has_ref]
        if np.any(self.rescued):
            exp_act = data.exposures[:, None] * active[:, self.rescued]
            w[:, self.rescued] = exp_act / exp_act.sum(axis=0, keepdims=True)
        self.w = w
        self.h_sum = (
            np.sum(w[:, self.has_ref] ** 2, axis=0)
            if np.any(self.has_ref)
            else np.empty(0)
        )

        # Cache parameter-independent reference-outlier log-PMF on has_ref genes.
        # Half of outlier mass models broad lognormal reference mismatch; half
        # models lineage-silenced gene families (~5% background expression).
        self.ref_out = None
        self.y_ref_log_fact = None
        if np.any(self.has_ref):
            e_ref = self.e_tot[self.has_ref]
            y_ref = self.y_tot[self.has_ref]
            self.y_ref_log_fact = gammaln(y_ref + 1)
            broad = poilog_logpmf(
                y_ref,
                e_ref,
                options.reference_outlier_log_sd,
                threads=options.likelihood_threads,
            )
            silenced = poilog_logpmf(
                y_ref,
                np.maximum(0.05 * e_ref, 0.5),
                options.reference_outlier_log_sd,
                threads=options.likelihood_threads,
            )
            self.ref_out = np.logaddexp(np.log(0.5) + broad, np.log(0.5) + silenced)

        self.contrast_mask = (
            self.usable & (self.y_tot > 0) & (np.sum(active, axis=0) >= 2)
        )
        self.has_contrast = self.b_count >= 2 and bool(np.any(self.contrast_mask))
        if self.has_contrast:
            self.cm_counts = counts[:, self.contrast_mask]
            self.cm_log_fact = gammaln(self.cm_counts + 1)
            self.cm_w = w[:, self.contrast_mask]
            self.cm_wt = weights[:, self.contrast_mask]
            self.cm_ytot = self.y_tot[self.contrast_mask][None, :]
            self.cm_markers = markers[self.contrast_mask]
            self.cm_mean_base = self.cm_w * self.cm_ytot
            self.bc_out = (
                poilog_logpmf(
                    self.cm_counts,
                    self.cm_mean_base,
                    options.outlier_log_sd,
                    threads=options.likelihood_threads,
                )
                if options.outlier_probability > 0
                else None
            )
            self.bc_out_nb_alpha = float(
                np.expm1(min(options.outlier_log_sd, 2.5) ** 2)
            )
            self.bc_out_fast = (
                _fast_nb_logpmf(
                    self.cm_counts,
                    self.cm_log_fact,
                    self.cm_mean_base,
                    self.bc_out_nb_alpha,
                )
                if options.outlier_probability > 0
                else None
            )


def _reference_scatter(cache, alpha, mu):
    """Estimate scatter from genomic neighbors, independent of gene identifiers.

    Multiple genes on one grid marker are averaged before differencing so their
    arbitrary ordering cannot affect the estimate. Chromosome boundaries are
    excluded. This only corrects the ordering bug in the experimental model;
    it does not repair its conditional likelihood factorization.
    """
    floor = cache.options.reference_error_sd
    pos_ref = cache.has_ref & (cache.y_tot > 0)
    if floor == 0 or np.count_nonzero(pos_ref) < 10:
        return floor
    markers, inverse, n = np.unique(
        cache.markers[pos_ref], return_inverse=True, return_counts=True
    )
    if len(markers) < 10:
        return floor
    ratios = np.log(cache.y_tot[pos_ref] / cache.e_tot[pos_ref]) - mu
    means = np.bincount(inverse, weights=ratios) / n
    variance = np.log1p(alpha * np.sum(cache.w[:, pos_ref] ** 2, axis=0))
    marker_variance = np.bincount(inverse, weights=variance) / n**2
    chroms = np.asarray(cache.data.grid.chrom)[markers]
    adjacent = chroms[1:] == chroms[:-1]
    if not np.any(adjacent):
        return floor
    diff_mad = 1.4826 * np.median(np.abs(np.diff(means)[adjacent])) / np.sqrt(2)
    count_variance = np.median(
        (marker_variance[1:] + marker_variance[:-1])[adjacent] / 2
    )
    return max(floor, float(np.sqrt(max(0.0, diff_mad**2 - count_variance))))


def gene_shared_emissions(cache: ReferenceDepthCache, parameters, model):
    """Compute experimental conditional (B, M, K) potentials, not joint evidence."""
    options = cache.options
    b_count, m_count = cache.b_count, cache.m_count
    folds, inverse = np.unique(model.depth_folds, return_inverse=True)
    u_count = len(folds)
    if cache.g_count == 0 or not np.any(cache.usable):
        return np.zeros((b_count, m_count, len(model.states)))

    alpha = parameters.alpha
    mu = parameters.mu
    sigma = float(np.sqrt(np.log1p(alpha)))

    f_grid = np.unique(np.clip(np.r_[folds, np.linspace(0.5, 2.0, 16)], 0.05, None))
    g_f = len(f_grid)
    base_idx = int(np.argmin(np.abs(f_grid - 1.0)))

    cohort_grid_ll = np.zeros((cache.g_count, g_f))
    cohort_ll = np.zeros((cache.g_count, u_count))
    if np.any(cache.has_ref):
        within_var = np.log1p(alpha * cache.h_sum)
        eff_ref_sd = _reference_scatter(cache, alpha, mu)

        high_exp = cache.has_ref & (cache.e_tot * np.exp(mu) >= 5.0)
        if options.reference_outlier_probability > 0 and np.any(high_exp):
            silent_frac = float(np.mean(cache.y_tot[high_exp] == 0))
            eff_ref_out_p = float(
                np.clip(
                    max(options.reference_outlier_probability, 1.5 * silent_frac),
                    0.0,
                    0.5,
                )
            )
        else:
            eff_ref_out_p = options.reference_outlier_probability

        sigma_cohort = np.round(np.sqrt(eff_ref_sd**2 + within_var), 12)
        med_correction = (
            np.exp(0.5 * (sigma**2 - within_var))
            if model.depth_family == "pln"
            else np.ones_like(within_var)
        )
        y_ref = cache.y_tot[cache.has_ref]
        e_ref = cache.e_tot[cache.has_ref]
        unique_sigmas = np.unique(sigma_cohort)

        alpha_cohort = (1.0 + alpha * cache.h_sum) * np.exp(eff_ref_sd**2) - 1.0

        def _eval_cohort_exact(fold):
            if model.depth_family == "pln":
                rate = e_ref * np.exp(mu) * fold * med_correction
                ll = np.empty(len(y_ref))
                for s_val in unique_sigmas:
                    sel = sigma_cohort == s_val
                    ll[sel] = poilog_logpmf(
                        y_ref[sel],
                        rate[sel],
                        float(s_val),
                        threads=options.likelihood_threads,
                    )
            else:
                ll = nb_logpmf(y_ref, e_ref * np.exp(mu) * fold, alpha_cohort)
            if eff_ref_out_p > 0:
                ll = np.logaddexp(
                    np.log1p(-eff_ref_out_p) + ll,
                    np.log(eff_ref_out_p) + cache.ref_out,
                )
            return ll

        def _eval_cohort_grid(fold):
            ll = _fast_nb_logpmf(
                y_ref,
                cache.y_ref_log_fact,
                e_ref * np.exp(mu) * fold,
                alpha_cohort,
            )
            if eff_ref_out_p > 0:
                ll = np.logaddexp(
                    np.log1p(-eff_ref_out_p) + ll,
                    np.log(eff_ref_out_p) + cache.ref_out,
                )
            return ll

        for j, fold in enumerate(folds):
            cohort_ll[cache.has_ref, j] = _eval_cohort_exact(fold)
        if cache.has_contrast:
            for j, fold in enumerate(f_grid):
                cohort_grid_ll[cache.has_ref, j] = _eval_cohort_grid(fold)

    values = np.zeros((b_count, m_count, u_count))
    if np.any(cache.has_ref):
        ref_wt = cache.weights[:, cache.has_ref] * cache.w[:, cache.has_ref]
        ref_rows = np.repeat(np.arange(b_count), np.count_nonzero(cache.has_ref))
        ref_cols = np.tile(cache.markers[cache.has_ref], b_count)
        for j in range(u_count):
            np.add.at(
                values[:, :, j],
                (ref_rows, ref_cols),
                (ref_wt * cohort_ll[cache.has_ref, j]).ravel(),
            )

    if not cache.has_contrast:
        return np.ascontiguousarray(values[:, :, inverse])

    # Estimate smooth segment cohort mean fold f_hat_marker for within-cohort contrast
    state_fold_prior = np.array(
        [model.initial[model.depth_folds == f].sum() for f in folds]
    )
    log_fold_prior = np.log(state_fold_prior)

    def _fast_contrast(fb):
        out = np.empty((b_count, cache.cm_counts.shape[1], u_count))
        for j, fold in enumerate(folds):
            denom = cache.cm_w * fold + (1.0 - cache.cm_w) * fb
            rel_factor = np.where(denom > 0, fold / denom, 1.0)
            ll = _fast_nb_logpmf(
                cache.cm_counts,
                cache.cm_log_fact,
                cache.cm_mean_base * rel_factor,
                alpha,
            )
            if options.outlier_probability > 0:
                ll = np.logaddexp(
                    np.log1p(-options.outlier_probability) + ll,
                    np.log(options.outlier_probability) + cache.bc_out_fast,
                )
            out[:, :, j] = cache.cm_wt * ll
        return out

    usable_markers = np.unique(cache.markers[cache.usable])
    n_um = len(usable_markers)
    um_cohort = np.zeros((n_um, g_f))
    np.add.at(
        um_cohort,
        np.searchsorted(usable_markers, cache.markers[cache.usable]),
        cohort_grid_ll[cache.usable],
    )
    um_contrast = np.zeros((g_f, b_count, n_um, u_count))
    cm_um_idx = np.searchsorted(usable_markers, cache.cm_markers)
    cm_unique = len(cm_um_idx) == len(np.unique(cm_um_idx))
    for jf, fb in enumerate(f_grid):
        c_fb = _fast_contrast(fb)
        if cm_unique:
            um_contrast[jf, :, cm_um_idx, :] = np.swapaxes(c_fb, 0, 1)
        else:
            for b_i in range(b_count):
                np.add.at(um_contrast[jf, b_i], cm_um_idx, c_fb[b_i])

    f_prior = np.full(g_f, (1.0 - model.baseline_probability) / max(1, g_f - 1))
    f_prior[base_idx] = model.baseline_probability
    thetas = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
    valid_hyps = []
    for fb in f_grid:
        hyps = []
        for ua in range(u_count):
            if abs(folds[ua] - fb) <= 0.08:
                hyps.append((ua, ua, 1.0, float(log_fold_prior[ua])))
            for ub in range(ua + 1, u_count):
                for th in thetas:
                    if abs(th * folds[ua] + (1.0 - th) * folds[ub] - fb) <= 0.12:
                        hyps.append(
                            (
                                ua,
                                ub,
                                float(th),
                                float(log_fold_prior[ua] + log_fold_prior[ub]),
                            )
                        )
        valid_hyps.append(hyps)

    chroms = np.asarray(cache.data.grid.chrom)
    positions = 0.5 * (cache.data.grid.start.astype(float) + cache.data.grid.end)
    f_hat_marker = np.ones(m_count)
    for ch in dict.fromkeys(chroms):
        ch_mask = chroms[usable_markers] == ch
        ch_m = usable_markers[ch_mask]
        l_ch = len(ch_m)
        if not l_ch:
            continue
        ch_cohort = um_cohort[ch_mask]
        ch_em = ch_cohort - ch_cohort[:, [base_idx]]
        ch_contrast = um_contrast[:, :, ch_mask, :]
        pref_c = np.concatenate(
            [np.zeros((g_f, b_count, 1, u_count)), np.cumsum(ch_contrast, axis=2)],
            axis=2,
        )
        half_w = min(8, max(2, l_ch // 5))
        idx_vec = np.arange(l_ch)
        s0_vec = np.maximum(0, idx_vec - half_w)
        s1_vec = np.minimum(l_ch, idx_vec + half_w + 1)
        spans = (s1_vec - s0_vec)[:, None]
        sub_scores = np.full((l_ch, g_f), -np.inf)
        for jf, hyps in enumerate(valid_hyps):
            if not hyps:
                continue
            # seg_jf has shape (b_count, l_ch, u_count)
            seg_jf = pref_c[jf][:, s1_vec, :] - pref_c[jf][:, s0_vec, :]
            cand_rows = []
            for ua, ub, th, l_prior in hyps:
                if ua == ub:
                    cand_rows.append(seg_jf[:, :, ua].sum(axis=0) + l_prior)
                else:
                    mix = np.logaddexp(
                        seg_jf[:, :, ua] + np.log(th),
                        seg_jf[:, :, ub] + np.log1p(-th),
                    ).sum(axis=0)
                    cand_rows.append(mix + l_prior)
            sub_scores[:, jf] = logsumexp(np.stack(cand_rows, axis=0), axis=0)
        sub_rate = (sub_scores - sub_scores[:, [base_idx]]) / spans
        ch_em = ch_em + sub_rate

        ch_pos = positions[ch_m]
        dists = np.diff(ch_pos)
        chrom_span = float(ch_pos[-1] - ch_pos[0]) if l_ch > 1 else 0.0
        # Use physical correlation_length_bp on genomic chromosomes; scale down
        # gracefully only on compact synthetic test chromosomes (< 10 Mb).
        eff_corr = (
            model.correlation_length_bp
            if chrom_span >= 10_000_000
            else max(1.0, min(model.correlation_length_bp, chrom_span / 2.5))
        )
        p_reset = -np.expm1(-dists / eff_corr)
        p_stay = 1.0 - p_reset
        f_tr_ch = p_reset[:, None, None] * f_prior[None, None, :] + p_stay[
            :, None, None
        ] * np.eye(g_f)
        with np.errstate(divide="ignore"):
            log_tr_ch = np.log(f_tr_ch)
        post_ch = HMMEngine(log_tr_ch, np.log(f_prior)).infer(ch_em).probabilities
        f_hat_marker[ch_m] = post_ch @ f_grid
        all_ch_m = np.flatnonzero(chroms == ch)
        f_hat_marker[all_ch_m] = np.interp(all_ch_m, ch_m, f_hat_marker[ch_m])

    # Evaluate exact PLN / NB within-cohort contrast at f_hat_marker
    cm_fhat = f_hat_marker[cache.cm_markers][None, :]
    med_scale = 1.0 / np.sqrt(1.0 + alpha) if model.depth_family == "pln" else 1.0
    inlier_base = cache.cm_mean_base * med_scale
    cm_rows = np.repeat(np.arange(b_count), cache.cm_counts.shape[1])
    cm_cols = np.tile(cache.cm_markers, b_count)
    for j, fold in enumerate(folds):
        denom = cache.cm_w * fold + (1.0 - cache.cm_w) * cm_fhat
        rel_factor = np.where(denom > 0, fold / denom, 1.0)
        rate = inlier_base * rel_factor
        if model.depth_family == "pln":
            ll = poilog_logpmf(
                cache.cm_counts, rate, sigma, threads=options.likelihood_threads
            )
        else:
            ll = nb_logpmf(cache.cm_counts, rate, alpha)
        if options.outlier_probability > 0:
            ll = np.logaddexp(
                np.log1p(-options.outlier_probability) + ll,
                np.log(options.outlier_probability) + cache.bc_out,
            )
        np.add.at(values[:, :, j], (cm_rows, cm_cols), (cache.cm_wt * ll).ravel())

    return np.ascontiguousarray(values[:, :, inverse])
