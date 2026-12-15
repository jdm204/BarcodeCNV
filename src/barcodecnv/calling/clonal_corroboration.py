"""Per-entity ancestral corroboration and Bayesian shared-vs-exception scoring."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from ..core.numerics.clonal_hmm import ClonalState
from ..core.numerics.distributions import bb_ase_logpmf as _bb_ase_logpmf
from ..core.numerics.distributions import bb_phased_pair_ll as _bb_phased_pair_ll
from ..core.numerics.distributions import callable_loh_loglik as _callable_loh_loglik
from ..core.numerics.distributions import nb_invert_detection as _nb_invert_detection
from ..core.numerics.distributions import student_t_ll as _student_t_ll
from ..core.numerics.distributions import trunc_norm_ll as _trunc_norm_ll
from ..core.numerics.quadrature_rules import beta_uniform_quadrature


def _ancestral_bayes_factor(
    ll_entity: np.ndarray, k_state: int, log_init: np.ndarray
) -> tuple[float, int, int, int]:
    """Compare universal shared state ``k_state`` vs shared background with exceptions.

    Under ``H_shared``, all ``E`` barcodes share ``k_state``. Under
    ``H_exception``, a shared background ``k_state`` has an unknown fraction
    ``f ~ Beta(1, 1)`` of exception barcodes drawing an alternative state
    ``j != k_state`` (weighted by normalized ``log_init[j]``), conditioned on
    at least one exception. This avoids charging ``log_init[k_state]`` ``E``
    times against the agreeing barcodes in large cohorts.

    Parameters
    ----------
    ll_entity : ndarray of shape (E, K)
        Per-entity segment log-likelihoods across all ``K`` HMM states.
    k_state : int
        Index of the proposed clonal state.
    log_init : ndarray of shape (K,)
        Normalized log prior weights over states.

    Returns
    -------
    ancestral_log_bf, n_informative, n_supporting, n_conflicting
    """
    n_ent, k_states = ll_entity.shape
    if n_ent < 2 or k_states < 2:
        return float("nan"), 0, 0, 0

    thr_supp = float(np.log(3.0))
    thr_conf = float(np.log(10.0))
    n_info = 0
    n_supp = 0
    n_conf = 0
    for e in range(n_ent):
        row = ll_entity[e]
        ll_k = float(row[k_state])
        others = np.delete(row, k_state)
        ll_best_other = float(np.max(others)) if len(others) else -np.inf
        lr = ll_k - ll_best_other
        span = float(np.max(row) - np.min(row))
        if abs(lr) >= thr_supp or span >= 2.0:
            n_info += 1
        if lr >= thr_supp:
            n_supp += 1
        elif lr <= -thr_conf:
            n_conf += 1

    # Shared ancestral model: all E entities share the proposed state k_state.
    a = ll_entity[:, k_state].astype(np.float64)
    ll_shared = float(np.sum(a))

    # Alternative-state marginal log-likelihood per entity (given exception != k_state).
    alt_idx = np.array([j for j in range(k_states) if j != k_state], dtype=np.int64)
    log_alt_prior = log_init[alt_idx] - float(logsumexp(log_init[alt_idx]))
    b = logsumexp(ll_entity[:, alt_idx] + log_alt_prior[None, :], axis=1)

    # Exact Gauss-Legendre integration over exception frequency f ~ Beta(1, 1)
    # conditioned on at least one exception (P(>=1 exception) = E / (E + 1)).
    f_grid, lw_grid = beta_uniform_quadrature(n_ent)
    diff_ba = b - a
    lse_diff = float(logsumexp(diff_ba))

    log_ex_nodes = np.empty(len(f_grid), dtype=np.float64)
    for qi, fq in enumerate(f_grid):
        lf = float(np.log(fq))
        l1mf = float(np.log1p(-fq))
        log_tot = float(np.sum(np.logaddexp(l1mf + a, lf + b)))
        log_none = n_ent * l1mf + ll_shared
        gap = log_none - log_tot
        if gap < -1e-12:
            log_ex_nodes[qi] = log_tot + float(np.log(-np.expm1(gap)))
        else:
            # First-order exact asymptotic when all entities unanimously favour k_state.
            log_ex_nodes[qi] = log_none + (lf - l1mf) + lse_diff

    log_p_at_least_one = float(np.log(n_ent / float(n_ent + 1)))
    ll_exception = float(logsumexp(log_ex_nodes + lw_grid)) - log_p_at_least_one
    return float(ll_shared - ll_exception), n_info, n_supp, n_conf


@dataclass(frozen=True)
class _EntityExpressionTracks:
    ent_u: np.ndarray
    ent_det: np.ndarray
    ent_u_min: np.ndarray
    ent_mu: np.ndarray
    ent_ref_shift: np.ndarray
    ent_use_nb: np.ndarray


def _build_entity_expression_tracks(
    *,
    expr,
    ent_cols: list[np.ndarray],
    act_idx: np.ndarray,
    a_auto: np.ndarray,
    a_u: np.ndarray,
    r_hat: float,
    mu0: float,
    use_shrunk_ref: bool,
    u_pred: np.ndarray,
    has_ref: np.ndarray,
    min_cell_fraction: float,
) -> _EntityExpressionTracks:
    """Precompute per-entity NB-inverted detection tracks matching the pooled HMM."""
    n_ent = len(ent_cols)
    n_act = len(act_idx)
    expr_csc = expr.tocsc()
    ent_u = np.full((n_ent, n_act), np.nan, dtype=np.float64)
    ent_det = np.zeros((n_ent, n_act), dtype=bool)
    ent_u_min = np.full(n_ent, np.nan, dtype=np.float64)
    ent_mu = np.full(n_ent, mu0, dtype=np.float64)
    ent_ref_shift = np.zeros(n_ent, dtype=np.float64)
    ent_use_nb = np.zeros(n_ent, dtype=bool)

    for ei, cols in enumerate(ent_cols):
        nc = len(cols)
        if nc == 0:
            continue
        sub_x = expr_csc[:, cols]
        if nc >= 10:
            det_cnt = np.asarray((sub_x > 0).sum(axis=1), dtype=np.float64).ravel()[
                act_idx
            ]
            frac_e = det_cnt / float(nc)
            min_f_e = max(float(min_cell_fraction), 1.0 / float(nc))
            det_m = frac_e >= min_f_e
            if int((det_m & a_auto).sum()) < 15:
                continue
            _, u_e = _nb_invert_detection(frac_e[det_m], r_hat, nc)
            u_min_e = float(np.log(r_hat * ((1.0 - min_f_e) ** (-1.0 / r_hat) - 1.0)))
            ent_u[ei, det_m] = u_e
            ent_det[ei] = det_m
            ent_u_min[ei] = u_min_e
            auto_det = det_m & a_auto
            ent_mu[ei] = mu0 + float(np.median(ent_u[ei, auto_det] - a_u[auto_det]))
            if use_shrunk_ref and np.any(auto_det & has_ref):
                m_r = auto_det & has_ref
                ent_ref_shift[ei] = float(np.median(ent_u[ei, m_r] - u_pred[m_r]))
            ent_use_nb[ei] = True
        else:
            umi_e = np.asarray(sub_x.sum(axis=1), dtype=np.float64).ravel()[act_idx]
            pos_m = umi_e > 0
            if int((pos_m & a_auto).sum()) < 15:
                continue
            ent_u[ei, pos_m] = np.log(umi_e[pos_m] / float(nc))
            ent_det[ei] = pos_m
            auto_pos = pos_m & a_auto
            ent_mu[ei] = float(np.median(ent_u[ei, auto_pos]))
            if use_shrunk_ref and np.any(auto_pos & has_ref):
                m_r = auto_pos & has_ref
                ent_ref_shift[ei] = float(np.median(ent_u[ei, m_r] - u_pred[m_r]))

    return _EntityExpressionTracks(
        ent_u=ent_u,
        ent_det=ent_det,
        ent_u_min=ent_u_min,
        ent_mu=ent_mu,
        ent_ref_shift=ent_ref_shift,
        ent_use_nb=ent_use_nb,
    )


def _score_segment_entity_expression(
    *,
    ll_entity: np.ndarray,
    sl: np.ndarray,
    tracks: _EntityExpressionTracks,
    log_folds: np.ndarray,
    sig0: float,
    use_shrunk_ref: bool,
    u_pred: np.ndarray,
    has_ref: np.ndarray,
    sig_res_eff: float,
    df_t: float,
    w_ref: float,
) -> None:
    """Add per-entity NB-detection or small-entity Student-t log-likelihoods in place."""
    n_ent, k_states = ll_entity.shape
    for ei in range(n_ent):
        sl_d = sl[tracks.ent_det[ei, sl]]
        if len(sl_d) == 0:
            continue
        u_seg = tracks.ent_u[ei, sl_d]
        mu_e = float(tracks.ent_mu[ei])
        if tracks.ent_use_nb[ei]:
            u_min_e = float(tracks.ent_u_min[ei])
            if use_shrunk_ref:
                hr = has_ref[sl_d]
                sh = float(tracks.ent_ref_shift[ei])
                for k in range(k_states):
                    lf = float(log_folds[k])
                    tot_ll = 0.0
                    if np.any(hr):
                        tot_ll += w_ref * float(
                            np.sum(
                                _student_t_ll(
                                    u_seg[hr] - (u_pred[sl_d[hr]] + sh + lf),
                                    sig_res_eff,
                                    df=df_t,
                                )
                            )
                        )
                    if np.any(~hr):
                        tot_ll += float(
                            np.sum(_trunc_norm_ll(u_seg[~hr], mu_e, sig0, u_min_e, lf))
                        )
                    ll_entity[ei, k] += tot_ll
            else:
                for k in range(k_states):
                    ll_entity[ei, k] += float(
                        np.sum(
                            _trunc_norm_ll(
                                u_seg, mu_e, sig0, u_min_e, float(log_folds[k])
                            )
                        )
                    )
        else:
            for k in range(k_states):
                ll_entity[ei, k] += 0.5 * float(
                    np.sum(
                        _student_t_ll(
                            u_seg - (mu_e + float(log_folds[k])),
                            max(sig0, 0.5),
                            df=df_t,
                        )
                    )
                )


def _score_segment_entity_alleles(
    *,
    ll_entity: np.ndarray,
    sl: np.ndarray,
    ph_seg: np.ndarray,
    k_state: int,
    h1_csc,
    h2_csc,
    ent_cols: list[np.ndarray],
    has_rep: np.ndarray,
    rep_snp_idx: np.ndarray,
    thetas: np.ndarray,
    conc: float,
    p_ase: float,
    lin: float,
    lout: float,
) -> tuple[bool, np.ndarray | None, np.ndarray]:
    """Score per-entity phased alleles, separating mirrored orientation for asymmetric states."""
    n_ent, k_states = ll_entity.shape
    ll_mirror_al = np.zeros(n_ent, dtype=np.float64)
    rep_mask = has_rep[sl]
    if not np.any(rep_mask):
        return False, None, ll_mirror_al

    sl_rep = sl[rep_mask]
    snp_ids = rep_snp_idx[sl_rep]
    ph_rep = ph_seg[rep_mask]
    h1_sub = h1_csc[snp_ids, :]
    h2_sub = h2_csc[snp_ids, :]
    is_asym_target = abs(float(thetas[k_state]) - 0.5) > 1e-6
    target_l0 = np.zeros(n_ent, dtype=np.float64)
    target_l1 = np.zeros(n_ent, dtype=np.float64)
    has_any_al = False
    for ei, cols in enumerate(ent_cols):
        if len(cols) == 0:
            continue
        a1 = np.asarray(h1_sub[:, cols].sum(axis=1), dtype=np.float64).ravel()
        a2 = np.asarray(h2_sub[:, cols].sum(axis=1), dtype=np.float64).ravel()
        n_r = a1 + a2
        keep = n_r >= 2.0
        if not np.any(keep):
            continue
        has_any_al = True
        k_o0 = np.where(ph_rep[keep] == 0, a1[keep], a2[keep])
        n_k = n_r[keep]
        k_o1 = n_k - k_o0
        ll_ase = _bb_ase_logpmf(k_o0, n_k)
        for k in range(k_states):
            l0, l1 = _bb_phased_pair_ll(
                k_o0,
                k_o1,
                n_k,
                float(thetas[k]),
                conc,
                p_ase,
                lin,
                lout,
                ll_ase,
            )
            s0 = float(np.sum(l0))
            s1 = float(np.sum(l1))
            if is_asym_target and k == k_state:
                target_l0[ei] = s0
                target_l1[ei] = s1
            else:
                ll_entity[ei, k] += float(
                    np.logaddexp(s0 - np.log(2.0), s1 - np.log(2.0))
                )
    if is_asym_target and has_any_al:
        if float(np.sum(target_l0)) >= float(np.sum(target_l1)):
            ll_entity[:, k_state] += target_l0
            return True, target_l0, target_l1
        ll_entity[:, k_state] += target_l1
        return True, target_l1, target_l0
    return False, None, ll_mirror_al


def _score_segment_entity_callable_loh(
    *,
    ll_entity: np.ndarray,
    sl: np.ndarray,
    ma_ref_csc,
    ma_alt_csc,
    gene_ma_rows: list[np.ndarray],
    ent_cols: list[np.ndarray],
    is_loh: np.ndarray,
    min_bc_call_dp: int,
    max_c: int,
    q_site_het: float,
    q_site_loh: float,
) -> None:
    """Add per-entity callable-site homozygosity/heterozygosity log-likelihoods."""
    k_states = ll_entity.shape[1]
    seg_rows_list = [gene_ma_rows[int(g)] for g in sl if len(gene_ma_rows[int(g)])]
    if not seg_rows_list:
        return
    flat_rows = np.concatenate(seg_rows_list)
    flat_g = np.concatenate(
        [
            np.full(len(arr), idx_g, dtype=np.int64)
            for idx_g, arr in enumerate(seg_rows_list)
        ]
    )
    n_g_seg = len(seg_rows_list)
    r_sub = ma_ref_csc[flat_rows, :]
    a_sub = ma_alt_csc[flat_rows, :]
    for ei, cols in enumerate(ent_cols):
        if len(cols) == 0:
            continue
        re_ = np.asarray(r_sub[:, cols].sum(axis=1), dtype=np.int64).ravel()
        ae_ = np.asarray(a_sub[:, cols].sum(axis=1), dtype=np.int64).ravel()
        dp_ = re_ + ae_
        call_m = dp_ >= min_bc_call_dp
        if not np.any(call_m):
            continue
        g_call = flat_g[call_m]
        minor = np.minimum(re_[call_m], ae_[call_m])
        het_m = (minor >= 2) & (minor >= 0.08 * dp_[call_m])
        c_g = np.bincount(g_call, minlength=n_g_seg)
        h_g = np.bincount(g_call[het_m], minlength=n_g_seg)
        c_eff_e = np.minimum(c_g, max_c).astype(np.float64)
        y_e = (h_g > 0).astype(np.float64)
        ll_het_e = float(np.sum(_callable_loh_loglik(c_eff_e, y_e, q_site_het)))
        ll_loh_e = float(np.sum(_callable_loh_loglik(c_eff_e, y_e, q_site_loh)))
        for k in range(k_states):
            ll_entity[ei, k] += ll_loh_e if is_loh[k] else ll_het_e


def _corroborate_segments_across_entities(
    *,
    expr,
    h1,
    h2,
    measured_alleles,
    entity_labels: np.ndarray,
    act_idx: np.ndarray,
    a_auto: np.ndarray,
    a_u: np.ndarray,
    r_hat: float,
    mu0: float,
    sig0: float,
    rep_snp_idx: np.ndarray,
    has_rep: np.ndarray,
    gene_ma_rows: list[np.ndarray] | None,
    loh_density_mode: str,
    q_site_het: float,
    q_site_loh: float,
    use_shrunk_ref: bool,
    u_pred: np.ndarray,
    has_ref: np.ndarray,
    sig_res_eff: float,
    seg_records: list[dict],
    seg_slices: list[np.ndarray],
    seg_phase_paths: list[np.ndarray],
    states: tuple[ClonalState, ...],
    base_ploidy: float,
    dual: bool,
    options,
    min_cell_fraction: float | None = None,
) -> None:
    """Populate per-barcode/clone ancestral corroboration fields on ``seg_records``."""
    uniq_ent = list(dict.fromkeys(entity_labels.tolist()))
    n_ent = len(uniq_ent)
    k_states = len(states)
    folds = np.array([s.copy_number / base_ploidy for s in states], dtype=np.float64)
    log_folds = np.log(folds)
    thetas = np.array([s.theta_major for s in states], dtype=np.float64)
    is_loh = np.array([s.is_loh for s in states], dtype=bool)
    log_init = np.log(np.array([s.init_weight for s in states], dtype=np.float64))
    log_init -= float(logsumexp(log_init))

    if n_ent < 2:
        for rec in seg_records:
            rec["n_barcodes_informative"] = 0
            rec["n_barcodes_supporting"] = 0
            rec["n_barcodes_conflicting"] = 0
            rec["ancestral_log_bf"] = float("nan")
            rec["corroboration_status"] = "unassessed"
            rec["ancestral_supported"] = False
        return

    ent_cols = [np.flatnonzero(entity_labels == e) for e in uniq_ent]
    tracks = _build_entity_expression_tracks(
        expr=expr,
        ent_cols=ent_cols,
        act_idx=act_idx,
        a_auto=a_auto,
        a_u=a_u,
        r_hat=r_hat,
        mu0=mu0,
        use_shrunk_ref=use_shrunk_ref,
        u_pred=u_pred,
        has_ref=has_ref,
        min_cell_fraction=float(
            min_cell_fraction
            if min_cell_fraction is not None
            else (
                options.min_cell_fraction
                if options.min_cell_fraction is not None
                else 0.10
            )
        ),
    )

    h1_csc = h1.tocsc() if (dual and h1.shape[0] > 0) else None
    h2_csc = h2.tocsc() if (dual and h2.shape[0] > 0) else None
    use_ma_loh = (
        dual and loh_density_mode == "measured_alleles" and measured_alleles is not None
    )
    ma_ref_csc = measured_alleles.ref.tocsc() if use_ma_loh else None
    ma_alt_csc = measured_alleles.alt.tocsc() if use_ma_loh else None

    p_ase = float(options.ase_outlier_probability)
    conc = float(options.allele_concentration)
    lin = float(np.log1p(-p_ase)) if p_ase > 0 else 0.0
    lout = float(np.log(p_ase)) if p_ase > 0 else -np.inf
    df_t = float(options.ref_student_df)
    w_ref = float(options.ref_expression_weight)
    min_bc_call_dp = min(8, int(options.min_callable_site_depth))
    max_c = int(options.max_callable_sites_per_gene)
    state_to_idx = {s.label: idx for idx, s in enumerate(states)}

    for rec, sl, ph_seg in zip(seg_records, seg_slices, seg_phase_paths):
        k_state = state_to_idx[rec["state"]]
        ll_entity = np.zeros((n_ent, k_states), dtype=np.float64)

        _score_segment_entity_expression(
            ll_entity=ll_entity,
            sl=sl,
            tracks=tracks,
            log_folds=log_folds,
            sig0=sig0,
            use_shrunk_ref=use_shrunk_ref,
            u_pred=u_pred,
            has_ref=has_ref,
            sig_res_eff=sig_res_eff,
            df_t=df_t,
            w_ref=w_ref,
        )

        use_mirror_state = False
        target_al = None
        ll_mirror_al = np.zeros(n_ent, dtype=np.float64)
        if dual and h1_csc is not None and h2_csc is not None:
            use_mirror_state, target_al, ll_mirror_al = _score_segment_entity_alleles(
                ll_entity=ll_entity,
                sl=sl,
                ph_seg=ph_seg,
                k_state=k_state,
                h1_csc=h1_csc,
                h2_csc=h2_csc,
                ent_cols=ent_cols,
                has_rep=has_rep,
                rep_snp_idx=rep_snp_idx,
                thetas=thetas,
                conc=conc,
                p_ase=p_ase,
                lin=lin,
                lout=lout,
            )

        if (
            use_ma_loh
            and ma_ref_csc is not None
            and ma_alt_csc is not None
            and gene_ma_rows is not None
        ):
            _score_segment_entity_callable_loh(
                ll_entity=ll_entity,
                sl=sl,
                ma_ref_csc=ma_ref_csc,
                ma_alt_csc=ma_alt_csc,
                gene_ma_rows=gene_ma_rows,
                ent_cols=ent_cols,
                is_loh=is_loh,
                min_bc_call_dp=min_bc_call_dp,
                max_c=max_c,
                q_site_het=q_site_het,
                q_site_loh=q_site_loh,
            )

        if use_mirror_state and target_al is not None:
            mirror_col = (ll_entity[:, k_state] - target_al) + ll_mirror_al
            ll_bf_mat = np.column_stack([ll_entity, mirror_col])
            log_init_bf = np.empty(k_states + 1, dtype=np.float64)
            log_init_bf[:k_states] = log_init
            half_k = float(log_init[k_state]) - np.log(2.0)
            log_init_bf[k_state] = half_k
            log_init_bf[k_states] = half_k
            anc_bf, n_info, n_supp, n_conf = _ancestral_bayes_factor(
                ll_bf_mat, k_state, log_init_bf
            )
        else:
            anc_bf, n_info, n_supp, n_conf = _ancestral_bayes_factor(
                ll_entity, k_state, log_init
            )
        if n_info < 2:
            corrob_status = "unassessed"
            anc_ok = False
        elif np.isfinite(anc_bf) and anc_bf >= 0.0 and n_supp > n_conf:
            corrob_status = "supported"
            anc_ok = True
        else:
            corrob_status = "rejected"
            anc_ok = False
        rec["n_barcodes_informative"] = int(n_info)
        rec["n_barcodes_supporting"] = int(n_supp)
        rec["n_barcodes_conflicting"] = int(n_conf)
        rec["ancestral_log_bf"] = float(anc_bf)
        rec["corroboration_status"] = corrob_status
        rec["ancestral_supported"] = bool(anc_ok)
