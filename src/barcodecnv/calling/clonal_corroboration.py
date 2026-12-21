"""Per-entity ancestral corroboration and Bayesian shared-vs-exception scoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.special import logsumexp

from ..core.numerics.clonal_emissions import ancestral_bayes_factor
from ..core.numerics.clonal_hmm import ClonalState
from ..core.numerics.distributions import bb_ase_logpmf as _bb_ase_logpmf
from ..core.numerics.distributions import bb_phased_pair_ll as _bb_phased_pair_ll
from ..core.numerics.distributions import callable_loh_loglik as _callable_loh_loglik
from ..core.numerics.distributions import nb_invert_detection as _nb_invert_detection
from ..core.numerics.distributions import student_t_ll as _student_t_ll
from ..core.numerics.distributions import trunc_norm_ll as _trunc_norm_ll

if TYPE_CHECKING:
    from .clonal_hmm import ClonalHMMOptions, _ClonalTrackContext


@dataclass(frozen=True)
class ClonalSegmentation:
    """Selected ploidy and state catalogue with aligned segment records and paths."""

    ploidy: float
    states: tuple[ClonalState, ...]
    rows: list[dict]
    slices: list[np.ndarray]
    phases: list[np.ndarray]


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


def corroborate_clonal_segments(
    ctx: _ClonalTrackContext, fit: ClonalSegmentation, options: ClonalHMMOptions
) -> None:
    """Annotate the selected rows with cross-barcode support for ancestral states."""
    states = fit.states
    entity_labels = np.asarray(ctx.bundle.barcode_labels)
    h1, h2 = ctx.bundle.h1, ctx.bundle.h2
    loh, ref = ctx.loh, ctx.shrunk_ref
    measured_alleles = loh.measured_alleles
    q_site_het = loh.q_site_het if np.isfinite(loh.q_site_het) else 0.25
    q_site_loh = loh.q_site_loh if np.isfinite(loh.q_site_loh) else 0.03
    sig_res_eff = (
        ref.sig_res_eff
        if np.isfinite(ref.sig_res_eff)
        else float(options.min_ref_residual_scale)
    )
    uniq_ent = list(dict.fromkeys(entity_labels.tolist()))
    n_ent = len(uniq_ent)
    k_states = len(states)
    folds = np.array([s.copy_number / fit.ploidy for s in states], dtype=np.float64)
    log_folds = np.log(folds)
    thetas = np.array([s.theta_major for s in states], dtype=np.float64)
    is_loh = np.array([s.is_loh for s in states], dtype=bool)
    log_init = np.log(np.array([s.init_weight for s in states], dtype=np.float64))
    log_init -= float(logsumexp(log_init))

    if n_ent < 2:
        for rec in fit.rows:
            rec["n_barcodes_informative"] = 0
            rec["n_barcodes_supporting"] = 0
            rec["n_barcodes_conflicting"] = 0
            rec["ancestral_log_bf"] = float("nan")
            rec["corroboration_status"] = "unassessed"
            rec["ancestral_supported"] = False
        return

    ent_cols = [np.flatnonzero(entity_labels == e) for e in uniq_ent]
    tracks = _build_entity_expression_tracks(
        expr=ctx.expr,
        ent_cols=ent_cols,
        act_idx=ctx.act_idx,
        a_auto=ctx.a_auto,
        a_u=ctx.a_u,
        r_hat=ctx.r_hat,
        mu0=ctx.mu0,
        use_shrunk_ref=ref.use_shrunk_ref,
        u_pred=ref.u_pred,
        has_ref=ref.has_ref,
        min_cell_fraction=ctx.min_cell_fraction,
    )

    h1_csc = h1.tocsc() if (ctx.dual and h1.shape[0] > 0) else None
    h2_csc = h2.tocsc() if (ctx.dual and h2.shape[0] > 0) else None
    use_ma_loh = (
        ctx.dual
        and loh.loh_density_mode == "measured_alleles"
        and measured_alleles is not None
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

    for rec, sl, ph_seg in zip(fit.rows, fit.slices, fit.phases, strict=True):
        k_state = state_to_idx[rec["state"]]
        ll_entity = np.zeros((n_ent, k_states), dtype=np.float64)

        _score_segment_entity_expression(
            ll_entity=ll_entity,
            sl=sl,
            tracks=tracks,
            log_folds=log_folds,
            sig0=ctx.sig0,
            use_shrunk_ref=ref.use_shrunk_ref,
            u_pred=ref.u_pred,
            has_ref=ref.has_ref,
            sig_res_eff=sig_res_eff,
            df_t=df_t,
            w_ref=w_ref,
        )

        use_mirror_state = False
        target_al = None
        ll_mirror_al = np.zeros(n_ent, dtype=np.float64)
        if ctx.dual and h1_csc is not None and h2_csc is not None:
            use_mirror_state, target_al, ll_mirror_al = _score_segment_entity_alleles(
                ll_entity=ll_entity,
                sl=sl,
                ph_seg=ph_seg,
                k_state=k_state,
                h1_csc=h1_csc,
                h2_csc=h2_csc,
                ent_cols=ent_cols,
                has_rep=ctx.alleles.has_rep,
                rep_snp_idx=ctx.alleles.rep_snp_idx,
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
            and loh.gene_ma_rows is not None
        ):
            _score_segment_entity_callable_loh(
                ll_entity=ll_entity,
                sl=sl,
                ma_ref_csc=ma_ref_csc,
                ma_alt_csc=ma_alt_csc,
                gene_ma_rows=loh.gene_ma_rows,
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
            anc_bf, n_info, n_supp, n_conf = ancestral_bayes_factor(
                ll_bf_mat, k_state, log_init_bf
            )
        else:
            anc_bf, n_info, n_supp, n_conf = ancestral_bayes_factor(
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
