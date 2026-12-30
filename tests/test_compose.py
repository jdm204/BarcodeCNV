"""Tests for compose_clone_states, Stage-2 clonal anchoring, and clonal fill gating."""

import matplotlib
import numpy as np
import pandas as pd
import pytest
from _helpers import _synthetic_clonal_hmm_bundle, _synthetic_subclonal_dual_calls

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import barcodecnv as bcnv
from barcodecnv import api
from barcodecnv.calling.model import HaplotypeCNModel1, Parameters
from barcodecnv.prep.evidence import prepared_from_bundle


def test_compose_clone_states_fills_disjoint_clonal_and_keeps_subclonal():
    from barcodecnv.prep.evidence import with_self_reference

    # Build a synthetic self-referenced dual cohort with 2 clones that differ on chr1
    # while sharing clonal chr2..chr6 baseline.
    calls_gain = _synthetic_subclonal_dual_calls()
    prep_self = with_self_reference(calls_gain.prepared)
    calls_self = api.fit_shared_boundaries(
        prep_self,
        model=HaplotypeCNModel1(),
        parameters=Parameters(alpha=0.05, mu=0.0, allele_logit_bias=0.0),
        options=api.SharedBoundaryOptions(centromeres=(), boundary_penalty=30.0),
    )
    grouping = bcnv.group_clones(
        calls_self,
        options=api.SubclonalMixtureOptions(
            nuisance=api.SegmentNuisanceOptions(
                rna_drift_sd=0.055, reference_bias_sd=0.20
            ),
        ),
    )
    raw_cs = bcnv.call_clone_states(grouping)
    raw_tbl = raw_cs.table()
    # Under self-reference, clonal (non-varying) regions are suppressed (state is None)
    assert raw_tbl["state"].isna().any()
    assert raw_tbl["state"].notna().any()

    composed = bcnv.compose_clone_states(grouping)
    assert isinstance(composed, bcnv.ComposedCloneStatesResult)
    ctbl = composed.table()
    assert len(ctbl) >= len(raw_tbl)
    assert (ctbl["call_source"] == "subclonal").sum() == raw_tbl["state"].notna().sum()
    assert (ctbl["call_source"] == "clonal_hmm").sum() >= raw_tbl["state"].isna().sum()
    assert ctbl["state"].notna().all()
    assert ctbl["clonal_background"].notna().all()

    # Subclonal rows on diploid (f=1.0) background keep their exact state untouched
    sub_ctbl = ctbl[ctbl["call_source"] == "subclonal"]
    sub_raw = raw_tbl[raw_tbl["state"].notna()]
    assert (sub_ctbl["state"].values == sub_raw["state"].values).all()

    fig = composed.plot()
    assert fig is not None
    plt.close(fig)


def test_final_variation_controls_reporting_independently_of_tree_resets(tmp_path):
    from dataclasses import replace

    from barcodecnv.prep.evidence import with_self_reference

    calls_gain = _synthetic_subclonal_dual_calls()
    prep_self = with_self_reference(calls_gain.prepared)
    calls_self = api.fit_shared_boundaries(
        prep_self,
        model=HaplotypeCNModel1(),
        parameters=Parameters(alpha=0.05, mu=0.0, allele_logit_bias=0.0),
        options=api.SharedBoundaryOptions(centromeres=(), boundary_penalty=30.0),
    )
    grouping = bcnv.group_clones(
        calls_self,
        options=api.SubclonalMixtureOptions(
            nuisance=api.SegmentNuisanceOptions(
                rna_drift_sd=0.055, reference_bias_sd=0.20
            ),
        ),
    )
    n_segs = len(grouping.calls.segments)
    for reset in (0.01, 0.99):
        meta = dict(grouping.metadata, segment_subclonal_probability=[reset] * n_segs)
        fit = replace(grouping, metadata=meta)
        states = bcnv.call_clone_states(fit)
        ids = set(states.subclonal_region_ids())
        assert 0 < len(ids) < n_segs
        assert ids == set(states.table().dropna(subset=["state"]).region_id)
        assert ids == set(fit.subclonal_states_table().region_id)
        composed = bcnv.compose_clone_states(states).table()
        assert ids == set(
            composed.loc[composed.call_source == "subclonal", "segment_region_id"]
        )
        if reset == 0.01:
            expected = ids
        else:
            assert ids == expected

    dest = tmp_path / "saved"
    fit.save(dest, plots=False)
    assert ids == set(pd.read_table(dest / "subclonal_states.tsv").region_id)
    assert ids == set(bcnv.load_result(dest).subclonal_states_table().region_id)

    excluded = [0.99] * n_segs
    for rid in ids:
        excluded[int(rid[1:]) - 1] = None
    fit = replace(
        grouping,
        metadata=dict(grouping.metadata, segment_subclonal_probability=excluded),
    )
    assert fit.subclonal_states_table().empty
    assert fit.call_clone_states().table().state.isna().all()


def test_compose_clone_states_loh_conflict_veto_and_opt_in_uncertainty():
    from dataclasses import replace

    from barcodecnv.prep.evidence import with_self_reference

    calls_gain = _synthetic_subclonal_dual_calls()
    prep_self = with_self_reference(calls_gain.prepared)
    calls_self = api.fit_shared_boundaries(
        prep_self,
        model=HaplotypeCNModel1(),
        parameters=Parameters(alpha=0.05, mu=0.0, allele_logit_bias=0.0),
        options=api.SharedBoundaryOptions(centromeres=(), boundary_penalty=30.0),
    )
    grouping = bcnv.group_clones(
        calls_self,
        options=api.SubclonalMixtureOptions(
            nuisance=api.SegmentNuisanceOptions(
                rna_drift_sd=0.055, reference_bias_sd=0.20
            ),
        ),
    )
    c_segs = pd.DataFrame(
        [
            dict(
                chromosome="chr1",
                start=1,
                end=20_000_000,
                mb=20.0,
                n_active_genes=32,
                state="2+0",
                copy_number=2.0,
                expected_fold=1.0,
                obs_dosage=1.0,
                het_gene_fraction=0.05,
                n_allele_genes=0,
                posterior_support=0.88,
                is_baseline=False,
                ancestral_supported=True,
                allelic_status="resolved",
                caveat="",
            )
        ]
    )
    fake_prof = bcnv.ClonalProfileResult(
        segments=c_segs,
        ploidy=2.0,
        ploidy_log_evidence={2.0: 0.0},
        kind="dual",
        metadata={"reference_mode": "reference_free"},
    )

    # 1. Default enforce_clonal_loh=False preserves states and flags decisive LOH conflict
    comp_default = bcnv.compose_clone_states(grouping, clonal_profile=fake_prof)
    assert comp_default.metadata["enforce_clonal_loh"] is False
    chr1_def = comp_default.table()
    chr1_def = chr1_def[
        (chr1_def["chromosome"] == "chr1") & (chr1_def["call_source"] == "subclonal")
    ]
    assert len(chr1_def) == 2
    assert (chr1_def["raw_loh_mass"] < 1e-10).all()
    assert chr1_def["loh_conflict"].all()
    assert not chr1_def["loh_conditioned"].any()
    assert not any(str(st).endswith("+0") for st in chr1_def["state"])

    # 2. Even with enforce_clonal_loh=True, decisive counterevidence (raw_loh_mass << 1e-3)
    #    vetoes LOH forcing rather than producing a forced support=1.0 call!
    comp_optin = bcnv.compose_clone_states(
        grouping, clonal_profile=fake_prof, enforce_clonal_loh=True
    )
    chr1_opt = comp_optin.table()
    chr1_opt = chr1_opt[
        (chr1_opt["chromosome"] == "chr1") & (chr1_opt["call_source"] == "subclonal")
    ]
    assert comp_optin.metadata["n_rows_loh_conditioned"] == 0
    assert comp_optin.metadata["n_rows_loh_conflicts"] == len(chr1_opt)
    assert chr1_opt["loh_conflict"].all()
    assert not any(str(st).endswith("+0") for st in chr1_opt["state"])

    # 3. Positive control: LOH-compatible clone (substantial raw_loh_mass) with
    #    ancestral_supported=True applies conditioning AND propagates clonal uncertainty (< 1.0)
    raw_cs = bcnv.call_clone_states(grouping)
    probs = raw_cs.probabilities.copy()
    labels = list(raw_cs.state_labels)
    idx_10 = labels.index("1+0")
    idx_20 = labels.index("2+0")
    idx_11 = labels.index("1+1")
    # Distinct non-LOH winners keep the region subclonal at equal LOH mass.
    probs[:, 0, :] = 0.0
    probs[0, 0, idx_11] = 0.60
    probs[1, 0, labels.index("2+1")] = 0.60
    probs[:, 0, idx_20] = 0.35
    probs[:, 0, idx_10] = 0.05
    cs_compat = replace(raw_cs, probabilities=probs)

    comp_compat = bcnv.compose_clone_states(
        cs_compat,
        clonal_profile=fake_prof,
        anchor_subclonal_to_clonal=False,
        enforce_clonal_loh=True,
    )
    chr1_c = comp_compat.table()
    chr1_c = chr1_c[
        (chr1_c["chromosome"] == "chr1") & (chr1_c["call_source"] == "subclonal")
    ]
    assert len(chr1_c) == 2
    assert comp_compat.metadata["n_rows_loh_conditioned"] == len(chr1_c)
    assert not chr1_c["loh_conflict"].any()
    assert np.allclose(chr1_c["raw_loh_mass"], 0.40)
    assert all(str(st) == "2+0" for st in chr1_c["state"])
    # Expected propagated support: 0.88 * (0.35 / 0.40) + 0.12 * 0.35 = 0.812 (< 1.0!)
    assert np.allclose(
        chr1_c["conditional_support"], 0.88 * (0.35 / 0.40) + 0.12 * 0.35
    )


def test_exact_half_open_partition_breakpoint_rescore_and_call_source():
    from barcodecnv.grouping.compose import _intersect_clonal_segments

    # 1. Exact half-open partition: never snap distant requests, never drop internal gaps
    sub = pd.DataFrame(
        [
            dict(
                chromosome="chr1",
                start=10,
                end=20,
                state="1+0",
                posterior_support=0.95,
                caveat="",
                het_gene_fraction=0.02,
                ancestral_supported=True,
                allelic_status="resolved",
            ),
            dict(
                chromosome="chr1",
                start=30,
                end=40,
                state="1+1",
                posterior_support=0.99,
                caveat="",
                het_gene_fraction=0.70,
                ancestral_supported=True,
                allelic_status="resolved",
            ),
        ]
    )
    far = _intersect_clonal_segments(200, 250, sub, "dual")
    assert len(far) == 1
    assert (far[0].start, far[0].end, far[0].state) == (200, 250, None)

    span = _intersect_clonal_segments(0, 50, sub, "dual")
    assert [(p.start, p.end, p.state) for p in span] == [
        (0, 10, None),
        (10, 20, "1+0"),
        (20, 30, None),
        (30, 40, "1+1"),
        (40, 50, None),
    ]

    # 2. External-reference non-varying regions are labelled clonal_external, NOT subclonal
    calls_gain = _synthetic_subclonal_dual_calls()
    grouping_ext = bcnv.group_clones(
        calls_gain,
        options=api.SubclonalMixtureOptions(
            nuisance=api.SegmentNuisanceOptions(
                rna_drift_sd=0.055, reference_bias_sd=0.20
            ),
        ),
    )
    comp_ext = bcnv.compose_clone_states(grouping_ext)
    tbl_ext = comp_ext.table()
    # chr2..chr6 are identical across both clones -> clonal_external, not subclonal!
    c26 = tbl_ext[tbl_ext["chromosome"] != "chr1"]
    assert (c26["call_source"] == "clonal_external").all()
    c1 = tbl_ext[tbl_ext["chromosome"] == "chr1"]
    assert (c1["call_source"] == "subclonal").all()

    # 3. Varying region straddling a clonal LOH/het breakpoint splits and scores each side
    split_prof = bcnv.ClonalProfileResult(
        segments=pd.DataFrame(
            [
                dict(
                    chromosome="chr1",
                    start=499_999,
                    end=8_000_000,
                    mb=7.5,
                    n_active_genes=15,
                    state="2+0",
                    copy_number=2.0,
                    expected_fold=1.0,
                    obs_dosage=1.0,
                    het_gene_fraction=0.05,
                    n_allele_genes=0,
                    posterior_support=0.95,
                    is_baseline=False,
                    ancestral_supported=True,
                    allelic_status="resolved",
                    caveat="",
                ),
                dict(
                    chromosome="chr1",
                    start=8_000_000,
                    end=16_020_000,
                    mb=8.0,
                    n_active_genes=17,
                    state="1+1",
                    copy_number=2.0,
                    expected_fold=1.0,
                    obs_dosage=1.0,
                    het_gene_fraction=0.75,
                    n_allele_genes=17,
                    posterior_support=0.99,
                    is_baseline=True,
                    ancestral_supported=True,
                    allelic_status="resolved",
                    caveat="",
                ),
            ]
        ),
        ploidy=2.0,
        ploidy_log_evidence={2.0: 0.0},
        kind="dual",
        metadata={"reference_mode": "reference_free"},
    )
    comp_split = bcnv.compose_clone_states(
        grouping_ext, clonal_profile=split_prof, enforce_clonal_loh=True
    )
    c1_sp = comp_split.table().query("chromosome == 'chr1'")
    # Split into 2 pieces per clone (4 rows total); right piece has clonal_background == '1+1'
    assert len(c1_sp) == 4
    right = c1_sp[c1_sp["start"] == 8_000_000]
    assert (right["clonal_background"] == "1+1").all()
    assert not right["loh_conflict"].any()
    left = c1_sp[c1_sp["start"] == 499_999]
    assert (left["clonal_background"] == "2+0").all()
    assert left["loh_conflict"].all()


def test_composed_clone_states_snapshot_round_trip(tmp_path):
    from barcodecnv.prep.evidence import with_self_reference

    calls_gain = _synthetic_subclonal_dual_calls()
    prep_self = with_self_reference(calls_gain.prepared)
    calls_self = api.fit_shared_boundaries(
        prep_self,
        model=HaplotypeCNModel1(),
        parameters=Parameters(alpha=0.05, mu=0.0, allele_logit_bias=0.0),
        options=api.SharedBoundaryOptions(centromeres=(), boundary_penalty=30.0),
    )
    grouping = bcnv.group_clones(
        calls_self,
        options=api.SubclonalMixtureOptions(
            nuisance=api.SegmentNuisanceOptions(
                rna_drift_sd=0.055, reference_bias_sd=0.20
            ),
        ),
    )

    # Supply a custom clonal_profile that intentionally differs from an automatic refit
    custom_segs = pd.DataFrame(
        [
            dict(
                chromosome="chr1",
                start=499_999,
                end=16_020_000,
                mb=15.52,
                n_active_genes=32,
                state="2+0",
                copy_number=2.0,
                expected_fold=1.0,
                obs_dosage=1.0,
                obs_dosage_ref_free=1.0,
                ref_free_state="2+0",
                log_bf_cna_vs_ref_offset=float("nan"),
                ref_dependent_call=False,
                het_gene_fraction=0.03,
                n_allele_genes=0,
                n_callable_sites=32,
                n_callable_genes=32,
                callable_het_rate=0.03,
                allelic_status="resolved",
                posterior_support=0.91,
                is_baseline=False,
                n_barcodes_informative=6,
                n_barcodes_supporting=6,
                n_barcodes_conflicting=0,
                ancestral_log_bf=25.0,
                ancestral_supported=True,
                caveat="custom supplied profile",
            ),
            dict(
                chromosome="chr2",
                start=499_999,
                end=16_020_000,
                mb=15.52,
                n_active_genes=32,
                state="2+1",
                copy_number=3.0,
                expected_fold=1.5,
                obs_dosage=1.48,
                obs_dosage_ref_free=1.48,
                ref_free_state="2+1",
                log_bf_cna_vs_ref_offset=float("nan"),
                ref_dependent_call=False,
                het_gene_fraction=0.70,
                n_allele_genes=32,
                n_callable_sites=32,
                n_callable_genes=32,
                callable_het_rate=0.70,
                allelic_status="resolved",
                posterior_support=0.94,
                is_baseline=False,
                n_barcodes_informative=6,
                n_barcodes_supporting=6,
                n_barcodes_conflicting=0,
                ancestral_log_bf=30.0,
                ancestral_supported=True,
                caveat="custom supplied chr2",
            ),
        ]
    )
    custom_prof = bcnv.ClonalProfileResult(
        segments=custom_segs,
        ploidy=2.0,
        ploidy_log_evidence={2.0: -123.45, 3.0: -199.0},
        kind="dual",
        metadata={"reference_mode": "custom_external_test"},
    )
    composed = bcnv.compose_clone_states(grouping, clonal_profile=custom_prof)

    out = composed.save(tmp_path / "composed_snap")
    assert (out / "snapshot/stage.json").is_file()
    assert (out / "clone_states.tsv").is_file()
    assert (out / "clonal_segments.tsv").is_file()

    loaded = bcnv.load_result(out)
    assert isinstance(loaded, bcnv.ComposedCloneStatesResult)
    loaded2 = bcnv.ComposedCloneStatesResult.load(out)
    assert isinstance(loaded2, bcnv.ComposedCloneStatesResult)

    # Exact preservation of supplied clonal profile, composed table, conflicts, metadata & plot
    pd.testing.assert_frame_equal(loaded.table(), composed.table())
    pd.testing.assert_frame_equal(
        loaded.clonal_profile.table(), composed.clonal_profile.table()
    )
    assert loaded.clonal_profile.metadata == custom_prof.metadata
    assert loaded.clonal_profile.ploidy_log_evidence == custom_prof.ploidy_log_evidence
    assert loaded.metadata == composed.metadata
    assert (
        loaded.table()["loh_conflict"].sum() == composed.table()["loh_conflict"].sum()
    )

    fig = loaded.plot()
    assert fig is not None
    plt.close(fig)


def test_rejected_background_stays_unassessed_on_fill_path():
    from barcodecnv.prep.evidence import with_self_reference

    calls_gain = _synthetic_subclonal_dual_calls()
    prep_self = with_self_reference(calls_gain.prepared)
    calls_self = api.fit_shared_boundaries(
        prep_self,
        model=HaplotypeCNModel1(),
        parameters=Parameters(alpha=0.05, mu=0.0, allele_logit_bias=0.0),
        options=api.SharedBoundaryOptions(centromeres=(), boundary_penalty=30.0),
    )
    grouping = bcnv.group_clones(
        calls_self,
        options=api.SubclonalMixtureOptions(
            nuisance=api.SegmentNuisanceOptions(
                rna_drift_sd=0.055, reference_bias_sd=0.20
            ),
        ),
    )

    # Supply a clonal profile where chr2 (suppressed/fill path under self-ref) has a
    # high-support pooled candidate (2+0, 0.96) that FAILED ancestral corroboration.
    rej_segs = pd.DataFrame(
        [
            dict(
                chromosome="chr2",
                start=499_999,
                end=16_020_000,
                mb=15.52,
                n_active_genes=32,
                state="2+0",
                copy_number=2.0,
                expected_fold=1.0,
                obs_dosage=1.0,
                het_gene_fraction=0.03,
                n_allele_genes=0,
                posterior_support=0.96,
                is_baseline=False,
                ancestral_supported=False,
                corroboration_status="rejected",
                allelic_status="resolved",
                caveat="",
            ),
            dict(
                chromosome="chr3",
                start=499_999,
                end=16_020_000,
                mb=15.52,
                n_active_genes=32,
                state="1+1",
                copy_number=2.0,
                expected_fold=1.0,
                obs_dosage=1.0,
                het_gene_fraction=0.70,
                n_allele_genes=32,
                posterior_support=0.99,
                is_baseline=True,
                ancestral_supported=True,
                corroboration_status="supported",
                allelic_status="resolved",
                caveat="",
            ),
        ]
    )
    prof = bcnv.ClonalProfileResult(
        segments=rej_segs,
        ploidy=2.0,
        ploidy_log_evidence={2.0: 0.0},
        kind="dual",
        metadata={"reference_mode": "reference_free"},
    )
    comp = bcnv.compose_clone_states(grouping, clonal_profile=prof)
    tbl = comp.table()

    # Rejected chr2: pooled candidate & support preserved in background columns,
    # but genotype is NOT filled (state=None, call_source='unassessed').
    c2 = tbl[tbl["chromosome"] == "chr2"]
    assert len(c2) == 2
    assert c2["state"].isna().all()
    assert c2["conditional_support"].isna().all()
    assert (c2["call_source"] == "unassessed").all()
    assert (c2["clonal_background"] == "2+0").all()
    assert np.allclose(c2["clonal_support"], 0.96)
    assert (~c2["clonal_ancestral_supported"]).all()

    # Corroborated chr3 fills cleanly.
    c3 = tbl[tbl["chromosome"] == "chr3"]
    assert (c3["state"] == "1+1").all()
    assert (c3["call_source"] == "clonal_hmm").all()


def test_single_barcode_baseline_scoring_and_minority_exception():
    from dataclasses import replace

    from scipy.special import logsumexp

    from barcodecnv.calling.clonal_hmm import STATES_2N
    from barcodecnv.core.numerics.clonal_emissions import ancestral_bayes_factor

    # 1. Single-barcode cohort reports corroboration as unassessed (never ancestral_supported=True)
    prep = _synthetic_clonal_hmm_bundle(dual=True, ploidy=2)
    b = prep.bundle
    b_one = replace(b, barcode_labels=("B00",) * len(b.cell_ids))
    prep_one = replace(
        prepared_from_bundle(b_one, kind="dual"), measured_alleles=prep.measured_alleles
    )
    res_one = bcnv.infer_clonal_profile(prep_one, reference="none")
    tbl_one = res_one.table()
    assert (tbl_one["corroboration_status"] == "unassessed").all()
    assert (~tbl_one["ancestral_supported"]).all()
    assert (tbl_one["n_barcodes_informative"] == 0).all()
    assert tbl_one["ancestral_log_bf"].isna().all()

    # 2. Multi-barcode baseline segments are genuinely scored (finite ancestral_log_bf)
    res_multi = bcnv.infer_clonal_profile(prep, reference="none")
    base_segs = res_multi.table().query("is_baseline")
    assert not base_segs.empty
    assert np.isfinite(base_segs["ancestral_log_bf"]).all()
    assert (base_segs["corroboration_status"] == "supported").all()
    assert base_segs["ancestral_supported"].all()

    # 3. 17-barcode minority-exception control: 16 strongly favour 2+0 while 1 favours
    #    1+1 by 20 LL units -> shared-with-exception alternative beats universal 2+0!
    log_init = np.log(np.array([s[4] for s in STATES_2N], dtype=np.float64))
    log_init -= float(logsumexp(log_init))
    idx_20 = [s[0] for s in STATES_2N].index("2+0")
    idx_11 = [s[0] for s in STATES_2N].index("1+1")

    ll_exc = np.full((17, len(STATES_2N)), -50.0)
    ll_exc[:16, idx_20] = 0.0
    ll_exc[16, idx_11] = 0.0
    ll_exc[16, idx_20] = -20.0
    bf_exc, n_info, n_supp, n_conf = ancestral_bayes_factor(ll_exc, idx_20, log_init)
    assert n_info == 17 and n_supp == 16 and n_conf == 1
    assert bf_exc < -10.0

    # Unanimous 17 barcodes strongly support universal 2+0
    ll_uni = np.full((17, len(STATES_2N)), -50.0)
    ll_uni[:, idx_20] = 0.0
    bf_uni, n_info_u, n_supp_u, n_conf_u = ancestral_bayes_factor(
        ll_uni, idx_20, log_init
    )
    assert n_info_u == 17 and n_supp_u == 17 and n_conf_u == 0
    assert bf_uni > 10.0


def test_half_open_boundary_rescoring_and_reanchoring():
    from barcodecnv.grouping.compose import (
        _debiased_self_ref_calls,
        _score_clone_subintervals,
    )
    from barcodecnv.prep.evidence import with_self_reference

    calls_gain = _synthetic_subclonal_dual_calls()
    prep_self = with_self_reference(calls_gain.prepared)
    calls_self = api.fit_shared_boundaries(
        prep_self,
        model=HaplotypeCNModel1(),
        parameters=Parameters(alpha=0.05, mu=0.0, allele_logit_bias=0.0),
        options=api.SharedBoundaryOptions(centromeres=(), boundary_penalty=30.0),
    )
    grouping = bcnv.group_clones(
        calls_self,
        options=api.SubclonalMixtureOptions(
            nuisance=api.SegmentNuisanceOptions(
                rna_drift_sd=0.055, reference_bias_sd=0.20
            ),
        ),
    )
    cs = bcnv.call_clone_states(grouping)

    # First marker on chr1 is 1-based [500_000, 520_000] == 0-based half-open [499_999, 520_000).
    # Piece [499_999, 500_000) overlaps its first base and MUST return valid posteriors;
    # piece [520_000, 520_001) lies past its exclusive end and MUST return None.
    scored = _score_clone_subintervals(
        cs, [("chr1", 499_999, 500_000), ("chr1", 520_000, 520_001)]
    )
    assert scored[("chr1", 499_999, 500_000)] is not None
    assert np.allclose(scored[("chr1", 499_999, 500_000)].posts.sum(axis=1), 1.0)
    assert scored[("chr1", 520_000, 520_001)] is None

    # Re-anchoring: gene starting at 1-based 1_000_000 (0-based 999_999) sits right on
    # the cut between [499_999, 999_999) (fold 2.0) and [999_999, 16_020_000) (fold 1.5).
    # It must be divided by EXACTLY the right-side fold (1.5), never both (3.0)!
    cut = 999_999
    segs = pd.DataFrame(
        [
            dict(
                chromosome="chr1",
                start=499_999,
                end=cut,
                expected_fold=2.0,
                ancestral_supported=True,
            ),
            dict(
                chromosome="chr1",
                start=cut,
                end=16_020_000,
                expected_fold=1.5,
                ancestral_supported=True,
            ),
        ]
    )
    prof = bcnv.ClonalProfileResult(
        segments=segs,
        ploidy=2.0,
        ploidy_log_evidence={2.0: 0.0},
        kind="dual",
        metadata={"reference_mode": "reference_free"},
    )
    orig_ref = grouping.calls.prepared.bundle.reference_fractions.copy()
    debiased = _debiased_self_ref_calls(grouping, prof)
    assert debiased is not None
    new_ref = debiased.calls.prepared.bundle.reference_fractions
    # Ratio relative to an untouched chr2 gene removes any global sum <= 1 scaling
    b = grouping.calls.prepared.bundle
    chr2_g = int(np.flatnonzero(np.asarray(b.grid.chrom)[b.gene_markers] == "chr2")[0])
    scale = new_ref[chr2_g] / orig_ref[chr2_g]
    # Gene 0 on chr1 has 1-based start 500_000 -> 0-based 499_999 -> left piece (fold 2.0)
    assert np.isclose(new_ref[0] / (orig_ref[0] * scale), 1.0 / 2.0)
    # Gene 1 on chr1 has 1-based start 1_000_000 -> 0-based 999_999 == cut -> right piece ONLY (fold 1.5)
    assert np.isclose(new_ref[1] / (orig_ref[1] * scale), 1.0 / 1.5)


def test_compose_preserves_grouping_ploidy_and_rejects_incompatible():
    calls_2n = _synthetic_subclonal_dual_calls()
    grp_opts = api.SubclonalMixtureOptions(
        nuisance=api.SegmentNuisanceOptions(rna_drift_sd=0.055, reference_bias_sd=0.20),
    )
    grouping_2n = bcnv.group_clones(calls_2n, options=grp_opts)

    # 1. Passing a 4N grouping must raise a clear error instead of returning a 2N composition
    calls_4n = api.fit_shared_boundaries(
        calls_2n.prepared,
        model=HaplotypeCNModel1(baseline_ploidy=4),
        parameters=Parameters(alpha=0.04, mu=0.0, allele_logit_bias=0.0),
        options=api.SharedBoundaryOptions(centromeres=(), boundary_penalty=30.0),
    )
    grouping_4n = bcnv.group_clones(calls_4n, options=grp_opts)
    with pytest.raises(ValueError, match="4N"):
        bcnv.compose_clone_states(grouping_4n, reference="none")

    # 2. Passing a 3N grouping must inherit 3N into clonal discovery automatically
    calls_3n = api.fit_shared_boundaries(
        calls_2n.prepared,
        model=HaplotypeCNModel1(baseline_ploidy=3),
        parameters=Parameters(alpha=0.04, mu=0.0, allele_logit_bias=0.0),
        options=api.SharedBoundaryOptions(centromeres=(), boundary_penalty=30.0),
    )
    grouping_3n = bcnv.group_clones(calls_3n, options=grp_opts)
    composed_3n = bcnv.compose_clone_states(grouping_3n, reference="none")
    assert composed_3n.clonal_profile.ploidy == 3.0

    # 3. Supplying a clonal_profile whose ploidy disagrees with the grouping must raise
    prof_2n = bcnv.infer_clonal_profile(
        grouping_2n,
        reference="none",
        options=bcnv.ClonalHMMOptions(baseline_ploidy=2.0),
    )
    with pytest.raises(ValueError, match="incompatible"):
        bcnv.compose_clone_states(grouping_3n, clonal_profile=prof_2n)

    # 4. Conflicting clonal_options.baseline_ploidy must also raise
    with pytest.raises(ValueError, match="incompatible"):
        bcnv.compose_clone_states(
            grouping_3n,
            reference="none",
            clonal_options=bcnv.ClonalHMMOptions(baseline_ploidy=2.0),
        )


def test_compose_rejects_incompatible_evidence_kind():
    from barcodecnv.calling.total_cn import TotalCNModel3States
    from barcodecnv.calling.workspaces import DepthParameters

    calls_dual = _synthetic_subclonal_dual_calls()
    grp_opts = api.SubclonalMixtureOptions(
        nuisance=api.SegmentNuisanceOptions(rna_drift_sd=0.055, reference_bias_sd=0.20),
    )
    grouping_dual = bcnv.group_clones(calls_dual, options=grp_opts)

    prof_counts = bcnv.infer_clonal_profile(
        calls_dual.prepared.counts,
        reference="none",
        options=bcnv.ClonalHMMOptions(baseline_ploidy=2.0),
    )
    assert prof_counts.kind == "counts"
    with pytest.raises(ValueError, match="kind"):
        bcnv.compose_clone_states(grouping_dual, clonal_profile=prof_counts)

    calls_counts = api.fit_shared_boundaries(
        calls_dual.prepared.counts,
        model=TotalCNModel3States(),
        parameters=DepthParameters(alpha=0.04, mu=0.0),
        options=api.SharedBoundaryOptions(centromeres=(), boundary_penalty=30.0),
    )
    grouping_counts = bcnv.group_clones(calls_counts, options=grp_opts)
    prof_dual = bcnv.infer_clonal_profile(
        calls_dual.prepared,
        reference="none",
        options=bcnv.ClonalHMMOptions(baseline_ploidy=2.0),
    )
    assert prof_dual.kind == "dual"
    with pytest.raises(ValueError, match="kind"):
        bcnv.compose_clone_states(grouping_counts, clonal_profile=prof_dual)


def test_self_ref_anchoring_majority_dosage_on_clonal_plus_subclonal():
    """Self-ref de-biasing anchors majority-supported clonal backgrounds even with subclonal divergence."""
    from types import SimpleNamespace

    from barcodecnv.grouping.compose import (
        _debiased_self_ref_calls,
        _segment_anchor_mode,
    )
    from barcodecnv.prep.evidence import with_self_reference

    def _row(**kw):
        defaults = dict(
            expected_fold=1.5,
            ancestral_supported=False,
            obs_dosage=1.82,
            n_barcodes_informative=17,
            n_barcodes_supporting=11,
            n_barcodes_conflicting=5,
            bound_sensitive=False,
        )
        defaults.update(kw)
        return SimpleNamespace(**defaults)

    # 1. Ancestral-supported non-baseline segment -> "ancestral"
    assert (
        _segment_anchor_mode(_row(ancestral_supported=True), has_anc_col=True)
        == "ancestral"
    )
    # 2. Clonal 2+1 + subclonal divergence (strict majority + obs_dosage > sqrt(1.5)) -> "majority_dosage"
    assert _segment_anchor_mode(_row(), has_anc_col=True) == "majority_dosage"
    # 3. Symmetric clonal loss (fold=0.5, obs_dosage < sqrt(0.5)=0.707) -> "majority_dosage"
    assert (
        _segment_anchor_mode(
            _row(
                expected_fold=0.5,
                obs_dosage=0.60,
                n_barcodes_supporting=12,
                n_barcodes_conflicting=4,
            ),
            has_anc_col=True,
        )
        == "majority_dosage"
    )
    assert (
        _segment_anchor_mode(
            _row(
                expected_fold=0.5,
                obs_dosage=0.80,
                n_barcodes_supporting=12,
                n_barcodes_conflicting=4,
            ),
            has_anc_col=True,
        )
        is None
    )
    # 4. Purely subclonal / near-diploid dosage (chr6q/chr16p/chr20p/chr19-like) -> None
    assert (
        _segment_anchor_mode(
            _row(obs_dosage=1.08, n_barcodes_supporting=9, n_barcodes_conflicting=6),
            has_anc_col=True,
        )
        is None
    )
    assert (
        _segment_anchor_mode(
            _row(
                expected_fold=2.0,
                obs_dosage=1.31,
                n_barcodes_informative=20,
                n_barcodes_supporting=17,
                n_barcodes_conflicting=2,
            ),
            has_anc_col=True,
        )
        is None
    )
    # 5. Non-majority supporting (5/100 supporting vs 2 conflicting) or bound_sensitive -> None
    assert (
        _segment_anchor_mode(
            _row(
                n_barcodes_informative=100,
                n_barcodes_supporting=5,
                n_barcodes_conflicting=2,
            ),
            has_anc_col=True,
        )
        is None
    )
    assert _segment_anchor_mode(_row(bound_sensitive=True), has_anc_col=True) is None
    # 6. Baseline fold=1.0 -> None
    assert (
        _segment_anchor_mode(
            _row(expected_fold=1.0, ancestral_supported=True), has_anc_col=True
        )
        is None
    )

    # End-to-end check: _debiased_self_ref_calls rescales majority-dosage chr1 (2+1)
    # while leaving near-diploid rejected chr2 (obs_dosage=1.05) untouched, and
    # compose_clone_states still refuses to fill unassessed clonal rows when ancestral_supported=False.
    calls_gain = _synthetic_subclonal_dual_calls()
    prep_self = with_self_reference(calls_gain.prepared)
    calls_self = bcnv.fit_shared_boundaries(
        prep_self,
        regions=(("chr1", 0, 16_020_000), ("chr2", 0, 16_020_000)),
        model=bcnv.HaplotypeCNModel1(),
        options=bcnv.SharedBoundaryOptions(centromeres=()),
    )
    grouping = bcnv.group_clones(
        calls_self,
        options=bcnv.SubclonalMixtureOptions(restarts=1),
    )
    segs = pd.DataFrame(
        [
            dict(
                chromosome="chr1",
                start=0,
                end=16_020_000,
                state="2+1",
                posterior_support=0.95,
                caveat="",
                expected_fold=1.5,
                obs_dosage=1.80,
                n_barcodes_informative=6,
                n_barcodes_supporting=4,
                n_barcodes_conflicting=2,
                ancestral_supported=False,
                bound_sensitive=False,
                allelic_status="resolved",
                het_gene_fraction=0.5,
            ),
            dict(
                chromosome="chr2",
                start=0,
                end=16_020_000,
                state="2+1",
                posterior_support=0.95,
                caveat="",
                expected_fold=1.5,
                obs_dosage=1.05,
                n_barcodes_informative=6,
                n_barcodes_supporting=4,
                n_barcodes_conflicting=2,
                ancestral_supported=False,
                bound_sensitive=False,
                allelic_status="resolved",
                het_gene_fraction=0.5,
            ),
        ]
    )
    prof = bcnv.ClonalProfileResult(
        segments=segs,
        ploidy=2.0,
        ploidy_log_evidence={2.0: 0.0},
        kind="dual",
        metadata={"reference_mode": "reference_free"},
    )
    orig_ref = grouping.calls.prepared.bundle.reference_fractions.copy()
    debiased = _debiased_self_ref_calls(grouping, prof)
    assert debiased is not None
    new_ref = debiased.calls.prepared.bundle.reference_fractions
    b = grouping.calls.prepared.bundle
    g_chrom = np.asarray(b.grid.chrom)[b.gene_markers]
    chr1_i = int(np.flatnonzero(g_chrom == "chr1")[0])
    chr2_i = int(np.flatnonzero(g_chrom == "chr2")[0])
    scale = new_ref[chr2_i] / orig_ref[chr2_i]
    # chr1 is anchored (divided by 1.5); chr2 stays unanchored (ratio == 1.0)
    assert np.isclose(new_ref[chr1_i] / (orig_ref[chr1_i] * scale), 1.0 / 1.5)

    composed = bcnv.compose_clone_states(grouping, clonal_profile=prof)
    tbl = composed.table()
    # Unassessed clonal rows must STILL not be filled as clonal_hmm when ancestral_supported=False
    assert not (tbl["call_source"] == "clonal_hmm").any()


def test_stage2_clonal_anchoring_and_no_double_debias(monkeypatch):
    """Pre-Stage-2 clonal anchoring de-biases self-ref once and never double-divides."""
    from barcodecnv.calling import clonal_hmm
    from barcodecnv.grouping.compose import (
        _debiased_self_ref_calls,
        apply_clonal_self_ref_anchors,
        extract_clonal_anchors,
    )
    from barcodecnv.prep.evidence import with_self_reference

    calls_gain = _synthetic_subclonal_dual_calls()
    prep_self = with_self_reference(calls_gain.prepared)
    calls_self = bcnv.fit_shared_boundaries(
        prep_self,
        regions=(("chr1", 0, 16_020_000), ("chr2", 0, 16_020_000)),
        model=bcnv.HaplotypeCNModel1(),
        options=bcnv.SharedBoundaryOptions(centromeres=()),
    )

    def _make_prof(chrom, state, fold, obs):
        segs = pd.DataFrame(
            [
                dict(
                    chromosome=chrom,
                    start=0,
                    end=16_020_000,
                    state=state,
                    posterior_support=0.99,
                    caveat="",
                    expected_fold=fold,
                    obs_dosage=obs,
                    n_barcodes_informative=6,
                    n_barcodes_supporting=6,
                    n_barcodes_conflicting=0,
                    ancestral_supported=True,
                    bound_sensitive=False,
                    allelic_status="resolved",
                    het_gene_fraction=0.5,
                )
            ]
        )
        return bcnv.ClonalProfileResult(
            segments=segs,
            ploidy=2.0,
            ploidy_log_evidence={2.0: 0.0},
            kind="dual",
            metadata={"reference_mode": "reference_free"},
        )

    prof_chr1 = _make_prof("chr1", "2+1", 1.5, 1.50)
    prof_chr2 = _make_prof("chr2", "1+0", 0.5, 0.50)
    monkeypatch.setattr(clonal_hmm, "infer_clonal_profile", lambda *a, **kw: prof_chr1)

    # 1. Opt-out clonal_anchor=False leaves self-ref un-anchored.
    g_off = bcnv.group_clones(
        calls_self,
        options=bcnv.SubclonalMixtureOptions(restarts=1, clonal_anchor=False),
    )
    assert g_off.metadata["self_reference_clonal_debiased"] is False
    raw_ref = g_off.calls.prepared.bundle.reference_fractions.copy()
    raw_mu = float(g_off.calls.parameters.mu)

    # 2. Default clonal_anchor=True anchors chr1 before Stage 2.
    g_on = bcnv.group_clones(
        calls_self,
        options=bcnv.SubclonalMixtureOptions(restarts=1, clonal_anchor=True),
    )
    assert g_on.metadata["self_reference_clonal_debiased"] is True
    assert len(g_on.metadata["self_reference_clonal_anchors"]) == 1
    ref_on = g_on.calls.prepared.bundle.reference_fractions
    mu_on = float(g_on.calls.parameters.mu)
    b = g_on.calls.prepared.bundle
    g_chrom = np.asarray(b.grid.chrom)[b.gene_markers]
    chr1_i = int(np.flatnonzero(g_chrom == "chr1")[0])
    chr2_i = int(np.flatnonzero(g_chrom == "chr2")[0])
    scale = ref_on[chr2_i] / raw_ref[chr2_i]
    assert np.isclose(ref_on[chr1_i] / (raw_ref[chr1_i] * scale), 1.0 / 1.5)

    # 3. Re-running _debiased_self_ref_calls with the same clonal profile must NOT double-divide.
    debiased_same = _debiased_self_ref_calls(g_on, prof_chr1)
    assert debiased_same is g_on
    assert np.array_equal(
        debiased_same.calls.prepared.bundle.reference_fractions, ref_on
    )
    assert float(debiased_same.calls.parameters.mu) == mu_on

    # 4. Re-running with a different clonal profile inverts Stage-2's chr1 anchor cleanly.
    debiased_alt = _debiased_self_ref_calls(g_on, prof_chr2)
    assert debiased_alt is not None
    scratch_calls, _, _ = apply_clonal_self_ref_anchors(
        g_off.calls, extract_clonal_anchors(prof_chr2)
    )
    assert np.allclose(
        debiased_alt.calls.prepared.bundle.reference_fractions,
        scratch_calls.prepared.bundle.reference_fractions,
        rtol=1e-12,
        atol=1e-12,
    )
    assert np.isclose(
        float(debiased_alt.calls.parameters.mu),
        float(scratch_calls.parameters.mu),
        rtol=1e-12,
        atol=1e-12,
    )
    assert np.isclose(raw_mu, float(g_off.calls.parameters.mu))

    # Raw and composed output share a fresh fit only for identical anchors.
    from dataclasses import replace

    from barcodecnv.grouping import clone_states

    scored = []
    call = clone_states.call_clone_states

    def record(grouping, **kwargs):
        scored.append(grouping)
        return call(grouping, **kwargs)

    monkeypatch.setattr(clone_states, "call_clone_states", record)
    fresh = replace(
        g_on,
        clonal_profile=prof_chr1,
        subclonal_states=None,
        composed_clone_states=None,
    )
    states = fresh._resolve_derived_states()
    raw, composed = states.subclonal_states, states.composed
    assert states.composed_skip_reason is None
    assert len(scored) == 1 and scored[0] is fresh
    assert composed.clone_states is raw
    assert raw.metadata["clonal_calls_suppressed"]
    assert composed.metadata["anchored_subclonal_to_clonal"]

    # A supplied result can have other annotations. This exercises the
    # independent unmasked fit and checks both paths agree on assessed rows.
    rescored = bcnv.compose_clone_states(raw, clonal_profile=prof_chr1)
    assert len(scored) == 2 and scored[-1] is fresh
    pd.testing.assert_frame_equal(composed.table(), rescored.table())
    scored.clear()
    bcnv.compose_clone_states(fresh, clonal_profile=prof_chr2)
    assert len(scored) == 2 and scored[0] is fresh and scored[1] is not fresh


def test_counts_only_3n_clonal_hmm_and_composition(tmp_path):
    import json

    from barcodecnv.calling.clonal_hmm import segment_caveat
    from barcodecnv.calling.total_cn import TotalCNModel3States
    from barcodecnv.prep.evidence import with_self_reference

    # 1. Direct counts-only 3N clonal HMM recovers chr8p loss (CN2) and chr8q gain (CN4)
    prep_3n = _synthetic_clonal_hmm_bundle(dual=False, ploidy=3)
    res_3n = bcnv.infer_clonal_profile(
        prep_3n, options=bcnv.ClonalHMMOptions(baseline_ploidy=3.0)
    )
    assert res_3n.kind == "counts"
    assert res_3n.ploidy == 3.0
    assert list(res_3n.ploidy_log_evidence.keys()) == [3.0]
    assert res_3n.metadata["ploidy_source"] == "user_specified"
    assert "unverified without allele" in res_3n.metadata["note"]

    segs = res_3n.segments
    assert set(segs["copy_number"].unique()) <= {2.0, 3.0, 4.0}
    assert segs["caveat"].str.contains("counts-only 3N").all()
    chr8 = segs[segs["chromosome"] == "chr8"]
    assert (chr8["state"] == "loss").any()
    assert (chr8["state"] == "gain").any()
    assert np.allclose(
        chr8.loc[chr8["state"] == "loss", "expected_fold"].to_numpy(), 2.0 / 3.0
    )
    assert np.allclose(
        chr8.loc[chr8["state"] == "gain", "expected_fold"].to_numpy(), 4.0 / 3.0
    )
    assert np.allclose(
        segs.loc[segs["state"] == "neutral", "copy_number"].to_numpy(), 3.0
    )

    fig_cp = res_3n.plot()
    assert "assumed baseline 3N" in fig_cp.axes[0].get_title(loc="left")
    plt.close(fig_cp)

    # chr22 caveat fires in reference-free counts-only mode and chains cleanly with 3N caveat
    cav22 = segment_caveat(
        "chr22", 1, 40_000_000, counts_only_ref_free=True, counts_only_3n=True
    )
    assert "chr22" in cav22 and "counts-only 3N" in cav22
    assert segment_caveat("chr22", 1, 40_000_000) == ""

    # 2. End-to-end counts-only 3N infer() + save() writes clonal_segments.tsv,
    #    composed 2/3/4 clone_states.tsv, and all expected plots.
    prep_self = with_self_reference(prep_3n)
    out_dir = tmp_path / "counts_3n_run"
    result = bcnv.infer(
        prep_self,
        model=TotalCNModel3States(baseline_ploidy=3),
        options=bcnv.InferenceOptions(
            reference_mode="self",
            boundary_penalty=30.0,
            save_snapshot=False,
        ),
        out=out_dir,
    )

    summary = json.loads((out_dir / "summary.json").read_text())
    assert summary["clonal_segments"]["status"] == "written"
    assert summary["clonal_segments"]["ploidy"] == 3.0
    assert summary["clonal_segments"]["ploidy_source"] == "user_specified"

    assert (out_dir / "clonal_segments.tsv").is_file()
    assert (out_dir / "clone_states.tsv").is_file()
    assert (out_dir / "plots" / "clonal_segments.png").is_file()
    assert (out_dir / "plots" / "clone_states.png").is_file()
    assert (out_dir / "plots" / "calls_genome_pooled.png").is_file()
    assert (out_dir / "plots" / "signals.png").is_file()

    cs_df = pd.read_csv(out_dir / "clone_states.tsv", sep="\t", dtype={"state": str})
    called_states = set(cs_df["state"].dropna().unique())
    assert called_states == {"2", "3", "4"}
    covered = cs_df[cs_df["clonal_background"].notna()]
    assert not covered.empty
    assert covered["clonal_caveat"].fillna("").str.contains("counts-only 3N").all()
    assert result.composed_clone_states is not None
    fig_comp = result.composed_clone_states.plot()
    assert "assumed 3N" in fig_comp.axes[0].get_title(loc="left")
    plt.close(fig_comp)


def test_compose_split_subintervals_without_segment_log_likelihoods():
    """Regression: _score_clone_subintervals works when segment_log_likelihoods is None."""
    from dataclasses import replace

    calls = _synthetic_subclonal_dual_calls()
    grouping = bcnv.group_clones(
        calls,
        options=api.SubclonalMixtureOptions(
            restarts=1,
            nuisance=api.SegmentNuisanceOptions(
                rna_drift_sd=0.055, reference_bias_sd=0.20
            ),
        ),
    )
    grouping_no_sll = replace(grouping, segment_log_likelihoods=None)
    # Build a clonal profile with an interior breakpoint splitting chr1 in half
    # so split_subintervals is non-empty and exercises the else-branch fallback.
    segs = pd.DataFrame(
        [
            dict(
                chromosome="chr1",
                start=0,
                end=8_000_000,
                mb=8.0,
                n_active_genes=16,
                state="1+1",
                copy_number=2.0,
                expected_fold=1.0,
                obs_dosage=1.0,
                het_gene_fraction=0.7,
                n_allele_genes=16,
                posterior_support=0.99,
                is_baseline=True,
                caveat="",
                ancestral_supported=True,
            ),
            dict(
                chromosome="chr1",
                start=8_000_000,
                end=20_000_000,
                mb=12.0,
                n_active_genes=16,
                state="2+1",
                copy_number=3.0,
                expected_fold=1.5,
                obs_dosage=1.5,
                het_gene_fraction=0.7,
                n_allele_genes=16,
                posterior_support=0.99,
                is_baseline=False,
                caveat="",
                ancestral_supported=True,
            ),
        ]
    )
    cp = bcnv.ClonalProfileResult(
        segments=segs,
        ploidy=2.0,
        ploidy_log_evidence={2.0: 0.0},
        kind="dual",
        metadata={"reference_mode": "reference_free"},
    )
    comp = bcnv.compose_clone_states(
        grouping_no_sll,
        clonal_profile=cp,
        anchor_subclonal_to_clonal=False,
    )
    tbl = comp.table()
    chr1_rows = tbl[tbl["chromosome"] == "chr1"]
    assert chr1_rows["region_id"].str.contains(r"\.").any()
    assert chr1_rows["state"].notna().all()


def test_compose_no_telomeric_sliver_and_preserves_stage2_offset_grid():
    """Regression: assessed regions do not split on outer clonal-HMM overhangs,
    and _debiased_self_ref_calls preserves Stage-2 Q-node offset quadrature.
    """
    from barcodecnv.grouping.compose import (
        _coalesce_assessed_pieces,
        _debiased_self_ref_calls,
        _intersect_clonal_segments,
    )
    from barcodecnv.prep.evidence import with_self_reference

    # 1. Telomeric overhang without any clonal state transition stays unsplit
    sub = pd.DataFrame(
        [
            dict(
                chromosome="chr2",
                start=217_729,
                end=242_078_722,
                state="neutral",
                posterior_support=0.98,
                caveat="",
                het_gene_fraction=float("nan"),
                ancestral_supported=False,
                allelic_status="unavailable",
            )
        ]
    )
    raw_pieces = _intersect_clonal_segments(
        197_518_214, 242_132_315, sub, "counts", ploidy=2.0
    )
    assert len(raw_pieces) == 2  # unassessed path retains exact 53.6 kb gap
    coalesced = _coalesce_assessed_pieces(raw_pieces)
    assert len(coalesced) == 1
    assert (coalesced[0].start, coalesced[0].end, coalesced[0].state) == (
        197_518_214,
        242_132_315,
        "2",
    )

    # 2. _debiased_self_ref_calls rebuilds Stage-2 Q-node offset grids instead of
    #    setting segment_log_likelihoods=None
    calls = _synthetic_subclonal_dual_calls()
    prep_self = with_self_reference(calls.prepared)
    calls_self = api.fit_shared_boundaries(
        prep_self,
        model=HaplotypeCNModel1(),
        parameters=Parameters(alpha=0.05, mu=0.0, allele_logit_bias=0.0),
        options=api.SharedBoundaryOptions(centromeres=(), boundary_penalty=30.0),
    )
    grouping = bcnv.group_clones(
        calls_self,
        options=api.SubclonalMixtureOptions(
            restarts=1,
            clonal_anchor=False,
            nuisance=api.SegmentNuisanceOptions(
                rna_drift_sd=0.055, reference_bias_sd=0.20
            ),
        ),
    )
    assert grouping.segment_log_likelihoods is not None
    assert grouping.segment_offset_log_likelihoods is not None
    q_orig = grouping.segment_offset_log_likelihoods.shape[0]
    assert q_orig > 1

    prof = bcnv.ClonalProfileResult(
        segments=pd.DataFrame(
            [
                dict(
                    chromosome="chr2",
                    start=0,
                    end=20_000_000,
                    mb=20.0,
                    n_active_genes=32,
                    state="2+1",
                    copy_number=3.0,
                    expected_fold=1.5,
                    obs_dosage=1.5,
                    het_gene_fraction=0.7,
                    n_allele_genes=32,
                    posterior_support=0.99,
                    is_baseline=False,
                    caveat="",
                    ancestral_supported=True,
                )
            ]
        ),
        ploidy=2.0,
        ploidy_log_evidence={2.0: 0.0},
        kind="dual",
        metadata={"reference_mode": "reference_free"},
    )
    debiased = _debiased_self_ref_calls(grouping, prof)
    assert debiased is not None
    assert debiased.segment_log_likelihoods is not None
    assert debiased.segment_offset_log_likelihoods is not None
    assert debiased.segment_offset_log_likelihoods.shape[0] == q_orig
    assert debiased.segment_offset_log_weights is not None
    assert len(debiased.segment_offset_log_weights) == q_orig


def test_compose_gates_ref_free_expression_only_krab_znf_and_chr22_caveats():
    """Regression: reference-free expression-only KRAB-ZNF/chr22 calls are not
    auto-promoted into clone_states.tsv or self-reference anchors.
    """
    from barcodecnv.grouping.compose import extract_clonal_anchors
    from barcodecnv.prep.evidence import with_self_reference

    krab_cav = (
        "overlaps chr19q KRAB-ZNF cluster (expression baseline can shift without CNA)"
    )
    chr22_cav = "chr22 is gene/housekeeping-rich (reference-free expression detection can inflate apparent dosage without CNA)"

    def _prof(kind, state, fold, cav, ref_mode="reference_free"):
        return bcnv.ClonalProfileResult(
            segments=pd.DataFrame(
                [
                    dict(
                        chromosome="chr19",
                        start=0,
                        end=58_000_000,
                        mb=58.0,
                        n_active_genes=100,
                        state=state,
                        copy_number=3.0 if fold > 1 else 2.0,
                        expected_fold=fold,
                        obs_dosage=fold,
                        het_gene_fraction=0.7 if kind == "dual" else float("nan"),
                        n_allele_genes=50 if kind == "dual" else 0,
                        posterior_support=0.96,
                        is_baseline=(abs(fold - 1.0) < 1e-6),
                        caveat=cav,
                        ancestral_supported=True,
                    )
                ]
            ),
            ploidy=2.0,
            ploidy_log_evidence={2.0: 0.0},
            kind=kind,
            metadata={"reference_mode": ref_mode},
        )

    # Blocked from self-ref anchoring: ref-free counts gain & ref-free dual balanced 2+2
    assert extract_clonal_anchors(_prof("counts", "gain", 1.5, krab_cav)) == []
    assert extract_clonal_anchors(_prof("counts", "gain", 1.5, chr22_cav)) == []
    assert extract_clonal_anchors(_prof("dual", "2+2", 2.0, krab_cav)) == []
    # Allowed: dual allele-imbalanced 2+1 on chr19, or shrunk external reference
    assert len(extract_clonal_anchors(_prof("dual", "2+1", 1.5, krab_cav))) == 1
    assert (
        len(
            extract_clonal_anchors(
                _prof("counts", "gain", 1.5, krab_cav, ref_mode="shrunk_reference")
            )
        )
        == 1
    )

    # Also verify compose_clone_states withholds ref-free dual 2+2 on KRAB-ZNF from
    # clonal_hmm promotion while retaining clonal_background & clonal_caveat
    calls = _synthetic_subclonal_dual_calls()
    prep_self = with_self_reference(calls.prepared)
    calls_self = api.fit_shared_boundaries(
        prep_self,
        model=HaplotypeCNModel1(),
        parameters=Parameters(alpha=0.05, mu=0.0, allele_logit_bias=0.0),
        options=api.SharedBoundaryOptions(centromeres=(), boundary_penalty=30.0),
    )
    grouping = bcnv.group_clones(
        calls_self,
        options=api.SubclonalMixtureOptions(
            restarts=1,
            clonal_anchor=False,
            nuisance=api.SegmentNuisanceOptions(
                rna_drift_sd=0.055, reference_bias_sd=0.20
            ),
        ),
    )
    prof_chr2_krab = bcnv.ClonalProfileResult(
        segments=pd.DataFrame(
            [
                dict(
                    chromosome="chr2",
                    start=0,
                    end=20_000_000,
                    mb=20.0,
                    n_active_genes=32,
                    state="2+2",
                    copy_number=4.0,
                    expected_fold=2.0,
                    obs_dosage=1.4,
                    het_gene_fraction=0.7,
                    n_allele_genes=32,
                    posterior_support=0.99,
                    is_baseline=False,
                    caveat=krab_cav,
                    ancestral_supported=True,
                ),
                dict(
                    chromosome="chr3",
                    start=0,
                    end=20_000_000,
                    mb=20.0,
                    n_active_genes=32,
                    state="2+1",
                    copy_number=3.0,
                    expected_fold=1.5,
                    obs_dosage=1.5,
                    het_gene_fraction=0.7,
                    n_allele_genes=32,
                    posterior_support=0.99,
                    is_baseline=False,
                    caveat=krab_cav,
                    ancestral_supported=True,
                ),
            ]
        ),
        ploidy=2.0,
        ploidy_log_evidence={2.0: 0.0},
        kind="dual",
        metadata={"reference_mode": "reference_free"},
    )
    comp = bcnv.compose_clone_states(
        grouping, clonal_profile=prof_chr2_krab, anchor_subclonal_to_clonal=False
    )
    tbl = comp.table()
    c2 = tbl[tbl["chromosome"] == "chr2"]
    assert (c2["call_source"] == "unassessed").all()
    assert c2["state"].isna().all()
    assert (c2["clonal_background"] == "2+2").all()
    assert c2["clonal_caveat"].str.contains("KRAB-ZNF").all()
    # Allele-imbalanced 2+1 on chr3 is still promoted
    c3 = tbl[tbl["chromosome"] == "chr3"]
    assert (c3["call_source"] == "clonal_hmm").all()
    assert (c3["state"] == "2+1").all()


def test_compose_restricts_clonal_support_to_hmm_covered_coordinates():
    """Astra Blocker #3: long uncovered tails and internal gaps never inherit clonal support."""
    from barcodecnv.grouping.compose import (
        _coalesce_assessed_pieces,
        _intersect_clonal_segments,
    )

    # 1. Long outer uncovered tails around a 10–11 Mb HMM segment in a 0–20 Mb region
    sub_single = pd.DataFrame(
        [
            dict(
                chromosome="chr1",
                start=10_000_000,
                end=11_000_000,
                state="1+0",
                posterior_support=0.99,
                caveat="",
                het_gene_fraction=0.01,
                ancestral_supported=True,
                allelic_status="resolved",
            )
        ]
    )
    raw_long = _intersect_clonal_segments(0, 20_000_000, sub_single, "dual")
    coal_long = _coalesce_assessed_pieces(raw_long)
    assert [(p.start, p.end, p.state, p.ancestral_supported) for p in coal_long] == [
        (0, 10_000_000, None, False),
        (10_000_000, 11_000_000, "1+0", True),
        (11_000_000, 20_000_000, None, False),
    ]
    assert np.isnan(coal_long[0].support)
    assert np.isnan(coal_long[2].support)

    # 2. Internal uncovered gap between two flanking clonal segments is never bridged
    sub_flank = pd.DataFrame(
        [
            dict(
                chromosome="chr1",
                start=0,
                end=5_000_000,
                state="1+0",
                posterior_support=0.99,
                caveat="",
                het_gene_fraction=0.01,
                ancestral_supported=True,
                allelic_status="resolved",
            ),
            dict(
                chromosome="chr1",
                start=15_000_000,
                end=20_000_000,
                state="1+1",
                posterior_support=0.98,
                caveat="",
                het_gene_fraction=0.70,
                ancestral_supported=True,
                allelic_status="resolved",
            ),
        ]
    )
    raw_gap = _intersect_clonal_segments(0, 20_000_000, sub_flank, "dual")
    coal_gap = _coalesce_assessed_pieces(raw_gap)
    assert [(p.start, p.end, p.state, p.ancestral_supported) for p in coal_gap] == [
        (0, 5_000_000, "1+0", True),
        (5_000_000, 15_000_000, None, False),
        (15_000_000, 20_000_000, "1+1", True),
    ]


def test_compose_stage2_cut_inside_short_internal_gap_stays_unassessed():
    """Astra re-review Finding #2: splitting a Stage-2 interval inside a short internal HMM gap never manufactures clonal support."""
    from barcodecnv.grouping.compose import (
        _coalesce_assessed_pieces,
        _intersect_clonal_segments,
    )

    # HMM covers 1+0 on [0, 10.0 Mb) (support 0.99) and 1+1 on [10.4, 20.0 Mb) (support 0.98)
    segs = pd.DataFrame(
        [
            dict(
                chromosome="chr1",
                start=0,
                end=10_000_000,
                state="1+0",
                posterior_support=0.99,
                caveat="",
                het_gene_fraction=0.01,
                ancestral_supported=True,
                allelic_status="resolved",
            ),
            dict(
                chromosome="chr1",
                start=10_400_000,
                end=20_000_000,
                state="1+1",
                posterior_support=0.98,
                caveat="",
                het_gene_fraction=0.70,
                ancestral_supported=True,
                allelic_status="resolved",
            ),
        ]
    )
    cmin, cmax = int(segs["start"].min()), int(segs["end"].max())

    # Single Stage-2 region [0, 20 Mb): 400 kb internal gap stays unassessed
    p_single = _coalesce_assessed_pieces(
        _intersect_clonal_segments(0, 20_000_000, segs, "dual"),
        chrom_hmm_min=cmin,
        chrom_hmm_max=cmax,
    )
    assert [(p.start, p.end, p.state) for p in p_single] == [
        (0, 10_000_000, "1+0"),
        (10_000_000, 10_400_000, None),
        (10_400_000, 20_000_000, "1+1"),
    ]

    # Split at 10.2 Mb inside the 400 kb gap: neither half may absorb into the internal gap
    p_left = _coalesce_assessed_pieces(
        _intersect_clonal_segments(0, 10_200_000, segs, "dual"),
        chrom_hmm_min=cmin,
        chrom_hmm_max=cmax,
    )
    p_right = _coalesce_assessed_pieces(
        _intersect_clonal_segments(10_200_000, 20_000_000, segs, "dual"),
        chrom_hmm_min=cmin,
        chrom_hmm_max=cmax,
    )
    assert [(p.start, p.end, p.state) for p in p_left] == [
        (0, 10_000_000, "1+0"),
        (10_000_000, 10_200_000, None),
    ]
    assert np.isnan(p_left[1].support)
    assert [(p.start, p.end, p.state) for p in p_right] == [
        (10_200_000, 10_400_000, None),
        (10_400_000, 20_000_000, "1+1"),
    ]
    assert np.isnan(p_right[0].support)

    # Genuinely terminal outer telomeric overhangs (<= 500 kb & <= 5%) still coalesce
    segs_term = segs.copy()
    segs_term.loc[0, "start"] = 200_000
    segs_term.loc[1, "end"] = 19_800_000
    cmin_t, cmax_t = int(segs_term["start"].min()), int(segs_term["end"].max())
    p_left_t = _coalesce_assessed_pieces(
        _intersect_clonal_segments(0, 10_200_000, segs_term, "dual"),
        chrom_hmm_min=cmin_t,
        chrom_hmm_max=cmax_t,
    )
    p_right_t = _coalesce_assessed_pieces(
        _intersect_clonal_segments(10_200_000, 20_000_000, segs_term, "dual"),
        chrom_hmm_min=cmin_t,
        chrom_hmm_max=cmax_t,
    )
    assert [(p.start, p.end, p.state) for p in p_left_t] == [
        (0, 10_000_000, "1+0"),
        (10_000_000, 10_200_000, None),
    ]
    assert [(p.start, p.end, p.state) for p in p_right_t] == [
        (10_200_000, 10_400_000, None),
        (10_400_000, 20_000_000, "1+1"),
    ]

    # End-to-end compose_clone_states check with an assessed Stage-2 region split
    # inside a 400 kb internal HMM gap: neither half may manufacture clonal support.
    calls = _synthetic_subclonal_dual_calls()
    c1_rows = calls.segments[calls.segments["chromosome"] == "chr1"]
    assert not c1_rows.empty
    c1_start = int(c1_rows["start"].min())
    c1_end = int(c1_rows["end"].max())
    # Split chr1 cleanly via a synthetic centromere at the midpoint of its markers
    c1_idx = np.asarray(c1_rows.iloc[0]["marker_indices"], dtype=int)
    mid = int(calls.grid.start[c1_idx[len(c1_idx) // 2]])

    split_calls = api.fit_shared_boundaries(
        calls.prepared,
        model=HaplotypeCNModel1(),
        parameters=Parameters(alpha=0.05, mu=0.0, allele_logit_bias=0.0),
        options=api.SharedBoundaryOptions(
            centromeres=(("chr1", mid - 1, mid + 1),),
            centromere_policy="split",
            boundary_penalty=30.0,
        ),
    )
    c1_split = split_calls.segments[split_calls.segments["chromosome"] == "chr1"]
    assert len(c1_split) == 2
    left_end = int(c1_split.iloc[0]["end"])
    right_start = int(c1_split.iloc[1]["start"])
    gap_lo = left_end - 150_000
    gap_hi = right_start + 150_000
    grouping = bcnv.group_clones(
        split_calls,
        options=api.SubclonalMixtureOptions(
            restarts=1,
            clonal_anchor=False,
            nuisance=api.SegmentNuisanceOptions(
                rna_drift_sd=0.055, reference_bias_sd=0.20
            ),
        ),
    )
    prof = bcnv.ClonalProfileResult(
        segments=pd.DataFrame(
            [
                dict(
                    chromosome="chr1",
                    start=c1_start,
                    end=gap_lo,
                    mb=(gap_lo - c1_start) / 1e6,
                    n_active_genes=20,
                    state="1+0",
                    copy_number=1.0,
                    expected_fold=0.5,
                    obs_dosage=0.5,
                    het_gene_fraction=0.01,
                    n_allele_genes=20,
                    posterior_support=0.99,
                    is_baseline=False,
                    caveat="",
                    ancestral_supported=True,
                    allelic_status="resolved",
                ),
                dict(
                    chromosome="chr1",
                    start=gap_hi,
                    end=c1_end,
                    mb=(c1_end - gap_hi) / 1e6,
                    n_active_genes=20,
                    state="1+1",
                    copy_number=2.0,
                    expected_fold=1.0,
                    obs_dosage=1.0,
                    het_gene_fraction=0.70,
                    n_allele_genes=20,
                    posterior_support=0.98,
                    is_baseline=True,
                    caveat="",
                    ancestral_supported=True,
                    allelic_status="resolved",
                ),
            ]
        ),
        ploidy=2.0,
        ploidy_log_evidence={2.0: 0.0},
        kind="dual",
        metadata={"reference_mode": "reference_free"},
    )
    composed = bcnv.compose_clone_states(grouping, clonal_profile=prof)
    ctbl = composed.table()
    gap_rows = ctbl[
        (ctbl["chromosome"] == "chr1")
        & (ctbl["start"] >= gap_lo)
        & (ctbl["end"] <= gap_hi)
    ]
    assert not gap_rows.empty
    assert gap_rows["clonal_background"].isna().all()
    assert gap_rows["clonal_support"].isna().all()
    assert (
        gap_rows["call_source"].isin(["unassessed", "subclonal"])
        & ~gap_rows["call_source"].isin(["clonal_hmm", "composed"])
    ).all()


def test_compose_subinterval_and_loh_and_conflict_bf_forwarding():
    """compose_clone_states forwards conflict_bf/genes, excludes 0+0 from LOH, and refreshes split metrics."""
    from dataclasses import replace

    from _helpers import clone_states_grouping as grouping

    from barcodecnv.calling.clonal_hmm import ClonalProfileResult
    from barcodecnv.grouping.compose import _is_loh_label, compose_clone_states

    # 1. Homozygous deletion 0+0 is NOT LOH; hemizygous/CN-LOH a+0 (a>0) IS LOH.
    assert not _is_loh_label("0+0")
    assert not _is_loh_label("1+1")
    assert not _is_loh_label(None)
    assert _is_loh_label("1+0")
    assert _is_loh_label("2+0")
    assert _is_loh_label("3+0")

    # 2. Split assessed region across a clonal breakpoint clears parent metrics on marker-free pieces
    #    and recomputes subinterval metrics on covered pieces.
    grp = grouping(dual=True)
    cs = grp.call_clone_states(conflict_bf=50.0)
    assert cs.metadata["conflict_bf"] == pytest.approx(50.0)
    raw = cs.table()
    r0 = raw.iloc[0]
    chrom0 = str(r0["chromosome"])
    s0, e0 = int(r0["start"]), int(r0["end"])
    mid = 2_500_000  # Between the 2 Mb and 3 Mb point markers.
    # Construct a clonal profile splitting the first region in half, with a marker-free interval [mid, mid+1)
    cp_segs = pd.DataFrame(
        [
            dict(
                chromosome=chrom0,
                start=s0,
                end=mid,
                state="1+1",
                posterior_support=0.95,
                obs_dosage=1.0,
                expected_fold=1.0,
                is_baseline=True,
                caveat="",
                ancestral_supported=True,
                allelic_status="balanced",
                het_fraction=0.5,
                bound_sensitive=False,
            ),
            dict(
                chromosome=chrom0,
                start=mid,
                end=mid + 1,
                state="2+1",
                posterior_support=0.95,
                obs_dosage=1.5,
                expected_fold=1.5,
                is_baseline=False,
                caveat="",
                ancestral_supported=True,
                allelic_status="imbalanced",
                het_fraction=0.33,
                bound_sensitive=False,
            ),
            dict(
                chromosome=chrom0,
                start=mid + 1,
                end=e0,
                state="1+0",
                posterior_support=0.95,
                obs_dosage=0.5,
                expected_fold=0.5,
                is_baseline=False,
                caveat="",
                ancestral_supported=True,
                allelic_status="loh",
                callable_het_rate=0.05,
                bound_sensitive=False,
            ),
        ]
    )
    cp = ClonalProfileResult(
        kind="dual",
        ploidy=2.0,
        ploidy_log_evidence={2.0: 0.0},
        segments=cp_segs,
        metadata={"reference_mode": "external"},
    )
    comp = compose_clone_states(cs, clonal_profile=cp, anchor_subclonal_to_clonal=False)
    tbl = comp.table()
    r0_rows = tbl[
        tbl["region_id"].str.startswith(f"{r0['region_id']}.")
        & (tbl["group"] == int(r0["group"]))
    ]
    assert len(r0_rows) >= 2
    unassessed = r0_rows[r0_rows["call_source"] == "unassessed"]
    assert "informative_barcodes" not in tbl
    assert r0["informative_members"] == 5
    assert r0_rows["informative_members"].tolist() == [6, 0, 6]
    assert len(unassessed) == 1
    assert (unassessed["informative_members"] == 0).all()
    assert (unassessed["conflict_count"] == 0).all()
    assert (unassessed["conflicting_barcodes"] == "").all()
    assert unassessed["independent_phase_allele_log_bf"].isna().all()
    assert (unassessed["independent_phase_allele_support"] == "unassessed").all()

    # 3. enforce_clonal_loh=True state override refreshes allele_log_bf/allele_support
    #    instead of keeping the pre-override state's stale baseline 0.0 / "baseline".
    idx_11 = cs.state_labels.index("1+1")
    idx_20 = cs.state_labels.index("2+0")
    probs = np.full_like(cs.probabilities, 1e-6)
    probs[:, :, idx_11] = 0.70
    probs[:, :, idx_20] = 0.30
    probs = probs / probs.sum(axis=-1, keepdims=True)
    # Mark clone_metrics row 0 as originally baseline 1+1
    cm = cs.clone_metrics.copy()
    cm.loc[cm["region_id"] == r0["region_id"], "state"] = "1+1"
    cm.loc[cm["region_id"] == r0["region_id"], "independent_phase_allele_log_bf"] = 0.0
    cm.loc[cm["region_id"] == r0["region_id"], "independent_phase_allele_support"] = (
        "baseline"
    )
    cs_mod = replace(cs, probabilities=probs, clone_metrics=cm)
    cp_loh = ClonalProfileResult(
        kind="dual",
        ploidy=2.0,
        ploidy_log_evidence={2.0: 0.0},
        segments=pd.DataFrame(
            [
                dict(
                    chromosome=chrom0,
                    start=s0,
                    end=e0,
                    state="2+0",
                    posterior_support=0.95,
                    obs_dosage=1.0,
                    expected_fold=1.0,
                    is_baseline=False,
                    caveat="",
                    ancestral_supported=True,
                    allelic_status="loh",
                    callable_het_rate=0.05,
                    bound_sensitive=False,
                )
            ]
        ),
        metadata={"reference_mode": "external"},
    )
    comp_loh = compose_clone_states(
        cs_mod,
        clonal_profile=cp_loh,
        anchor_subclonal_to_clonal=False,
        enforce_clonal_loh=True,
    )
    loh_row = comp_loh.table()
    loh_row = loh_row[
        (loh_row["region_id"] == r0["region_id"])
        & (loh_row["group"] == int(r0["group"]))
    ].iloc[0]
    assert bool(loh_row["loh_conditioned"])
    assert loh_row["state"] == "2+0"
    assert loh_row["independent_phase_allele_support"] != "baseline"
