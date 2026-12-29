"""Regression tests for the v0.7.0 outputs contract and TSV serialization."""

from __future__ import annotations

import gzip
import json
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from _helpers import _synthetic_clonal_hmm_bundle, _synthetic_dual_bundle

import barcodecnv as bc
from barcodecnv.calling import clonal_hmm as clonal_hmm_mod
from barcodecnv.prep.evidence import with_reference

_FORBIDDEN_REPR_RE = re.compile(
    r"\bnp\.(?:float|int|bool|str)\w*\(|\('[^']*'|^\(|,\s*np\."
)


def _assert_offline_page(out):
    files = set(json.loads((out / "summary.json").read_text())["files"])
    linked = set()

    class Links(HTMLParser):
        def handle_starttag(self, tag, attrs):
            assert tag != "script"
            for key, value in attrs:
                if key in ("src", "href") and not value.startswith("#"):
                    assert (out / unquote(value)).is_file()
                    linked.add(unquote(value))

    page = (out / "index.html").read_text()
    Links().feed(page)
    assert "Clone membership" in page
    assert linked == files - {"index.html"}


def _iter_tsv_files(root: Path):
    for p in sorted(root.rglob("*.tsv")):
        yield p
    for p in sorted(root.rglob("*.tsv.gz")):
        yield p


def _assert_clean_tsvs(root: Path):
    tsvs = list(_iter_tsv_files(root))
    assert tsvs, f"expected TSV outputs under {root}"
    for path in tsvs:
        text = (
            gzip.open(path, "rt", encoding="utf-8").read()
            if path.suffix == ".gz"
            else path.read_text(encoding="utf-8")
        )
        for lineno, line in enumerate(text.splitlines(), start=1):
            for field in line.split("\t"):
                assert not _FORBIDDEN_REPR_RE.search(field), (
                    f"ugly Python/NumPy repr in {path.relative_to(root)}:{lineno}: {field!r}"
                )
                assert not (field.startswith("(") and field.endswith(")")), (
                    f"raw Python tuple in {path.relative_to(root)}:{lineno}: {field!r}"
                )


@pytest.mark.parametrize("ref_mode", ["self", "external"])
def test_v07_outputs_contract_triad_plots_and_clean_tsvs(
    tmp_path, monkeypatch, ref_mode
):
    prep = _synthetic_clonal_hmm_bundle(dual=True, ploidy=2)
    if ref_mode == "self":
        prep = with_reference(prep, "self")

    clonal_calls = {"count": 0}
    orig_infer_clonal = clonal_hmm_mod.infer_clonal_profile

    def counting_infer_clonal(*args, **kwargs):
        clonal_calls["count"] += 1
        return orig_infer_clonal(*args, **kwargs)

    monkeypatch.setattr(clonal_hmm_mod, "infer_clonal_profile", counting_infer_clonal)

    out = tmp_path / f"run_{ref_mode}"
    res = bc.infer(
        prep,
        out=out,
        model=bc.HaplotypeCNModel1(depth_family="nb"),
        options=bc.InferenceOptions(
            reference_mode="self" if ref_mode == "self" else "external",
            search_threads=1,
            likelihood_threads=1,
        ),
    )

    # Under self-ref, Stage 2 already ran clonal HMM and save() reuses it (1 call).
    # Under external-ref, save() runs it once using the shrunk external reference.
    assert clonal_calls["count"] == 1

    # Top-level triad + core files
    assert (out / "groups.tsv").is_file()
    grp_df = pd.read_csv(out / "groups.tsv", sep="\t")
    assert list(grp_df.columns[:4]) == ["barcode_id", "barcode", "group", "cells"]
    assert set(grp_df["barcode_id"]) == {f"B{i}" for i in range(1, len(grp_df) + 1)}
    # B1 must be the highest-cell barcode (deterministic, independent of grouping)
    b1_row = grp_df.loc[grp_df["barcode_id"] == "B1"].iloc[0]
    assert int(b1_row["cells"]) == int(grp_df["cells"].max())
    assert (out / "clonal_segments.tsv").is_file()
    assert (out / "clone_states.tsv").is_file()
    assert (out / "informativeness.tsv").is_file()
    assert (out / "summary.json").is_file()
    assert (out / "snapshot/stage.json").is_file()
    _assert_offline_page(out)
    assert not (out / "stage.json").exists()
    assert not (out / "stage_arrays.npz").exists()
    assert not (out / "grouping.json").exists()
    assert not (out / "calls").exists()
    assert not (out / "segmentation").exists()

    summary = json.loads((out / "summary.json").read_text())
    assert summary["clonal_segments"]["status"] == "written"
    assert summary["clonal_segments"]["path"] == "clonal_segments.tsv"
    assert summary["clone_states"]["status"] == "written"
    assert summary["clone_states"]["path"] == "clone_states.tsv"
    assert summary["segmentation"] == {"status": "skipped", "reason": "not_requested"}
    assert summary["snapshot"] == {"status": "written", "path": "snapshot"}

    # Purely clonal fixture has 0 subclonal regions -> subclonal_states.tsv skipped cleanly
    assert summary["subclonal_states"] == {
        "status": "skipped",
        "reason": "no_subclonal_regions",
    }
    assert not (out / "subclonal_states.tsv").exists()

    # Plots live inside plots/, never cluttering root
    assert not list(out.glob("*.png"))
    assert not list(out.glob("*.pdf"))
    for stem in (
        "calls_genome_unpooled",
        "calls_genome_pooled",
        "signals",
        "clonal_segments",
        "subclonal_states",
        "subclonal_states_regions",
        "clone_states",
    ):
        assert (out / "plots" / f"{stem}.png").is_file()
        assert (out / "plots" / f"{stem}.pdf").is_file()
    assert not (out / "plots/informativeness.png").exists()

    # Zero np.float64(...) or Python tuple reprs across every single TSV / TSV.GZ
    _assert_clean_tsvs(out)

    # Detached load_result() works from snapshot/ without prepared.h5
    detached = bc.load_result(out)
    assert detached.calls.prepared is None
    pd.testing.assert_frame_equal(detached.groups_table(), res.groups_table())
    pd.testing.assert_frame_equal(
        detached.clonal_segments_table(), res.clonal_segments_table()
    )
    pd.testing.assert_frame_equal(
        detached.clone_states_table(), res.clone_states_table()
    )
    fig = detached.plot_summary()
    plt.close(fig)

    with pytest.raises(ValueError, match="prepared"):
        detached.plot_signals()
    with pytest.raises(ValueError, match="prepared"):
        detached.calls.barcode_cn_table()

    # Reattaching prepared verifies fingerprint, restores effective reference_fractions, and unlocks signals
    reattached = bc.load_result(out, prepared=prep)
    assert reattached.calls.prepared is not None
    np.testing.assert_allclose(
        reattached.calls.prepared.bundle.reference_fractions,
        res.calls.prepared.bundle.reference_fractions,
    )
    fig_sig = reattached.plot_signals()
    # Dual signals + bottom clonal gene-detection panel = 4 axes
    assert len(fig_sig.axes) >= 4
    plt.close(fig_sig)

    # Mismatched prepared evidence must be rejected by fingerprint check
    wrong_prep = _synthetic_clonal_hmm_bundle(dual=True, ploidy=3)
    with pytest.raises(ValueError, match="fingerprint"):
        bc.load_result(out, prepared=wrong_prep)


def test_subclonal_filtering_region_plots_opt_in_segmentation_and_no_snapshot(tmp_path):
    prep = with_reference(_synthetic_dual_bundle(seed=123), "self")
    out = tmp_path / "subclonal_run"
    res = bc.infer(
        prep,
        out=out,
        model=bc.HaplotypeCNModelLarge(baseline_ploidy=2, depth_family="nb"),
        options=bc.InferenceOptions(
            reference_mode="self",
            search_threads=1,
            likelihood_threads=1,
            save_segmentation=True,
        ),
    )

    summary = json.loads((out / "summary.json").read_text())
    assert summary["subclonal_states"]["status"] == "written"
    n_sub_regions = summary["subclonal_states"]["n_regions"]
    assert n_sub_regions >= 1

    # subclonal_states.tsv contains ONLY varying/subclonal segments (no blank/NaN states)
    sub_df = pd.read_csv(out / "subclonal_states.tsv", sep="\t")
    assert sub_df["region_id"].nunique() == n_sub_regions
    assert sub_df["state"].notna().all()
    assert (
        sub_df["contrast"].tolist() == res.subclonal_states_table()["contrast"].tolist()
    )
    primary = sub_df.loc[sub_df["contrast"] == "primary_contrast", "region_id"]
    assert summary["reporting"]["primary_contrasts"] == primary.nunique()
    groups = pd.read_table(out / "groups.tsv")
    assert (
        summary["reporting"]["primary_groups"]
        == groups.loc[groups.primary, "group"].nunique()
    )

    # Zoomed per-subclonal-region plots are off by default, opt-in via region_plots=True
    assert summary["plotting"]["region_plots"] is False
    assert not (out / "plots/regions").exists()

    with_regions = tmp_path / "with_regions"
    res.save(with_regions, region_plots=True, snapshot=False)
    assert (
        json.loads((with_regions / "summary.json").read_text())["plotting"][
            "region_plots"
        ]
        is True
    )
    manifest = json.loads((with_regions / "summary.json").read_text())
    _assert_offline_page(with_regions)
    assert manifest["files"] == sorted(
        p.relative_to(with_regions).as_posix()
        for p in with_regions.rglob("*")
        if p.is_file()
    )
    assert manifest["groups"]["path"] == "groups.tsv"
    assert manifest["informativeness"]["path"] == "informativeness.tsv"
    assert (manifest["phase_edges"]["status"] == "written") == (
        with_regions / "phase_edges.tsv"
    ).exists()
    figures = manifest["plotting"]["figures"]
    assert figures["regions"]["n_regions"] == n_sub_regions
    assert set(figures["signals"]["paths"]) <= set(manifest["files"])
    assert summary["plotting"]["figures"]["regions"]["reason"] == "not_requested"
    region_pngs = sorted((with_regions / "plots/regions").glob("*.png"))
    region_pdfs = sorted((with_regions / "plots/regions").glob("*.pdf"))
    assert len(region_pngs) == n_sub_regions
    assert len(region_pdfs) == n_sub_regions

    # Opt-in segmentation/ directory is written cleanly without prepared.h5 or profiles.tsv
    seg_dir = out / "segmentation"
    assert summary["segmentation"] == {"status": "written", "path": "segmentation"}
    assert seg_dir.is_dir()
    assert not (seg_dir / "prepared.h5").exists()
    assert not (seg_dir / "profiles.tsv").exists()
    assert not (seg_dir / "profiles.tsv.gz").exists()
    assert not (seg_dir / "informativeness.tsv").exists()
    assert not (seg_dir / "region_evidence").exists()
    assert (seg_dir / "region_evidence.tsv").is_file()
    assert (seg_dir / "barcode_cn.tsv.gz").is_file()
    assert not (seg_dir / "barcode_cn.tsv").exists()

    segs_df = pd.read_csv(seg_dir / "segments.tsv", sep="\t")
    assert "n_markers" in segs_df.columns
    assert "marker_indices" not in segs_df.columns
    assert (segs_df["n_markers"] > 0).all()

    _assert_clean_tsvs(out)

    # Opting out of snapshot skips snapshot/ cleanly
    no_snap = tmp_path / "no_snap"
    res.save(no_snap, plots=False, snapshot=False)
    assert not (no_snap / "snapshot").exists()
    manifest = json.loads((no_snap / "summary.json").read_text())
    _assert_offline_page(no_snap)
    assert manifest["plotting"]["status"] == "skipped"
    assert manifest["plotting"]["reason"] == "not_requested"
    assert not any(path.startswith("plots/") for path in manifest["files"])
    assert json.loads((no_snap / "summary.json").read_text())["snapshot"] == {
        "status": "skipped",
        "reason": "not_requested",
    }


def test_profiles_omitted_by_default_and_gzipped_when_requested(tmp_path):
    from _helpers import count_boundary_fit as fit_counts
    from _helpers import count_boundary_prepared as make_counts_prepared

    cn = np.full((4, 24), 2, dtype=int)
    cn[:2, 8:16] = 3
    calls = fit_counts(make_counts_prepared(cn))
    assert not calls.profiles.empty

    default_out = tmp_path / "default_calls"
    calls.save(default_out)
    assert not (default_out / "profiles.tsv").exists()
    assert not (default_out / "profiles.tsv.gz").exists()
    assert (default_out / "snapshot/stage.json").is_file()
    _assert_clean_tsvs(default_out)

    with_prof = tmp_path / "with_profiles"
    calls.save(with_prof, write_profiles=True)
    assert (with_prof / "profiles.tsv.gz").is_file()
    prof_df = pd.read_csv(with_prof / "profiles.tsv.gz", sep="\t")
    assert len(prof_df) == len(calls.profiles)
    _assert_clean_tsvs(with_prof)


def test_stage2_segment_log_likelihoods_roundtrip_and_drive_tables_and_plots(tmp_path):
    from dataclasses import replace

    prep = with_reference(_synthetic_dual_bundle(seed=123), "self")
    out = tmp_path / "stage2_ev"
    res = bc.infer(
        prep,
        out=out,
        model=bc.HaplotypeCNModelLarge(baseline_ploidy=2, depth_family="nb"),
        options=bc.InferenceOptions(
            reference_mode="self",
            search_threads=1,
            likelihood_threads=1,
        ),
    )
    assert res.segment_log_likelihoods is not None
    assert res.segment_offset_log_likelihoods is not None
    assert res.segment_offset_log_weights is not None
    detached = bc.load_result(out)
    assert detached.segment_log_likelihoods is not None
    assert detached.segment_offset_log_likelihoods is not None
    assert detached.segment_offset_log_weights is not None
    np.testing.assert_allclose(
        detached.segment_log_likelihoods,
        res.segment_log_likelihoods,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        detached.segment_offset_log_likelihoods,
        res.segment_offset_log_likelihoods,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        detached.segment_offset_log_weights,
        res.segment_offset_log_weights,
    )

    # Prove call_clone_states, informativeness_table, and barcode_segment_posteriors
    # consume Stage-2 segment_log_likelihoods rather than stale Stage-1/Layer-1 values.
    labels, _, _ = res.effective_segment_log_likelihoods()
    i_20 = labels.index("2+0")
    forced = np.full_like(res.segment_log_likelihoods, -100.0)
    forced[:, :, i_20] = 0.0
    swapped = replace(
        res,
        segment_log_likelihoods=forced,
        segment_offset_log_likelihoods=None,
        segment_offset_log_weights=None,
        subclonal_states=None,
        composed_clone_states=None,
    )
    _, post = swapped.barcode_segment_posteriors()
    assert np.all(post.argmax(-1) == i_20)
    inf = swapped.informativeness_table()
    assert (inf["posterior_state"] == "2+0").all()
    assert (inf["likelihood_state"] == "2+0").all()
    cs = swapped.call_clone_states(allow_self_ref_clonal=True).table()
    assert (cs["state"].dropna() == "2+0").all()


def test_fingerprint_rejects_same_cohort_different_phase_counts_and_membership(
    tmp_path,
):
    from dataclasses import replace

    from barcodecnv.calling.shared_boundary_result import prepared_fingerprint

    prep = with_reference(_synthetic_dual_bundle(seed=123), "self")
    out = tmp_path / "fp_run"
    bc.infer(
        prep,
        out=out,
        model=bc.HaplotypeCNModelLarge(baseline_ploidy=2, depth_family="nb"),
        options=bc.InferenceOptions(
            reference_mode="self",
            search_threads=1,
            likelihood_threads=1,
        ),
    )

    # 1. Swapping H1/H2 on the exact same cohort (different Beagle phase) must fail
    flipped_alleles = replace(prep.alleles, h1=prep.alleles.h2, h2=prep.alleles.h1)
    flipped_prep = replace(prep, alleles=flipped_alleles)
    assert prepared_fingerprint(flipped_prep) != prepared_fingerprint(prep)
    with pytest.raises(ValueError, match="fingerprint"):
        bc.load_result(out, prepared=flipped_prep)

    # 2. Changing physical_transitions on the same cohort must fail
    n_loci = len(prep.alleles.positions)
    pt = np.broadcast_to(
        np.log(np.array([[0.99, 0.01], [0.01, 0.99]])), (max(0, n_loci - 1), 2, 2)
    ).copy()
    pt_prep = replace(prep, alleles=replace(prep.alleles, physical_transitions=pt))
    assert prepared_fingerprint(pt_prep) != prepared_fingerprint(prep)
    with pytest.raises(ValueError, match="fingerprint"):
        bc.load_result(out, prepared=pt_prep)

    # 3. Perturbing expression counts (while preserving library sizes) must fail
    expr_dense = prep.counts.bundle.expression.toarray().copy()
    nz_genes = np.flatnonzero(expr_dense[:, 0] > 0)
    expr_dense[nz_genes[0], 0] -= 1
    expr_dense[nz_genes[1], 0] += 1
    from scipy.sparse import csc_matrix

    counts_mod = replace(
        prep.counts,
        bundle=replace(prep.counts.bundle, expression=csc_matrix(expr_dense)),
    )
    expr_prep = replace(prep, counts=counts_mod)
    assert prepared_fingerprint(expr_prep) != prepared_fingerprint(prep)
    with pytest.raises(ValueError, match="fingerprint"):
        bc.load_result(out, prepared=expr_prep)

    # 4. Reassigning a cell to a different barcode must fail
    labels_mod = list(prep.counts.bundle.barcode_labels)
    other_bc = next(b for b in prep.counts.bundle.barcodes if b != labels_mod[0])
    labels_mod[0] = other_bc
    bc_mod_counts = replace(
        prep.counts,
        bundle=replace(prep.counts.bundle, barcode_labels=tuple(labels_mod)),
    )
    bc_mod_prep = replace(prep, counts=bc_mod_counts)
    assert prepared_fingerprint(bc_mod_prep) != prepared_fingerprint(prep)
    with pytest.raises(ValueError, match="fingerprint"):
        bc.load_result(out, prepared=bc_mod_prep)

    # 5. Changing ONLY reference_fractions must remain accepted (for post-anchor reattach)
    ref_mod = prep.counts.bundle.reference_fractions * 0.5
    ref_mod_prep = replace(
        prep,
        counts=replace(
            prep.counts,
            bundle=replace(prep.counts.bundle, reference_fractions=ref_mod),
        ),
    )
    assert prepared_fingerprint(ref_mod_prep) == prepared_fingerprint(prep)
    reattached = bc.load_result(out, prepared=ref_mod_prep)
    assert reattached.calls.prepared is not None


def test_group_clones_repeat_is_idempotent_for_clonal_anchors(tmp_path):
    from dataclasses import replace

    from barcodecnv.grouping.compose import apply_clonal_self_ref_anchors
    from barcodecnv.grouping.subclonal_mixture import (
        SubclonalMixtureOptions,
        group_subclonal_mixture,
    )

    prep = with_reference(_synthetic_dual_bundle(seed=123), "self")
    opts = bc.InferenceOptions(
        reference_mode="self",
        search_threads=1,
        likelihood_threads=1,
    )
    calls = bc.call_boundaries(
        prep,
        model=bc.HaplotypeCNModelLarge(baseline_ploidy=2, depth_family="nb"),
        options=opts,
    )
    g_opts = SubclonalMixtureOptions(
        reference_mode="self",
        clonal_anchor=True,
        threads=1,
    )

    # Verify apply_clonal_self_ref_anchors itself is strictly idempotent via calls.metadata
    orig_ref = calls.prepared.bundle.reference_fractions.copy()
    orig_mu = float(calls.parameters.mu)
    fake_anchor = [
        {"chromosome": "chr1", "start": 0, "end": 250_000_000, "expected_fold": 1.5}
    ]
    a1, shift1, ch1 = apply_clonal_self_ref_anchors(calls, fake_anchor)
    assert ch1 and a1 is not None
    assert a1.metadata["self_reference_clonal_debiased"] is True
    a2, shift2, ch2 = apply_clonal_self_ref_anchors(a1, fake_anchor)
    assert not ch2
    assert shift2 == pytest.approx(shift1)
    np.testing.assert_allclose(
        a2.prepared.bundle.reference_fractions,
        a1.prepared.bundle.reference_fractions,
    )
    assert float(a2.parameters.mu) == pytest.approx(float(a1.parameters.mu))

    # Undoing anchors restores exact original unanchored reference_fractions & mu
    unanchored, shift0, ch0 = apply_clonal_self_ref_anchors(a1, [])
    assert ch0 and unanchored is not None
    assert shift0 == pytest.approx(0.0)
    assert unanchored.metadata["self_reference_clonal_debiased"] is False
    np.testing.assert_allclose(
        unanchored.prepared.bundle.reference_fractions, orig_ref, rtol=1e-12
    )
    assert float(unanchored.parameters.mu) == pytest.approx(orig_mu, abs=1e-12)

    # End-to-end repeated group_subclonal_mixture(result.calls) including after snapshot reattach
    r1 = group_subclonal_mixture(calls, options=g_opts)
    r2 = group_subclonal_mixture(r1.grouping.calls, options=g_opts)
    np.testing.assert_allclose(
        r2.grouping.calls.prepared.bundle.reference_fractions,
        r1.grouping.calls.prepared.bundle.reference_fractions,
    )
    assert r2.objective == pytest.approx(r1.objective, abs=1e-9)
    np.testing.assert_array_equal(r2.grouping.groups, r1.grouping.groups)
    np.testing.assert_allclose(
        r2.grouping.segment_offset_log_likelihoods,
        r1.grouping.segment_offset_log_likelihoods,
        equal_nan=True,
    )

    out = tmp_path / "anchor_snap"
    r1.grouping.save(out, plots=False)
    # Also simulate reattaching an originally external-referenced prepared.h5
    # to a self-fallback snapshot: is_self_referenced provenance must be restored.
    ext_counts_prov = dict(prep.counts.provenance)
    ext_counts_prov["reference"] = {"kind": "external", "source": "external"}
    ext_dual_prov = dict(prep.provenance)
    ext_dual_prov["reference"] = {"kind": "external", "source": "external"}
    ext_dual_prov["counts"] = ext_counts_prov
    ext_prep = replace(
        prep,
        counts=replace(prep.counts, provenance=ext_counts_prov),
        provenance=ext_dual_prov,
    )
    reloaded = bc.load_result(out, prepared=ext_prep)
    assert reloaded.calls.is_self_referenced is True
    r3 = group_subclonal_mixture(reloaded.calls, options=g_opts)
    np.testing.assert_allclose(
        r3.grouping.calls.prepared.bundle.reference_fractions,
        r1.grouping.calls.prepared.bundle.reference_fractions,
    )
    assert r3.objective == pytest.approx(r1.objective, abs=1e-9)
    np.testing.assert_array_equal(r3.grouping.groups, r1.grouping.groups)

    # Disabling clonal_anchor on already-anchored calls cleanly restores original ref
    r_no_anchor = group_subclonal_mixture(
        r1.grouping.calls, options=replace(g_opts, clonal_anchor=False)
    )
    assert r_no_anchor.grouping.metadata["self_reference_clonal_debiased"] is False
    np.testing.assert_allclose(
        r_no_anchor.grouping.calls.prepared.bundle.reference_fractions,
        orig_ref,
        rtol=1e-12,
    )


def test_clone_states_pools_barcodes_before_offset_integration(tmp_path):
    from dataclasses import replace

    from scipy.special import logsumexp, softmax

    prep = with_reference(_synthetic_dual_bundle(seed=123), "self")
    res = bc.infer(
        prep,
        model=bc.HaplotypeCNModelLarge(baseline_ploidy=2, depth_family="nb"),
        options=bc.InferenceOptions(
            reference_mode="self",
            search_threads=1,
            likelihood_threads=1,
        ),
    )
    labels, _, _ = res.effective_segment_log_likelihoods()
    n_bc = len(res.calls.barcodes)
    n_seg = len(res.calls.segments)
    n_st = len(labels)
    assert n_bc >= 2 and n_seg >= 1 and n_st >= 2

    # Construct a 2-offset grid where per-barcode marginalization favors state 0,
    # while pooling clone members at each offset node first favors state 1:
    # w = [0.25, 0.75]; state 0 has ll = 0 at both offsets;
    # state 1 has ll = +1.0 at q=0 and -20.0 at q=1 for every barcode.
    # Per barcode: log(0.25*e^1) = -0.386 < 0 -> state 0 wins individually.
    # For a clone of >= 2 barcodes: log(0.25*e^{k}) >= +0.614 > 0 -> state 1 wins jointly!
    mu_w = np.log(np.array([0.25, 0.75], dtype=float))
    grid_ll = np.full((2, n_bc, n_seg, n_st), -50.0, dtype=float)
    grid_ll[:, :, :, 0] = 0.0
    grid_ll[0, :, :, 1] = 1.0
    grid_ll[1, :, :, 1] = -20.0
    marg_ll = logsumexp(grid_ll + mu_w[:, None, None, None], axis=0)

    uniform_prior = [1.0 / n_st] * n_st
    meta = dict(res.metadata)
    meta["state_labels"] = list(labels)
    meta["state_prior"] = uniform_prior

    test_res = replace(
        res,
        groups=np.ones(n_bc, dtype=int),
        metadata=meta,
        segment_log_likelihoods=marg_ll,
        segment_offset_log_likelihoods=grid_ll,
        segment_offset_log_weights=mu_w,
        subclonal_states=None,
        composed_clone_states=None,
    )

    # Unpooled per-barcode posteriors favor state 0
    _, ind_post = test_res.barcode_segment_posteriors()
    assert np.all(ind_post.argmax(-1) == 0)

    # Pooled clone states integrate shared offset AFTER summing clone members -> state 1
    cs = test_res.call_clone_states(allow_self_ref_clonal=True)
    expected_joint_ll = np.array(
        [
            logsumexp(mu_w + 0.0),
            logsumexp(mu_w + np.array([1.0 * n_bc, -20.0 * n_bc])),
        ]
    )
    expected_p1 = float(softmax(expected_joint_ll)[1])
    assert cs.probabilities[0, 0, 1] == pytest.approx(expected_p1, abs=1e-6)
    assert (cs.table()["state"] == labels[1]).all()

    # Roundtrip through v2 snapshot preserves joint-offset grid & pooled state calls
    out = tmp_path / "offset_grid_snap"
    test_res.save(out, plots=False)
    reloaded = bc.load_result(out, prepared=prep)
    cs_reloaded = reloaded.call_clone_states(allow_self_ref_clonal=True)
    np.testing.assert_allclose(cs_reloaded.probabilities, cs.probabilities)


def test_pooled_genome_plot_matches_before_and_after_save(tmp_path):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    prep = with_reference(_synthetic_dual_bundle(seed=123), "self")
    res = bc.infer(
        prep,
        model=bc.HaplotypeCNModelLarge(baseline_ploidy=2, depth_family="nb"),
        options=bc.InferenceOptions(
            reference_mode="self",
            search_threads=1,
            likelihood_threads=1,
        ),
    )
    assert res.composed_clone_states is not None
    assert res.subclonal_states is not None
    # Also exercise on-demand resolution before save() when cleared (e.g. direct group_clones)
    res.composed_clone_states = None
    res.subclonal_states = None

    def _rect_signature(fig):
        from matplotlib.collections import PolyCollection

        ax = fig.axes[0]
        sig = []
        for col in ax.collections:
            if isinstance(col, PolyCollection):
                fcs = col.get_facecolors()
                hatch = col.get_hatch()
                for i, path in enumerate(col.get_paths()):
                    verts = tuple(
                        (round(float(x), 6), round(float(y), 6))
                        for x, y in path.vertices
                    )
                    fc = tuple(round(float(c), 4) for c in fcs[min(i, len(fcs) - 1)])
                    sig.append((verts, fc, hatch))
        for r in ax.patches:
            if isinstance(r, Rectangle):
                sig.append(
                    (
                        round(r.get_x(), 6),
                        round(r.get_y(), 6),
                        round(r.get_width(), 6),
                        round(r.get_height(), 6),
                        tuple(round(c, 4) for c in r.get_facecolor()),
                        r.get_hatch(),
                    )
                )
        return sig

    fig_before = res.plot_summary(pooled=True)
    try:
        sig_before = _rect_signature(fig_before)
    finally:
        plt.close(fig_before)

    saved_dir = tmp_path / "saved_for_plot"
    res.save(saved_dir, plots=False)
    assert res.composed_clone_states is None
    assert res.subclonal_states is None

    reloaded = bc.load_result(saved_dir, prepared=prep)
    assert reloaded.composed_clone_states is not None
    assert reloaded.subclonal_states is not None

    fig_after = reloaded.plot_summary(pooled=True)
    try:
        sig_after = _rect_signature(fig_after)
    finally:
        plt.close(fig_after)

    assert len(sig_before) > 0
    assert sig_before == sig_after


def test_v1_snapshot_rejected_and_standalone_state_saves_require_fresh_dir(tmp_path):
    prep = with_reference(_synthetic_dual_bundle(seed=123), "self")
    out = tmp_path / "v2_run"
    res = bc.infer(
        prep,
        out=out,
        model=bc.HaplotypeCNModelLarge(baseline_ploidy=2, depth_family="nb"),
        options=bc.InferenceOptions(
            reference_mode="self",
            search_threads=1,
            likelihood_threads=1,
        ),
    )

    # Standalone CloneStateCallResult.save() and ComposedCloneStatesResult.save()
    # must reject existing directories so stale snapshots cannot survive beside new TSVs.
    cs = res.call_clone_states()
    cs_dir = tmp_path / "cs_out"
    cs.save(cs_dir, snapshot=True)
    with pytest.raises(FileExistsError):
        cs.save(cs_dir, snapshot=False)

    comp = res.composed_clone_states
    assert comp is not None
    comp_dir = tmp_path / "comp_out"
    comp.save(comp_dir, snapshot=True)
    with pytest.raises(FileExistsError):
        comp.save(comp_dir, snapshot=False)

    # Legacy schema version 1 snapshots are rejected with a clear v0.7.0 message.
    manifest_path = out / "snapshot/stage.json"
    spec = json.loads(manifest_path.read_text())
    spec["version"] = 1
    manifest_path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="schema version 1 is no longer supported"):
        bc.load_result(out)


def test_reattach_raw_input_preserves_self_reference_mode_for_regrouping(tmp_path):
    from barcodecnv.grouping.subclonal_mixture import (
        SubclonalMixtureOptions,
        group_subclonal_mixture,
    )

    # Start from raw prepared evidence WITHOUT self-reference provenance
    raw_prep = _synthetic_dual_bundle(seed=123)
    out = tmp_path / "infer_self_from_raw"
    res = bc.infer(
        raw_prep,
        reference="self",
        out=out,
        model=bc.HaplotypeCNModelLarge(baseline_ploidy=2, depth_family="nb"),
        options=bc.InferenceOptions(
            reference_mode="auto",
            search_threads=1,
            likelihood_threads=1,
        ),
    )
    assert res.calls.is_self_referenced is True

    reloaded = bc.load_result(out, prepared=raw_prep)
    assert reloaded.calls.is_self_referenced is True

    g_opts = SubclonalMixtureOptions(reference_mode="auto", threads=1)
    r_live = group_subclonal_mixture(res.calls, options=g_opts)
    r_reattached = group_subclonal_mixture(reloaded.calls, options=g_opts)
    assert (
        r_reattached.grouping.metadata["reference_mode_used"]
        == (r_live.grouping.metadata["reference_mode_used"])
    )
    assert r_reattached.grouping.metadata["reference_mode_used"] == "self_input"
    assert r_reattached.objective == pytest.approx(r_live.objective, abs=1e-9)
    np.testing.assert_allclose(
        r_reattached.grouping.calls.prepared.bundle.reference_fractions,
        r_live.grouping.calls.prepared.bundle.reference_fractions,
    )


def test_cohort_table_uses_stage2_joint_offset_grid_when_stage1_disagrees():
    from dataclasses import replace

    from scipy.special import logsumexp

    prep = with_reference(_synthetic_dual_bundle(seed=123), "self")
    res = bc.infer(
        prep,
        model=bc.HaplotypeCNModelLarge(baseline_ploidy=2, depth_family="nb"),
        options=bc.InferenceOptions(
            reference_mode="self",
            search_threads=1,
            likelihood_threads=1,
        ),
    )
    labels, _, _ = res.effective_segment_log_likelihoods()
    n_bc = len(res.calls.barcodes)
    n_seg = len(res.calls.segments)
    n_st = len(labels)
    assert n_bc >= 4 and n_seg >= 2

    i_11 = labels.index("1+1")
    i_21 = labels.index("2+1")
    groups = np.array([1 if i < n_bc // 2 else 2 for i in range(n_bc)], dtype=int)

    # Make Stage-1 assess_regions() strongly disagree between clone 1 (1+1) and clone 2 (2+1),
    # while the Stage-2 joint-offset grid strongly favors 1+1 in BOTH clones at every offset.
    e_s1 = res.calls.assess_regions()
    s1_ll = np.full_like(e_s1.log_likelihoods, -40.0)
    s1_ll[groups == 1, :, i_11] = 0.0
    s1_ll[groups == 2, :, i_21] = 0.0
    calls_disagree = replace(
        res.calls, state_evidence=replace(e_s1, log_likelihoods=s1_ll)
    )

    mu_w = np.log(np.array([0.4, 0.6], dtype=float))
    s2_grid = np.full((2, n_bc, n_seg, n_st), -30.0, dtype=float)
    s2_grid[:, :, :, i_11] = 0.0
    s2_marg = logsumexp(s2_grid + mu_w[:, None, None, None], axis=0)

    meta = dict(res.metadata)
    meta["state_labels"] = list(labels)
    meta["state_prior"] = [1.0 / n_st] * n_st

    swapped = replace(
        res,
        calls=calls_disagree,
        groups=groups,
        metadata=meta,
        segment_log_likelihoods=s2_marg,
        segment_offset_log_likelihoods=s2_grid,
        segment_offset_log_weights=mu_w,
        subclonal_states=None,
        composed_clone_states=None,
    )
    cs = swapped.call_clone_states(allow_self_ref_clonal=True)
    assert (cs.table()["state"] == "1+1").all()

    cohort = cs.cohort_table()
    assert (cohort["p_different_genotypes"] < 1e-10).all()
    assert (cohort["p_all_baseline"] > 0.999999).all()
    assert (cohort["log_bf_different_vs_common"] < -20.0).all()


def test_reattach_restores_reference_mode_in_both_directions(tmp_path):
    from barcodecnv.calling.clonal_hmm import _resolve_external_reference_map
    from barcodecnv.grouping.subclonal_mixture import (
        SubclonalMixtureOptions,
        group_subclonal_mixture,
    )

    raw = _synthetic_dual_bundle(seed=123)
    b = raw.bundle
    ext_profile = {
        str(g): float(v)
        for g, v in zip(b.gene_ids, b.reference_fractions)
        if float(v) > 0
    }
    assert len(ext_profile) == len(b.gene_ids)

    # Direction 1: self-referenced prepared -> infer(..., reference=ext_profile, reference_mode="external")
    self_prep = with_reference(raw, "self")
    out_ext = tmp_path / "self_to_ext"
    res_ext = bc.infer(
        self_prep,
        reference=ext_profile,
        out=out_ext,
        model=bc.HaplotypeCNModelLarge(baseline_ploidy=2, depth_family="nb"),
        options=bc.InferenceOptions(
            reference_mode="external",
            search_threads=1,
            likelihood_threads=1,
        ),
    )
    assert res_ext.calls.is_self_referenced is False
    reloaded_ext = bc.load_result(out_ext, prepared=self_prep)
    assert reloaded_ext.calls.is_self_referenced is False

    ext_opts = SubclonalMixtureOptions(reference_mode="external", threads=1)
    g_live_ext = group_subclonal_mixture(res_ext.calls, options=ext_opts)
    g_rel_ext = group_subclonal_mixture(reloaded_ext.calls, options=ext_opts)
    assert g_rel_ext.grouping.metadata["reference_mode_used"] == "external"
    assert g_rel_ext.objective == pytest.approx(g_live_ext.objective, abs=1e-9)
    np.testing.assert_allclose(
        g_rel_ext.grouping.calls.prepared.bundle.reference_fractions,
        g_live_ext.grouping.calls.prepared.bundle.reference_fractions,
    )
    live_ext_ref = _resolve_external_reference_map(res_ext.calls, None)
    rel_ext_ref = _resolve_external_reference_map(reloaded_ext.calls, None)
    assert live_ext_ref is not None and rel_ext_ref is not None
    assert set(rel_ext_ref) == set(live_ext_ref)
    for k in live_ext_ref:
        assert rel_ext_ref[k] == pytest.approx(live_ext_ref[k])

    # Direction 2: external-referenced prepared -> infer(..., reference="self")
    ext_prep = with_reference(raw, ext_profile)
    out_self = tmp_path / "ext_to_self"
    res_self = bc.infer(
        ext_prep,
        reference="self",
        out=out_self,
        model=bc.HaplotypeCNModelLarge(baseline_ploidy=2, depth_family="nb"),
        options=bc.InferenceOptions(
            reference_mode="auto",
            search_threads=1,
            likelihood_threads=1,
        ),
    )
    assert res_self.calls.is_self_referenced is True
    reloaded_self = bc.load_result(out_self, prepared=ext_prep)
    assert reloaded_self.calls.is_self_referenced is True

    # Clonal HMM must still resolve the preserved original external reference profile
    live_orig_ref = _resolve_external_reference_map(res_self.calls, None)
    rel_orig_ref = _resolve_external_reference_map(reloaded_self.calls, None)
    assert live_orig_ref is not None and rel_orig_ref is not None
    assert len(rel_orig_ref) == len(live_orig_ref) == len(b.gene_ids)
    for k in live_orig_ref:
        assert rel_orig_ref[k] == pytest.approx(live_orig_ref[k])


def test_region_genes_tsv_export_and_joins(tmp_path):
    from barcodecnv.output import REGION_GENES_COLUMNS

    prep = with_reference(_synthetic_dual_bundle(seed=123), "self")
    b = prep.bundle

    # Build an explicit gene annotation table with symbols, biotypes, plus one unexpressed gene
    g_starts = (
        b.gene_starts if b.gene_starts is not None else b.grid.start[b.gene_markers]
    )
    g_ends = b.gene_ends if b.gene_ends is not None else b.grid.end[b.gene_markers]
    ann_rows = [
        {
            "gene": str(gid),
            "chromosome": str(b.grid.chrom[int(m)]),
            "start": int(st),
            "end": int(en),
            "gene_name": f"SYM_{i}",
            "gene_biotype": "protein_coding",
            "strand": "+",
        }
        for i, (gid, m, st, en) in enumerate(
            zip(b.gene_ids, b.gene_markers, g_starts, g_ends)
        )
    ]
    # Add an unexpressed gene right inside the first measured gene's locus
    ann_rows.append(
        {
            "gene": "ENSG_UNEXPRESSED_TEST",
            "chromosome": ann_rows[0]["chromosome"],
            "start": ann_rows[0]["start"],
            "end": ann_rows[0]["end"],
            "gene_name": "MYC_TEST",
            "gene_biotype": "protein_coding",
            "strand": "-",
        }
    )
    genes_df = pd.DataFrame(ann_rows)

    out = tmp_path / "with_region_genes"
    result = bc.infer(
        prep,
        out=out,
        genes=genes_df,
        model=bc.HaplotypeCNModelLarge(baseline_ploidy=2, depth_family="nb"),
        options=bc.InferenceOptions(
            reference_mode="self",
            search_threads=1,
            likelihood_threads=1,
            gene_states=True,
        ),
    )

    rg_path = out / "region_genes.tsv"
    assert rg_path.is_file()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["region_genes"]["status"] == "written"
    assert summary["region_genes"]["path"] == "region_genes.tsv"
    assert summary["region_genes"]["source"] == "explicit"

    rg = pd.read_csv(rg_path, sep="\t")
    assert list(rg.columns) == REGION_GENES_COLUMNS
    assert len(rg) >= len(b.gene_ids)

    # Joins cleanly to clone_states.tsv on region_id and informativeness.tsv on segment_region_id
    cs = pd.read_csv(out / "clone_states.tsv", sep="\t")
    inf = pd.read_csv(out / "informativeness.tsv", sep="\t")
    assert cs.segment_region_id.tolist() == cs.region_id.str.split(".").str[0].tolist()
    assert set(cs.segment_region_id) <= set(inf.region_id)
    phase = pd.read_table(out / "phase_edges.tsv")
    assert not phase.empty
    for frame in (phase, bc.load_result(out).phase_states_table()):
        keys = ["region_id", "chromosome", "start", "end"]
        joined = frame.merge(
            inf[keys].drop_duplicates(), on=keys, validate="many_to_one"
        )
        assert len(joined) == len(frame)
    assert set(rg["region_id"]).issubset(set(cs["region_id"]))
    assert set(rg["segment_region_id"]).issubset(set(inf["region_id"]))

    myc_hits = rg[rg["gene_name"] == "MYC_TEST"]
    assert len(myc_hits) >= 1
    assert not bool(myc_hits["in_expression"].iloc[0])
    assert (rg[rg["gene_name"] == "SYM_0"]["in_expression"]).all()

    joined = myc_hits.merge(cs, on="region_id", how="inner")
    assert len(joined) >= 1
    gene_states = pd.read_table(out / "clone_gene_states.tsv")
    live = result.clone_gene_states_table(genes_df)
    assert len(gene_states) == len(live) == summary["clone_gene_states"]["n_rows"]
    assert set(gene_states.gene) == set(rg.gene)
    expected = cs.merge(rg, on=["region_id", "segment_region_id", "chromosome"])
    cols = ["group", "region_id", "gene", "state", "call_source"]
    pd.testing.assert_frame_equal(gene_states[cols], expected[cols])
    _assert_clean_tsvs(out)


def test_region_genes_order_independence_detached_expression_and_sha256_check(tmp_path):
    from dataclasses import replace

    from barcodecnv.io.fs import file_digest
    from barcodecnv.output import interval_genes

    prep = with_reference(_synthetic_dual_bundle(seed=123), "self")
    b = prep.bundle
    g_starts = (
        b.gene_starts if b.gene_starts is not None else b.grid.start[b.gene_markers]
    )
    g_ends = b.gene_ends if b.gene_ends is not None else b.grid.end[b.gene_markers]
    ann_rows = [
        {
            "gene": str(gid),
            "chromosome": str(b.grid.chrom[int(m)]),
            "start": int(st),
            "end": int(en),
            "gene_name": f"SYM_{i}",
            "gene_biotype": "protein_coding",
            "strand": "+",
        }
        for i, (gid, m, st, en) in enumerate(
            zip(b.gene_ids, b.gene_markers, g_starts, g_ends)
        )
    ]
    ann_rows.append(
        {
            "gene": "ENSG_UNEXPRESSED_CHECK",
            "chromosome": ann_rows[0]["chromosome"],
            "start": ann_rows[0]["start"],
            "end": ann_rows[0]["end"],
            "gene_name": "UNEXP_SYM",
            "gene_biotype": "protein_coding",
            "strand": "-",
        }
    )
    genes_path = tmp_path / "genes_prov.tsv"
    genes_df = pd.DataFrame(ann_rows)
    genes_df.to_csv(genes_path, sep="\t", index=False)

    # Attach provenance with valid SHA-256
    orig_sha = file_digest(genes_path)
    counts_prov = dict(prep.counts.provenance)
    counts_prov["inputs"] = {
        **(counts_prov.get("inputs") or {}),
        "genes": {"path": str(genes_path), "sha256": orig_sha},
    }
    dual_prov = dict(prep.provenance)
    dual_prov["counts"] = counts_prov
    prep_prov = replace(
        prep,
        counts=replace(prep.counts, provenance=counts_prov),
        provenance=dual_prov,
    )

    # 1. Call-order independence: region_genes_table() BEFORE clone_states_table()
    # must resolve composed intervals on demand with zero dropped rows on join.
    res = bc.infer(
        prep_prov,
        model=bc.HaplotypeCNModelLarge(baseline_ploidy=2, depth_family="nb"),
        options=bc.InferenceOptions(
            reference_mode="self",
            search_threads=1,
            likelihood_threads=1,
        ),
    )
    assert res.composed_clone_states is not None
    res.composed_clone_states = None
    rg_before, src_before = res._build_region_genes()
    assert src_before == "provenance"
    cs_df = res.clone_states_table()
    rg_after = res.region_genes_table()
    pd.testing.assert_frame_equal(rg_before, rg_after)
    assert set(rg_before["region_id"]).issubset(set(cs_df["region_id"]))
    joined = rg_before.merge(cs_df, on="region_id", how="inner")
    assert len(joined) == len(rg_before) * cs_df["group"].nunique()

    # 2. Detached snapshot retains measured gene_ids so in_expression matches live
    out = tmp_path / "detached_rg"
    res.save(out, plots=False)
    detached = bc.load_result(out)
    assert detached.calls.prepared is None
    assert detached.calls.gene_ids == b.gene_ids
    rg_detached = detached.region_genes_table(genes_df)
    pd.testing.assert_frame_equal(rg_detached, rg_before)
    assert rg_detached.loc[rg_detached["gene"] == b.gene_ids[0], "in_expression"].all()
    assert not rg_detached.loc[
        rg_detached["gene"] == "ENSG_UNEXPRESSED_CHECK", "in_expression"
    ].any()

    # When both prepared and expression_genes are absent, in_expression is NA (not False)
    rg_unknown, _ = interval_genes(
        cs_df[["region_id", "chromosome", "start", "end"]].drop_duplicates(),
        None,
        genes=genes_df,
        expression_genes=None,
    )
    assert rg_unknown["in_expression"].isna().all()

    # 3. Modifying the provenance gene file after preparation must raise ValueError
    tampered_df = genes_df.copy()
    tampered_df.loc[0, "gene_name"] = "DIFFERENT_GENE"
    tampered_df.to_csv(genes_path, sep="\t", index=False)
    with pytest.raises(ValueError, match="changed since preparation"):
        res.region_genes_table()
    # Passing genes=... explicitly still works as an intentional override
    rg_override = res.region_genes_table(genes=genes_path)
    assert "DIFFERENT_GENE" in set(rg_override["gene_name"])
