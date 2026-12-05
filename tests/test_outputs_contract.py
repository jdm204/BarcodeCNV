"""Regression tests for the v0.7.0 outputs contract and TSV serialization."""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from test_v031_inference import _synthetic_dual_bundle
from test_v04_prototypes import _synthetic_clonal_hmm_bundle

import barcodecnv as bc
from barcodecnv.calling import clonal_hmm as clonal_hmm_mod
from barcodecnv.io.evidence import with_reference

_FORBIDDEN_REPR_RE = re.compile(
    r"\bnp\.(?:float|int|bool|str)\w*\(|\('[^']*'|^\(|,\s*np\."
)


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

    # Zoomed per-subclonal-region plots exist under plots/regions/
    region_pngs = sorted((out / "plots/regions").glob("*.png"))
    region_pdfs = sorted((out / "plots/regions").glob("*.pdf"))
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
    assert json.loads((no_snap / "summary.json").read_text())["snapshot"] == {
        "status": "skipped",
        "reason": "not_requested",
    }


def test_profiles_omitted_by_default_and_gzipped_when_requested(tmp_path):
    from test_count_boundaries import fit as fit_counts
    from test_count_boundaries import prepared as make_counts_prepared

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
    detached = bc.load_result(out)
    assert detached.segment_log_likelihoods is not None
    np.testing.assert_allclose(
        detached.segment_log_likelihoods,
        res.segment_log_likelihoods,
        equal_nan=True,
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
