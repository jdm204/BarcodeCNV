"""Measurement preparation and reference operations are independently reusable."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from _helpers import _synthetic_dual_bundle
from _helpers import expression_objects as objects

from barcodecnv import (
    HaplotypeCNModelLarge,
    InferenceOptions,
    TotalCNModel3States,
    api,
    infer,
    with_reference,
)
from barcodecnv.calling.depth_controls import DepthOptions
from barcodecnv.calling.workspaces import DepthParameters
from barcodecnv.io.loading import load_cells
from barcodecnv.prep.evidence import prepared_from_bundle


def inputs():
    adata, labels, genes, panel = objects()
    expression = api.from_anndata(
        adata, lineage_barcodes=labels, library_size_key="total"
    )
    return api.CountsEvidence(expression), genes, panel


def test_preparation_needs_no_reference(tmp_path, monkeypatch):
    from barcodecnv.prep import reference

    counts, genes, _ = inputs()

    def forbidden(*args, **kwargs):
        pytest.fail(
            "measurement-only preparation tried provisioning or reference fitting"
        )

    monkeypatch.setattr(api.ResourceStore, "ensure", forbidden)
    monkeypatch.setattr(reference, "fit_from_expression", forbidden)
    prepared = api.preprocess(counts, genes=genes)
    assert prepared.reference_fit is None
    assert not prepared.bundle.reference_fractions.any()
    prepared.save(tmp_path / "measurements")
    restored = api.load_prepared(tmp_path / "measurements")
    assert restored.provenance == prepared.provenance
    # A partial reference must not remove measurement genes.
    attached = api.with_reference(restored, {restored.bundle.gene_ids[0]: 0.01})
    np.testing.assert_array_equal(
        attached.bundle.expression.toarray(), prepared.bundle.expression.toarray()
    )
    assert attached.bundle.grid.same_as(prepared.bundle.grid)
    assert (
        attached.provenance["preparation_key"] == prepared.provenance["preparation_key"]
    )
    assert not restored.bundle.reference_fractions.any()
    assert attached.output_directory is None


def test_explicit_fit_attach_and_call_match_previous_composition(tmp_path):
    counts, genes, panel = inputs()
    prepared = api.preprocess(counts, genes=genes)
    fitted = api.fit_reference(prepared, reference_panel=panel)
    raw_fit = api.fit_reference(counts.expression, genes=genes, reference_panel=panel)
    assert fitted.profile == raw_fit.profile
    assert fitted.weights == raw_fit.weights
    attached = api.with_reference(prepared, fitted)
    attached.save(tmp_path / "attached")
    restored = api.load_prepared(tmp_path / "attached")
    assert restored.reference_fit.audit == fitted.audit
    assert restored.provenance == attached.provenance
    old_bundle = load_cells(
        counts.expression,
        counts.expression.cell_table(),
        genes,
        reference=fitted.profile,
    )
    options = dict(
        model=api.TotalCNModel3States(depth_family="nb"),
        parameters=DepthParameters(0.1),
        depth_options=DepthOptions(0),
        options=api.SharedBoundaryOptions(centromeres=()),
    )
    before = api.fit_shared_boundaries(prepared_from_bundle(old_bundle), **options)
    after = api.fit_shared_boundaries(prepared, reference=fitted, **options)
    np.testing.assert_allclose(
        after.probabilities[:, after.assessed],
        before.probabilities[:, before.assessed],
        atol=1e-12,
    )
    assert not prepared.bundle.reference_fractions.any()
    with pytest.raises(ValueError, match="requires an external reference"):
        api.fit_shared_boundaries(prepared, **options)


def test_missing_reference_genes_supply_no_depth_likelihood():
    counts, genes, _ = inputs()
    prepared = api.preprocess(counts, genes=genes)
    profile = {prepared.bundle.gene_ids[0]: 0.002}
    expression = prepared.bundle.expression.copy()
    expression.data = expression.data.copy()
    expression[1, :] = 0  # This retained gene is absent from the reference.
    changed = replace(prepared, bundle=replace(prepared.bundle, expression=expression))
    strict_options = dict(
        reference=profile,
        model=api.TotalCNModel3States(depth_family="nb"),
        parameters=DepthParameters(0.1),
        depth_options=DepthOptions(),
        options=api.SharedBoundaryOptions(centromeres=()),
    )
    original = api.fit_shared_boundaries(prepared, **strict_options)
    again = api.fit_shared_boundaries(changed, **strict_options)
    np.testing.assert_allclose(
        original.probabilities, again.probabilities, atol=1e-12, equal_nan=True
    )
    assert not original.assessed[1]


def test_reference_changes_do_not_invalidate_prepared_counts(monkeypatch):
    from barcodecnv.prep import pipeline

    counts, genes, panel = inputs()
    prepared = api.preprocess(counts, genes=genes)

    def forbidden(*args, **kwargs):
        pytest.fail("reference replacement repeated measurement preparation")

    monkeypatch.setattr(pipeline, "_load_counts", forbidden)
    attached = api.preprocess(
        counts,
        genes=genes,
        reuse=prepared,
        reference_panel=panel,
        options=api.PreprocessingOptions(reference_min_cpm=3),
    )
    replacement = api.preprocess(
        counts,
        genes=genes,
        reuse=attached,
        reference={g: 0.003 for g in attached.bundle.gene_ids},
    )
    assert replacement.reference_fit is None
    np.testing.assert_allclose(replacement.bundle.reference_fractions, 0.003)
    np.testing.assert_allclose(attached.bundle.reference_fractions, 0.002)
    assert not prepared.bundle.reference_fractions.any()
    assert (
        replacement.provenance["preparation_key"]
        == prepared.provenance["preparation_key"]
    )


def test_reference_free_dual_roundtrip_and_replacement(
    tmp_path, preprocessing_inputs, monkeypatch
):
    counts, genes, panel = inputs()
    prepared = api.preprocess(counts, genes=genes)
    dual = api.preprocess(
        api.DualEvidence(counts, api.BamSource(tmp_path / "cached.bam")),
        reuse=prepared,
        resources=api.Resources.from_paths(
            genes=genes,
            genetic_map=tmp_path / "maps",
            snp_vcf=tmp_path / "panel.vcf.gz",
        ),
        options=api.PreprocessingOptions(chromosomes=("1", "2", "3")),
        phased_vcf=tmp_path / "phased.vcf.gz",
        out=tmp_path / "native",
    )
    loaded = api.load_prepared(tmp_path / "native")
    assert not loaded.bundle.reference_fractions.any()
    np.testing.assert_array_equal(
        loaded.bundle.expression.toarray(), prepared.bundle.expression.toarray()
    )

    def forbidden(*args, **kwargs):
        pytest.fail("reference attachment repeated allele preprocessing")

    monkeypatch.setattr("barcodecnv.prep.pipeline.run_bam_preparation", forbidden)
    fitted = api.fit_reference(loaded, reference_panel=panel)
    attached = api.with_reference(loaded, fitted)
    assert attached.alleles is loaded.alleles
    assert attached.ploidy is loaded.ploidy
    assert attached.output_directory is None
    attached.save(tmp_path / "referenced")
    restored = api.load_prepared(tmp_path / "referenced")
    np.testing.assert_array_equal(
        restored.bundle.h1.toarray(), dual.bundle.h1.toarray()
    )
    assert restored.provenance == attached.provenance
    assert restored.reference_fit.profile == fitted.profile


def test_pipeline_retains_configured_default_panel(monkeypatch):
    counts, genes, panel = inputs()
    resources = api.Resources.from_paths(genes=genes)
    resources = replace(resources, reference_panel=panel)

    def forbidden(*args, **kwargs):
        pytest.fail("configured local pipeline tried provisioning")

    monkeypatch.setattr(api.ResourceStore, "ensure", forbidden)
    result = api.run_pipeline(
        counts,
        resources=resources,
        inference=api.InferenceOptions(),
    )
    assert result.calls.prepared.reference_fit.profile == dict(
        zip(panel.genes, panel.expression[:, 0])
    )


@pytest.mark.parametrize("kind", ["profile", "panel"])
def test_cli_attaches_reference_to_prepared_input(tmp_path, monkeypatch, kind):
    from _helpers import write_panel

    from barcodecnv.cli import main

    counts, genes, panel = inputs()
    prepared = api.preprocess(counts, genes=genes)
    prepared.save(tmp_path / "prepared")
    if kind == "profile":
        path = tmp_path / "reference.tsv"
        pd.DataFrame({"gene": panel.genes, "fraction": panel.expression[:, 0]}).to_csv(
            path, sep="\t", index=False
        )
        flag = "--reference"
    else:
        path = tmp_path / "panel"
        write_panel(path, panel.genes, np.repeat(panel.expression, 2, axis=1))
        flag = "--reference-panel"
    # Exercise parsing/loading/attachment, without repeating the inference suite.
    received = []
    monkeypatch.setattr(
        api, "infer", lambda prepared, **kwargs: received.append(prepared)
    )
    assert (
        main(
            [
                "infer",
                str(tmp_path / "prepared/prepared.h5"),
                flag,
                str(path),
                "--out",
                str(tmp_path / "result"),
            ]
        )
        == 0
    )
    assert received[0].bundle.reference_fractions.sum() > 0
    assert not api.load_prepared(tmp_path / "prepared").bundle.reference_fractions.any()


@pytest.mark.parametrize("profile", [{"absent": 0.2}, {"gene": -1}, {"gene": 2}])
def test_attachment_rejects_unusable_profiles(profile):
    counts, genes, _ = inputs()
    prepared = api.preprocess(counts, genes=genes)
    with pytest.raises(ValueError):
        api.with_reference(prepared, profile)
    assert not prepared.bundle.reference_fractions.any()


def test_mismatched_external_ref_falls_back_identically_for_counts_and_dual(tmp_path):
    prep_dual = _synthetic_dual_bundle(seed=103, bad_external_ref=True)
    prep_counts = prep_dual.counts

    for kind, prep, model in (
        ("counts", prep_counts, TotalCNModel3States(baseline_ploidy=2)),
        ("dual", prep_dual, HaplotypeCNModelLarge(baseline_ploidy=2)),
    ):
        res = infer(
            prep,
            model=model,
            options=InferenceOptions(search_threads=2, likelihood_threads=2),
            out=tmp_path / f"fallback_{kind}",
        )
        resolved = res.metadata["resolved"]
        assert resolved["reference_mode_used"] == "self_fallback"
        assert resolved["reference_mismatch_detected"] is True
        assert resolved["external_alpha"] is not None
        assert resolved["self_reference_alpha"] is not None
        assert resolved["calibration_mode_used"] == "noise_only"
        assert resolved["stage1_mode"] == (
            "decoupled_self_ref" if kind == "dual" else "coupled"
        )
        assert resolved["stage1_depth_outlier_probability_used"] == pytest.approx(0.30)
        assert resolved["layer1_depth_outlier_probability_used"] == pytest.approx(0.05)
        assert resolved["stage1_mu_used"] == pytest.approx(0.0)
        assert resolved["stage1_alpha_used"] >= 0.05 - 1e-12


def test_infer_honours_single_reference_decision_and_standalone_fallback_matches_calls():
    from dataclasses import replace

    from barcodecnv.grouping.reference_resolution import (
        _resolve_grouping_calls,
    )
    from barcodecnv.grouping.subclonal_mixture import (
        SubclonalMixtureOptions,
        group_clones,
    )
    from barcodecnv.prep.evidence import is_self_referenced_prepared

    prep_ext = _synthetic_dual_bundle(seed=111)
    res_ext = infer(
        prep_ext,
        model=HaplotypeCNModelLarge(baseline_ploidy=2),
        options=InferenceOptions(
            reference_mode="external",
            shared_phase=False,
            search_threads=2,
            likelihood_threads=2,
        ),
    )
    # Simulate an infer() call that resolved external pre-Stage-1, then calibrated alpha > 0.50:
    # _resolve_grouping_calls must honour the pre-Stage-1 decision rather than flipping mid-pipeline.
    high_alpha_calls = replace(
        res_ext.calls,
        parameters=replace(res_ext.calls.parameters, alpha=0.75),
        metadata={
            **res_ext.calls.metadata,
            "reference_resolution": dict(
                reference_mode_used="external",
                external_alpha=0.45,
                self_reference_alpha=None,
                reference_mismatch_detected=False,
            ),
        },
    )
    resolved_calls, using_self, diag = _resolve_grouping_calls(
        high_alpha_calls, SubclonalMixtureOptions(reference_mode="auto")
    )
    assert using_self is False
    assert diag["reference_mode_used"] == "external"
    assert not is_self_referenced_prepared(resolved_calls.prepared)

    # Standalone group_clones() without reference_resolution that switches to
    # self-reference (both explicit reference_mode="self" and automatic
    # reference_mode="auto" fallback) must recompute regional state evidence
    # under the selected self-reference/parameters rather than reusing cached
    # external-reference likelihoods, while keeping discovery provenance intact.
    from barcodecnv.calling.region_states import assess_region_states
    from barcodecnv.prep.evidence import with_self_reference

    prep_bad = _synthetic_dual_bundle(seed=112, bad_external_ref=True)
    res_bad_ext = infer(
        prep_bad,
        model=HaplotypeCNModelLarge(baseline_ploidy=2),
        options=InferenceOptions(
            reference_mode="external",
            shared_phase=False,
            search_threads=2,
            likelihood_threads=2,
        ),
    )
    ext_calls = replace(
        res_bad_ext.calls,
        metadata={
            k: v
            for k, v in res_bad_ext.calls.metadata.items()
            if k != "reference_resolution"
        },
    )
    ext_ll = ext_calls.assess_regions().log_likelihoods.copy()
    assert ext_calls.state_evidence is not None

    for req_mode, expected_mode in (("self", "self"), ("auto", "self_fallback")):
        grouped = group_clones(
            ext_calls, options=SubclonalMixtureOptions(reference_mode=req_mode)
        )
        assert grouped.metadata["reference_mode_used"] == expected_mode
        assert is_self_referenced_prepared(grouped.calls.prepared)
        # Discovery reference remains identifiable on retained discovery outputs
        disc_calls = grouped.calls.metadata["discovery_reference"]
        disc_group = grouped.metadata["discovery_reference"]
        assert disc_calls["mode"] == "external"
        assert disc_calls["alpha"] == pytest.approx(float(ext_calls.parameters.alpha))
        assert disc_group == disc_calls
        # Regional evidence used by clone_states matches a fresh self-ref calculation
        # and does NOT reuse the cached external-reference likelihoods.
        fresh_self = assess_region_states(
            replace(
                ext_calls,
                prepared=with_self_reference(ext_calls.prepared),
                parameters=grouped.calls.parameters,
                state_evidence=None,
            )
        )
        used_ev = grouped.calls.assess_regions()
        np.testing.assert_allclose(
            used_ev.log_likelihoods, fresh_self.log_likelihoods, atol=1e-12
        )
        assert not np.allclose(used_ev.log_likelihoods, ext_ll)
        cs = grouped.call_clone_states()
        assert cs.metadata["clonal_calls_suppressed"] is True
        cs_used = grouped.call_clone_states(allow_self_ref_clonal=True)
        cs_fresh = replace(
            grouped, calls=replace(grouped.calls, state_evidence=fresh_self)
        ).call_clone_states(allow_self_ref_clonal=True)
        np.testing.assert_allclose(
            cs_used.probabilities, cs_fresh.probabilities, atol=1e-12
        )

    # Direct replace() changing prepared reference or parameters also invalidates
    # cached state_evidence automatically without requiring state_evidence=None.
    rebound_ref = replace(ext_calls, prepared=with_self_reference(ext_calls.prepared))
    assert rebound_ref.state_evidence is None
    np.testing.assert_allclose(
        rebound_ref.assess_regions().log_likelihoods,
        assess_region_states(replace(rebound_ref, state_evidence=None)).log_likelihoods,
        atol=1e-12,
    )
    rebound_param = replace(
        ext_calls, parameters=replace(ext_calls.parameters, alpha=0.10, mu=0.0)
    )
    assert rebound_param.state_evidence is None
    np.testing.assert_allclose(
        rebound_param.assess_regions().log_likelihoods,
        assess_region_states(
            replace(rebound_param, state_evidence=None)
        ).log_likelihoods,
        atol=1e-12,
    )


def test_explicit_external_reference_mode_errors_when_unavailable():
    from dataclasses import replace

    from barcodecnv.grouping.subclonal_mixture import (
        SubclonalMixtureOptions,
        group_clones,
    )

    prep_base = _synthetic_dual_bundle(seed=120)
    # 1. Prepared evidence with no external reference (zero reference_fractions)
    prep_no_ref = prepared_from_bundle(
        replace(
            prep_base.bundle,
            reference_fractions=np.zeros_like(prep_base.bundle.reference_fractions),
        ),
        kind="dual",
    )
    with pytest.raises(ValueError, match="reference_mode='external'"):
        infer(
            prep_no_ref,
            model=HaplotypeCNModelLarge(baseline_ploidy=2),
            options=InferenceOptions(reference_mode="external", shared_phase=False),
        )

    # 2. Prepared evidence backed by cohort self-reference
    prep_self = with_reference(prep_base, "self")
    with pytest.raises(ValueError, match="reference_mode='external'"):
        infer(
            prep_self,
            model=HaplotypeCNModelLarge(baseline_ploidy=2),
            options=InferenceOptions(reference_mode="external", shared_phase=False),
        )

    # 3. Conflicting reference="self" + reference_mode="external"
    with pytest.raises(ValueError, match="reference='self'"):
        infer(
            prep_base,
            reference="self",
            model=HaplotypeCNModelLarge(baseline_ploidy=2),
            options=InferenceOptions(reference_mode="external", shared_phase=False),
        )

    # 4. Standalone group_clones on self-referenced calls with reference_mode="external"
    res_self = infer(
        prep_self,
        model=HaplotypeCNModelLarge(baseline_ploidy=2),
        options=InferenceOptions(
            shared_phase=False, search_threads=2, likelihood_threads=2
        ),
    )
    with pytest.raises(ValueError, match="reference_mode='external'"):
        group_clones(
            res_self.calls,
            options=SubclonalMixtureOptions(reference_mode="external"),
        )


def test_auto_mismatch_threshold_catches_moderate_high_ratio_external_ref(monkeypatch):
    """alpha_ext=0.47 vs alpha_self=0.016 (23.6x) must trigger auto self_fallback."""
    from barcodecnv.grouping import reference_resolution as se
    from barcodecnv.grouping.options import SegmentNuisanceOptions

    prep = _synthetic_dual_bundle(seed=121)
    nuisance = SegmentNuisanceOptions()
    assert nuisance.mismatch_alpha_threshold == pytest.approx(0.25)

    monkeypatch.setattr(se, "_estimate_reference_alpha", lambda *a, **k: 0.016)
    is_bad, alpha_self = se._evaluate_auto_external_mismatch(
        prep.bundle,
        TotalCNModel3States(baseline_ploidy=2),
        alpha_ext=0.472,
        depth_opts=None,
        sex_info=None,
        b_count=len(prep.bundle.barcodes),
        threshold=nuisance.mismatch_alpha_threshold,
        ratio=nuisance.mismatch_alpha_ratio,
        warn_context="test",
    )
    assert is_bad is True
    assert alpha_self == pytest.approx(0.016)

    # Healthy external reference below 0.25 stays on external without checking self
    is_healthy, alpha_self_h = se._evaluate_auto_external_mismatch(
        prep.bundle,
        TotalCNModel3States(baseline_ploidy=2),
        alpha_ext=0.20,
        depth_opts=None,
        sex_info=None,
        b_count=len(prep.bundle.barcodes),
        threshold=nuisance.mismatch_alpha_threshold,
        ratio=nuisance.mismatch_alpha_ratio,
        warn_context="test",
    )
    assert is_healthy is False
    assert alpha_self_h is None
