"""Single-cell export preserves labels, exact ID alignment and writable AnnData."""

from dataclasses import replace

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from _helpers import cell_assignment_grouping as grouping
from _helpers import cell_assignment_targets as targets
from scipy import sparse

from barcodecnv import api


@pytest.fixture
def result():
    g = grouping(dual=False)
    return g.assign_cells(
        targets(g),
        options=api.CellAssignmentOptions(method="logistic", channel="expression"),
        decision="maximum_score",
    )


def single_cells(result):
    ids = [
        result.observations.cell_ids[100],
        result.model.training_cells[0],
        "unrelated-cell",
        result.observations.cell_ids[0],
        result.model.training_cells[100],
    ]
    a = ad.AnnData(
        sparse.csr_matrix(np.arange(15).reshape(5, 3)),
        obs=pd.DataFrame(
            {"clone": pd.Categorical(["original"] * 5)},
            index=pd.Index(ids, dtype=object),
        ),
    )
    a.layers["counts"] = a.X.copy()
    a.raw = a.copy()
    a.obsm["X_umap"] = np.arange(10).reshape(5, 2)
    a.uns["existing"] = {"value": 42}
    return a


def test_combined_labels_exact_join_and_preserved_input(result):
    a = single_cells(result)
    out = result.to_anndata(a, clone_names={2: "G2", 7: "G7"})
    assert out is not a and "barcodecnv_clone" not in a.obs
    assert out.obs_names.equals(a.obs_names)
    assert out.obs.barcodecnv_clone.iloc[[0, 1, 3, 4]].tolist() == [
        "G7",
        "G2",
        "G2",
        "G7",
    ]
    assert pd.isna(out.obs.barcodecnv_clone.iloc[2])
    assert out.obs.barcodecnv_source.tolist() == [
        "inferred",
        "barcode_reference",
        "not_scored",
        "inferred",
        "barcode_reference",
    ]
    assert out.obs.barcodecnv_reference_clone.notna().tolist() == [
        False,
        True,
        False,
        False,
        True,
    ]
    assert out.obs.barcodecnv_inferred_clone.notna().tolist() == [
        True,
        False,
        False,
        True,
        False,
    ]
    assert (
        out.obs.barcodecnv_lineage_barcode.iloc[1]
        == result.model.metadata["training_barcodes"][0]
    )
    pd.testing.assert_series_equal(out.obs.clone, a.obs.clone)
    np.testing.assert_array_equal(out.X.toarray(), a.X.toarray())
    np.testing.assert_array_equal(out.raw.X.toarray(), a.raw.X.toarray())
    np.testing.assert_array_equal(
        out.layers["counts"].toarray(), a.layers["counts"].toarray()
    )
    np.testing.assert_array_equal(out.obsm["X_umap"], a.obsm["X_umap"])
    assert out.uns["existing"] == a.uns["existing"]
    np.testing.assert_array_equal(
        out.obsm["barcodecnv_scores"][[0, 3]], result.scores[[100, 0]]
    )
    assert np.isnan(out.obsm["barcodecnv_scores"][[1, 2, 4]]).all()
    np.testing.assert_allclose(out.obsm["barcodecnv_score_weights"][[0, 3]].sum(1), 1)
    assert out.uns["barcodecnv"]["join_counts"] == dict(
        anndata_cells=5,
        reference_cells=2,
        scored_cells=2,
        assigned_cells=2,
        unassigned_cells=0,
        not_scored_cells=1,
        excluded_reference_cells=158,
        excluded_prediction_cells=158,
    )
    np.testing.assert_array_equal(out.uns["barcodecnv"]["clone_ids"], [2, 7])


@pytest.mark.parametrize("calibrated", [False, True])
def test_saved_result_and_h5ad_roundtrip(result, tmp_path, calibrated):
    policy = (
        api.CellAssignmentCalibration(result.model.signature, {2: 0}, {"test": True})
        if calibrated
        else None
    )
    r = result.model.predict(result.observations, calibration=policy)
    r.save(tmp_path / "result")
    restored = api.CellAssignmentResult.load(tmp_path / "result")
    a = single_cells(result)
    out = restored.to_anndata(a)
    assert out.obs.barcodecnv_source.iloc[0] == "unassigned"
    assert out.obs.barcodecnv_preference.iloc[0] == "7"
    assert pd.isna(out.obs.barcodecnv_inferred_clone.iloc[0])
    assert pd.isna(out.obs.barcodecnv_reason.iloc[2])
    assert out.obs.barcodecnv_reason.iloc[0] == (
        "below_threshold" if calibrated else "uncalibrated"
    )
    path = tmp_path / "annotated.h5ad"
    out.write_h5ad(path)
    loaded = ad.read_h5ad(path)
    # AnnData/Pandas may deserialize string indices/categories with a different
    # string storage dtype; cell identities, category values and order must hold.
    pd.testing.assert_frame_equal(
        loaded.obs,
        out.obs,
        check_index_type=False,
        check_column_type=False,
        check_categorical=False,
    )
    for column in out.obs.select_dtypes("category"):
        assert (
            loaded.obs[column].cat.categories.tolist()
            == out.obs[column].cat.categories.tolist()
        )
        assert loaded.obs[column].cat.ordered == out.obs[column].cat.ordered
    np.testing.assert_array_equal(
        loaded.obsm["barcodecnv_scores"], out.obsm["barcodecnv_scores"]
    )
    assert (
        loaded.uns["barcodecnv"]["model_fingerprint"]
        == out.uns["barcodecnv"]["model_fingerprint"]
    )
    if calibrated:
        np.testing.assert_array_equal(
            loaded.uns["barcodecnv"]["calibration"]["clone_ids"], [2]
        )
    backed = ad.read_h5ad(path, backed="r")
    try:
        with pytest.raises(ValueError, match="to_memory"):
            restored.to_anndata(backed)
    finally:
        backed.file.close()


@pytest.mark.parametrize("slot", ["obs", "uns", "scores", "weights"])
def test_conflicts_fail_before_mutation_and_explicit_overwrite(result, slot):
    a = single_cells(result)
    if slot == "obs":
        a.obs["barcodecnv_clone"] = "keep"
    elif slot == "uns":
        a.uns["barcodecnv"] = {"keep": True}
    else:
        a.obsm["barcodecnv_" + ("scores" if slot == "scores" else "score_weights")] = (
            np.zeros((5, 2))
        )
    before = a.obs.copy()
    keys = set(a.obsm)
    with pytest.raises(ValueError, match="already exist"):
        result.to_anndata(a, copy=False)
    pd.testing.assert_frame_equal(a.obs, before)
    assert set(a.obsm) == keys
    assert result.to_anndata(a, copy=False, overwrite=True) is a
    assert a.obs.barcodecnv_clone.iloc[0] == "7"
    assert a.obs.clone.eq("original").all()
    second = result.to_anndata(a, key="alternative")
    assert "alternative_clone" in second.obs and "barcodecnv_clone" in second.obs


def test_views_subset_and_reference_only(result):
    a = single_cells(result)
    view = a[[4, 3], :2]
    out = result.to_anndata(view)
    assert not out.is_view and view.is_view
    assert "barcodecnv_clone" not in a.obs
    assert out.obs.barcodecnv_clone.tolist() == ["7", "2"]
    with pytest.raises(ValueError, match="view"):
        result.to_anndata(view, copy=False)
    reference_only = result.to_anndata(a[[1]])
    assert reference_only.obs.barcodecnv_source.iloc[0] == "barcode_reference"
    assert np.isnan(reference_only.obsm["barcodecnv_scores"]).all()
    with pytest.raises(ValueError, match="no shared cells"):
        result.to_anndata(a[[2]])


@pytest.mark.parametrize(
    "names",
    [{2: "G2"}, {2: "same", 7: "same"}, {2: "", 7: "G7"}, {"2": "G2", "7": "G7"}],
)
def test_invalid_clone_names(result, names):
    with pytest.raises(ValueError, match="clone_names"):
        result.to_anndata(single_cells(result), clone_names=names)


def test_invalid_identity_and_reference_metadata(result):
    a = single_cells(result)
    a.obs_names = ["same"] * len(a)
    with pytest.raises(ValueError, match="unique cell IDs"):
        result.to_anndata(a)
    a = single_cells(result)
    with pytest.raises(ValueError, match="key"):
        result.to_anndata(a, key="a/b")
    bad = replace(result, model=replace(result.model, metadata={}))
    with pytest.raises(ValueError, match="training-cell"):
        bad.to_anndata(a, copy=False)
    assert "barcodecnv_clone" not in a.obs
    calls = result.table()
    calls.loc[1, "cell_id"] = calls.loc[0, "cell_id"]
    with pytest.raises(ValueError, match="score axis"):
        replace(result, assignments=calls).to_anndata(a)
