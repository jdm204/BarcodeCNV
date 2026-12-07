# Explicit re-exports register these shared pytest fixtures in this module.
import hashlib
import json
import shutil
import tomllib
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csc_matrix
from scipy.special import softmax
from test_cli import preprocessing_inputs as preprocessing_inputs
from test_cli import raw_inputs as raw_inputs

import barcodecnv as bcnv
from barcodecnv.cli import main
from barcodecnv.io.bundle import CellBundle
from barcodecnv.io.data import Grid, Loci
from barcodecnv.io.loading import canonical_genes
from barcodecnv.prep.reference import (
    ReferencePanel,
    _global_loss_gradient,
    _pln_loss_gradient,
    contiguous_bins,
    fit_mixture,
    fit_reference,
    global_weights,
    read_panel,
    regional_weights,
)

FIXTURES = Path(__file__).parent / "fixtures/reference"


def test_adam_matches_julia_when_full_gene_universe_is_retained():
    fixtures = tomllib.loads((FIXTURES / "julia_reference.toml").read_text())
    for case in fixtures["global"]:
        # Legacy subset fixtures use the old, mismatched-normalization objective.
        if case["name"].startswith("subset_"):
            continue
        actual = global_weights(
            np.array(case["matrix"]),
            np.array(case["observed"]),
            max_iter=case["iterations"],
        )
        np.testing.assert_allclose(
            actual, case["weights"], atol=2e-11, rtol=2e-11, err_msg=case["name"]
        )
    case = fixtures["global"][0]
    matrix = np.array(case["matrix"])
    observed = np.array(case["observed"])
    weights, converged = fit_mixture(matrix, 7 * observed)
    assert converged
    np.testing.assert_allclose(weights, [0.2, 0.5, 0.3], atol=1e-5)
    assert not fit_mixture(matrix, observed, max_iter=1)[1]


def test_global_gradient_matches_finite_differences_after_gene_filtering():
    matrix = np.array([[0.05, 0.4, 0.2], [0.15, 0.1, 0.3]])
    observed = np.array([0.6, 0.4])
    logits = np.array([0.2, -0.5, 0.7])
    loss, gradient = _global_loss_gradient(matrix, np.log(observed), softmax(logits))

    def objective(x):
        prediction = matrix @ softmax(x)
        prediction /= prediction.sum()
        return np.mean(np.log(prediction / observed) ** 2)

    assert loss == pytest.approx(objective(logits))
    steps = np.eye(3) * 1e-5
    numerical = [(objective(logits + h) - objective(logits - h)) / 2e-5 for h in steps]
    np.testing.assert_allclose(gradient, numerical, atol=1e-9, rtol=1e-7)


@pytest.mark.parametrize("method", ["pln", "global"])
@pytest.mark.parametrize("subset", [False, True])
def test_global_recovers_full_universe_weights_after_gene_filtering(method, subset):
    matrix = np.vstack(([[0.05, 0.4], [0.15, 0.1]], np.tile([0.008, 0.005], (100, 1))))
    ids = tuple(f"g{i}" for i in range(len(matrix)))
    panel = ReferencePanel(
        "test",
        "hg38",
        "test",
        ids,
        ("a", "b"),
        matrix,
        pd.DataFrame({"id": ["a", "b"]}),
        {},
    )
    truth = np.array([0.35, 0.65])
    counts = 1e6 * (matrix @ truth)
    genes = pd.DataFrame(
        {"gene": ids, "chromosome": "chr1", "position": np.arange(1, len(ids) + 1)}
    )
    fitted = fit_reference(
        panel,
        ids[:2] if subset else ids,
        counts[:2] if subset else counts,
        genes,
        genome="hg38",
        method=method,
        min_cpm=0 if subset else 10000,
    )
    np.testing.assert_allclose(list(fitted.weights.values()), truth, atol=1e-6)
    np.testing.assert_allclose(list(fitted.profile.values()), matrix @ truth, atol=1e-7)
    assert fitted.audit["fitting_gene_ids"] == ["g0", "g1"]
    assert fitted.audit["mean_squared_log_error"] < 1e-12
    assert fitted.audit["logit_gradient_max_abs"] < 1e-7


@pytest.mark.parametrize("method", ["global", "regional_consensus"])
@pytest.mark.parametrize("counts", [[40, 60, 0], [90, 10, 0], [99, 1, 0]])
def test_reference_error_reports_mismatch_on_observed_genes(method, counts, caplog):
    panel = ReferencePanel(
        "test",
        "hg38",
        "test",
        ("a", "b", "c"),
        ("reference",),
        np.array([[0.2], [0.3], [0.5]]),
        pd.DataFrame({"id": ["reference"]}),
        {},
    )
    genes = pd.DataFrame(
        {"gene": panel.genes, "chromosome": "chr1", "position": [1, 2, 3]}
    )
    with caplog.at_level("INFO", logger="barcodecnv.prep.reference"):
        fitted = fit_reference(
            panel, panel.genes, counts, genes, genome="hg38", method=method
        )
    # The unobserved third gene must not change the diagnostic's denominator,
    # even though regional fitting retains it in its input gene set.
    expected = np.mean(np.log(np.array([0.4, 0.6]) / (np.array(counts[:2]) / 100)) ** 2)
    assert fitted.audit["mean_squared_log_error"] == pytest.approx(expected)
    assert fitted.audit["mean_squared_log_error_gene_count"] == 2
    assert f"Reference fitting error: {expected:.4f}" in caplog.text
    if expected > 1:
        assert "above the provisional cutoff of 1" in caplog.text
        if expected > 2:
            assert "Severe mismatch (above the provisional cutoff of 2)" in caplog.text
        else:
            assert "Reference mismatch regime" in caplog.text
            assert "Severe mismatch" not in caplog.text
    else:
        assert "below the provisional cutoff of 1" in caplog.text
        assert "does not guarantee a well-matched reference" in caplog.text


def test_regional_matches_julia_and_refuses_unidentified_or_unfinished_fits():
    case = tomllib.loads((FIXTURES / "julia_reference.toml").read_text())["regional"]
    matrix = np.array(case["matrix"])
    observed = np.array(case["counts"])
    observed /= observed.sum()
    weights, audit = regional_weights(
        matrix, observed, case["chromosomes"], bin_genes=12
    )
    # BFGS line searches differ; use the 1e-5 mixture tolerance of the Julia tests.
    np.testing.assert_allclose(weights, case["weights"], atol=1e-5)
    np.testing.assert_allclose(matrix @ weights, matrix @ case["weights"], atol=1e-7)
    assert weights[0] > 0.99 and audit["failed_bins"] == 0
    with pytest.raises(RuntimeError, match="did not converge"):
        regional_weights(
            matrix, observed, case["chromosomes"], bin_genes=12, max_iter=1
        )
    with pytest.raises(ValueError, match="unidentified"):
        regional_weights(matrix[:, [0, 0]], observed, case["chromosomes"], bin_genes=12)
    # Small tails merge within chromosomes; no gene is lost or counted twice.
    bins = contiguous_bins(["chr1"] * 11 + ["chr2"] * 9, 4, 2)
    assert [b.tolist() for b in bins] == [
        list(range(6)),
        list(range(6, 11)),
        list(range(11, 20)),
    ]
    np.testing.assert_array_equal(np.concatenate(bins), np.arange(20))
    assert all(len(set(np.array(["chr1"] * 11 + ["chr2"] * 9)[b])) == 1 for b in bins)


def test_julia_panel_identity_normalization_and_integrity(tmp_path):
    panel = read_panel(FIXTURES / "panel")
    assert panel.genes == ("ENSG1", "ENSG2", "ENSG3", "ENSG4")
    np.testing.assert_array_equal(
        panel.expression, [[0.7, 0.1], [0.2, 0.7], [0.1, 0.2], [0, 0]]
    )
    assert canonical_genes(["ENSG1.5_PAR_Y", "HLA.DRA", "custom.1"]) == [
        "ENSG1_PAR_Y",
        "HLA.DRA",
        "custom.1",
    ]
    with pytest.raises(ValueError, match="ambiguous"):
        canonical_genes(["ENSG1.2", "ENSG1.3"])
    copied = tmp_path / "panel"
    shutil.copytree(FIXTURES / "panel", copied)
    with (copied / "profiles.tsv").open("a") as f:
        f.write("corrupt\n")
    with pytest.raises(ValueError, match="checksum"):
        read_panel(copied)


def test_gene_join_selection_and_full_panel_normalization():
    panel = read_panel(FIXTURES / "panel")
    ids = ["ENSG3", "ENSG1.7", "ENSG5", "ENSG2", "ENSG4"]
    genes = pd.DataFrame(
        dict(
            gene=["ENSG1", "ENSG2", "ENSG3", "ENSG4", "ENSG5"],
            chromosome=["chr1"] * 5,
            position=np.arange(1, 6),
        )
    )
    fitted = fit_reference(
        panel, ids, [16, 34, 50, 50, 10], genes, genome="hg38", min_cpm=0
    )
    assert fitted.weights["naive"] == pytest.approx(0.4, abs=1e-5)
    assert fitted.profile["ENSG1"] == pytest.approx(0.34, abs=1e-5)
    assert fitted.profile["ENSG4"] == 0 and "ENSG5" not in fitted.profile
    assert fitted.audit["absent_gene_ids"] == ["ENSG5"]
    assert fitted.audit["fitting_gene_ids"] == ["ENSG3", "ENSG1", "ENSG2"]
    subset = fit_reference(
        panel, ["ENSG1", "ENSG2"], [34, 50], genes, genome="hg38", min_cpm=0
    )
    assert sum(subset.profile.values()) == pytest.approx(1)
    assert subset.weights["naive"] == pytest.approx(0.4, abs=1e-5)
    assert (
        subset.profile["ENSG3"] > 0
    )  # never normalize the output on the fitting subset
    with pytest.raises(ValueError, match="genome"):
        fit_reference(panel, ids, [16, 34, 50, 50, 10], genes, genome="hg19")
    # regional_consensus needs genomic coordinates for every fitting gene,
    # whereas pln and global allow panel-overlapping genes absent from the GTF.
    with pytest.raises(ValueError, match="absent from annotation"):
        fit_reference(
            panel,
            ids,
            [16, 34, 50, 50, 10],
            genes.iloc[1:],
            genome="hg38",
            method="regional_consensus",
        )
    for coord_free_method in ("pln", "global"):
        fit_extra = fit_reference(
            panel,
            ids,
            [16, 34, 50, 50, 10],
            genes.iloc[1:],
            genome="hg38",
            method=coord_free_method,
            min_cpm=0,
        )
        assert fit_extra.weights["naive"] == pytest.approx(0.4, abs=1e-3)


def write_panel(directory, genes, matrix):
    """Test-only writer of the documented Julia on-disk format."""
    directory.mkdir()
    with h5py.File(directory / "expression.h5", "w") as f:
        f["expression"] = np.asarray(matrix).T
        for key, values in [
            ("gene_ids", genes),
            ("gene_symbols", genes),
            ("profile_ids", ["a", "b"]),
        ]:
            f.create_dataset(key, data=values, dtype=h5py.string_dtype())
    metadata = pd.DataFrame({"id": ["a", "b"]})
    for key in (
        "study",
        "donor",
        "tissue",
        "cell_type",
        "cell_state",
        "capture",
        "platform",
        "processing",
        "n_cells",
    ):
        metadata[key] = ""
    metadata.to_csv(directory / "profiles.tsv", sep="\t", index=False)
    (directory / "panel.toml").write_text(
        'schema_version=1\nunits="fraction"\nid="fixture"\ngenome="hg38"\nannotation="fixture"\n'
    )
    lines = ["complete=true", "version=1", "[files]"]
    for path in sorted(directory.iterdir()):
        lines.append(f'"{path.name}"="{hashlib.sha256(path.read_bytes()).hexdigest()}"')
    (directory / "dataset.toml").write_text("\n".join(lines) + "\n")


def test_fit_reference_cli_and_selected_cells(tmp_path):
    from scipy.io import mmwrite
    from scipy.sparse import coo_matrix

    matrix = tmp_path / "matrix"
    matrix.mkdir()
    (matrix / "features.tsv").write_text(
        "ENSG1.2\tA\tGene Expression\nENSG2\tB\tGene Expression\nENSG3\tC\tGene Expression\n"
    )
    (matrix / "barcodes.tsv").write_text("selected\nexcluded\n")
    mmwrite(matrix / "matrix.mtx", coo_matrix([[34, 100000], [50, 0], [16, 0]]))
    (tmp_path / "cells.tsv").write_text("cell\tbarcode\nselected\tbc1\n")
    (tmp_path / "genes.tsv").write_text(
        "gene\tchromosome\tposition\nENSG1\t1\t1\nENSG2\t1\t2\nENSG3\t1\t3\n"
    )
    args = [
        "fit-reference",
        "--matrix",
        str(matrix),
        "--lineage-barcodes",
        str(tmp_path / "cells.tsv"),
        "--genes",
        str(tmp_path / "genes.tsv"),
        "--reference-panel",
        str(FIXTURES / "panel"),
        "--out",
        str(tmp_path / "fit"),
    ]
    assert main(args) == 0
    weights = pd.read_csv(tmp_path / "fit/weights.tsv", sep="\t").set_index("id")
    assert weights.loc["naive", "weight"] == pytest.approx(0.4, abs=1e-5)
    assert main(args) == 1
    bad = ["preprocess", *args[1:]]
    bad[bad.index("--out") + 1] = str(tmp_path / "unfinished.h5")
    assert (
        main(
            [
                *bad,
                "--reference-method",
                "regional_consensus",
                "--reference-iterations",
                "1",
            ]
        )
        == 1
    )
    assert not (tmp_path / "unfinished.h5").exists()


def test_run_with_panel_matches_pre_fitted_profile(
    tmp_path, preprocessing_inputs, raw_inputs
):
    panel = tmp_path / "panel"
    values = np.r_[np.full(60, 0.002), 0.88]
    write_panel(
        panel, [*[f"g{i}" for i in range(60)], "outside_assay"], np.c_[values, values]
    )
    panel_args = preprocessing_inputs.copy()
    i = panel_args.index("--reference")
    panel_args[i : i + 2] = ["--reference-panel", str(panel)]
    settings = ["--boundary-penalty", "5.0"]
    assert (
        main(
            [
                "run",
                "--evidence",
                "dual",
                *panel_args,
                "--out",
                str(tmp_path / "panel_run"),
                *settings,
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "run",
                "--evidence",
                "dual",
                *preprocessing_inputs,
                "--out",
                str(tmp_path / "fixed_run"),
                *settings,
            ]
        )
        == 0
    )
    fit = tmp_path / "panel_run/preprocessing/reference_fit"
    assert json.loads((fit / "fit.json").read_text())["normalization"].startswith(
        "observed and predicted mixture"
    )
    assert pd.read_csv(fit / "reference.tsv", sep="\t").fraction.sum() == pytest.approx(
        1
    )
    from barcodecnv import api

    a = api.load_result(tmp_path / "panel_run/inference").calls
    b = api.load_result(tmp_path / "fixed_run/inference").calls
    np.testing.assert_allclose(a.probabilities, b.probabilities, atol=1e-12)
    raw_panel = raw_inputs.copy()
    i = raw_panel.index("--reference")
    raw_panel[i : i + 2] = ["--reference-panel", str(panel)]
    assert (
        main(["infer", *raw_panel, "--out", str(tmp_path / "raw_infer"), *settings])
        == 0
    )
    assert main(["preprocess", *raw_panel, "--out", str(tmp_path / "prepared")]) == 0
    assert (tmp_path / "prepared/reference_fit/reference.tsv").is_file()
    c = api.load_result(tmp_path / "raw_infer").calls
    np.testing.assert_allclose(c.probabilities, a.probabilities, atol=1e-12)
    # An explicit replacement is supported without changing the saved measurements.
    source = tmp_path / "panel_run/preprocessing/prepared.h5"
    original = source.read_bytes()
    assert (
        main(
            [
                "infer",
                str(source),
                "--reference-panel",
                str(panel),
                "--out",
                str(tmp_path / "reattached"),
                *settings,
            ]
        )
        == 0
    )
    assert source.read_bytes() == original
    d = api.load_result(tmp_path / "reattached").calls
    np.testing.assert_allclose(d.probabilities, a.probabilities, atol=1e-12)


def test_pln_gradient_matches_finite_differences():
    matrix = np.array(
        [
            [0.05, 0.40, 0.00],
            [0.15, 0.10, 0.30],
            [0.00, 0.25, 0.40],
            [0.30, 0.00, 0.10],
        ]
    )
    observed = np.array([0.40, 0.25, 0.00, 0.15])
    floor = 2e-6
    log_obs = np.log(observed + floor)
    logits = np.array([0.2, -0.5, 0.7])
    log_offset = -0.35

    nll, g_logits, g_offset = _pln_loss_gradient(
        matrix, log_obs, softmax(logits), log_offset, floor=floor
    )

    def obj(x, mu):
        w = softmax(x)
        fc = matrix @ w + floor * np.exp(mu)
        r = np.log(fc) - mu - log_obs
        lin = np.log(0.95) - 0.5 * np.log(2 * np.pi * 0.25) - 0.5 * (r**2) / 0.25
        lout = np.log(0.05) - 0.5 * np.log(2 * np.pi * 6.25) - 0.5 * (r**2) / 6.25
        m = np.maximum(lin, lout)
        return -float(np.mean(m + np.log(np.exp(lin - m) + np.exp(lout - m))))

    assert nll == pytest.approx(obj(logits, log_offset))
    eps = 1e-6
    num_logits = [
        (obj(logits + h, log_offset) - obj(logits - h, log_offset)) / (2 * eps)
        for h in np.eye(3) * eps
    ]
    num_offset = (obj(logits, log_offset + eps) - obj(logits, log_offset - eps)) / (
        2 * eps
    )
    np.testing.assert_allclose(g_logits, num_logits, atol=1e-8, rtol=1e-7)
    assert g_offset == pytest.approx(num_offset, abs=1e-8, rel=1e-7)


def test_pln_resists_outliers_and_off_lineage_genes():
    rng = np.random.default_rng(17)
    n_shared = 60
    n_off = 40
    n_out = 2
    n_tot = n_shared + n_off + n_out

    # target vs distractor on shared genes; off_lineage uniquely expresses n_off genes
    p_target = np.r_[
        rng.dirichlet(np.full(n_shared, 2.0)) * 0.90,
        np.full(n_off, 1e-5),
        [0.05, 0.0496],
    ]
    p_dist = np.r_[
        rng.dirichlet(np.full(n_shared, 2.0)) * 0.90,
        np.full(n_off, 1e-5),
        [0.05, 0.0496],
    ]
    p_other = np.r_[
        np.full(n_shared, 0.002),
        rng.dirichlet(np.full(n_off, 2.0)) * (1.0 - n_shared * 0.002 - 0.001),
        [0.0005, 0.0005],
    ]
    matrix = np.column_stack([p_target, p_dist, p_other])
    matrix /= matrix.sum(axis=0, keepdims=True)

    true_mix = 0.85 * matrix[:, 0] + 0.15 * matrix[:, 1]
    counts = 1e6 * true_mix.copy()
    counts[-n_out:] *= 1000.0  # two extreme outlier genes

    ids = tuple(f"g{i}" for i in range(n_tot))
    panel = ReferencePanel(
        "synthetic",
        "hg38",
        "test",
        ids,
        ("target", "distractor", "other_lineage"),
        matrix,
        pd.DataFrame({"id": ["target", "distractor", "other_lineage"]}),
        {},
    )
    genes = pd.DataFrame(
        {"gene": ids, "chromosome": "chr1", "position": np.arange(1, n_tot + 1)}
    )

    fit_pln = fit_reference(panel, ids, counts, genes, genome="hg38", method="pln")
    fit_glb = fit_reference(panel, ids, counts, genes, genome="hg38", method="global")

    assert fit_pln.weights["target"] == pytest.approx(0.85, abs=0.02)
    assert fit_pln.weights["distractor"] == pytest.approx(0.15, abs=0.02)
    assert fit_pln.weights["other_lineage"] < 0.02
    assert abs(fit_pln.weights["target"] - 0.85) < abs(fit_glb.weights["target"] - 0.85)


def test_pln_single_profile_scale_invariance_and_json_audit(tmp_path):
    p = np.array([0.40, 0.30, 0.20, 0.10])
    ids = ("g0", "g1", "g2", "g3")
    panel = ReferencePanel(
        "single",
        "hg38",
        "test",
        ids,
        ("only",),
        p[:, None],
        pd.DataFrame({"id": ["only"]}),
        {},
    )
    genes = pd.DataFrame({"gene": ids, "chromosome": "chr1", "position": [1, 2, 3, 4]})
    fit1 = fit_reference(
        panel, ids[:3], p[:3] * 1e4, genes, genome="hg38", method="pln"
    )
    fit2 = fit_reference(
        panel, ids[:3], p[:3] * 1e7, genes, genome="hg38", method="pln"
    )
    assert fit1.weights == {"only": pytest.approx(1.0)}
    assert fit2.weights == {"only": pytest.approx(1.0)}
    assert fit1.audit["log_offset"] == pytest.approx(fit2.audit["log_offset"], abs=1e-6)
    for k in ("pln_nll", "floored_msle", "median_abs_log_error", "log_offset"):
        assert np.isfinite(fit1.audit[k])
    out = fit1.save(tmp_path / "single_fit")
    audit = json.loads((out / "fit.json").read_text())
    assert np.isfinite(audit["pln_nll"])


def test_pln_reference_error_logs_floored_msle_without_uncalibrated_verdict(caplog):
    """Astra re-review Finding #4: PLN logs numerical floored MSLE without uncalibrated mismatch verdicts."""
    ids = tuple(f"g{i}" for i in range(100))
    genes = pd.DataFrame(
        {"gene": ids, "chromosome": "chr1", "position": np.arange(1, 101)}
    )

    # 1. Well-matched target + tiny ambient counts on off-lineage genes:
    #    unfloored positive-gene MSLE > 2.0, while floored_msle < 0.5.
    p_t = np.r_[np.full(80, 0.9999 / 80), np.full(20, 5e-6)]
    p_o = np.r_[np.full(80, 0.9 / 80), np.full(20, 0.005)]
    panel = ReferencePanel(
        "off_lineage",
        "hg38",
        "test",
        ids,
        ("target", "off_lineage"),
        np.column_stack([p_t, p_o]),
        pd.DataFrame({"id": ["target", "off_lineage"]}),
        {},
    )
    obs = np.r_[np.full(80, 124987.0), np.full(20, 1.0)]
    caplog.clear()
    with caplog.at_level("INFO", logger="barcodecnv.prep.reference"):
        fit_ok = fit_reference(panel, ids, obs, genes, genome="hg38", method="pln")
    assert fit_ok.audit["mean_squared_log_error"] > 2.0
    assert fit_ok.audit["floored_msle"] < 0.5
    assert f"Reference fitting error: {fit_ok.audit['floored_msle']:.4f}" in caplog.text
    assert "floored mean squared natural-log error across 100 genes" in caplog.text
    assert "Severe mismatch" not in caplog.text
    assert "Reference mismatch regime" not in caplog.text

    # 2. Exact 50:50 matched mixture at 10,000 UMIs over 1,000 genes (30% vs 1% in 900 low genes):
    #    fitted weight is accurate (~0.5) and must NOT trigger a 'Severe mismatch' verdict.
    ids_1k = tuple(f"g{i}" for i in range(1000))
    genes_1k = pd.DataFrame(
        {"gene": ids_1k, "chromosome": "chr1", "position": np.arange(1, 1001)}
    )
    p1 = np.r_[np.full(100, 0.70 / 100), np.full(900, 0.30 / 900)]
    p2 = np.r_[np.full(100, 0.99 / 100), np.full(900, 0.01 / 900)]
    panel_1k = ReferencePanel(
        "matched_1k",
        "hg38",
        "test",
        ids_1k,
        ("p1", "p2"),
        np.column_stack([p1, p2]),
        pd.DataFrame({"id": ["p1", "p2"]}),
        {},
    )
    mix_p = 0.5 * p1 + 0.5 * p2
    for seed in (0, 1, 2):
        rng = np.random.default_rng(seed)
        counts_10k = rng.multinomial(10_000, mix_p).astype(float)
        caplog.clear()
        with caplog.at_level("INFO", logger="barcodecnv.prep.reference"):
            fit_10k = fit_reference(
                panel_1k, ids_1k, counts_10k, genes_1k, genome="hg38", method="pln"
            )
        assert fit_10k.weights["p1"] == pytest.approx(0.5, abs=0.05)
        assert np.isfinite(fit_10k.audit["floored_msle"])
        assert np.isfinite(fit_10k.audit["median_abs_log_error"])
        assert "Severe mismatch" not in caplog.text
        assert "Reference mismatch regime" not in caplog.text


def test_pln_shallow_depth_warning_uses_fitting_gene_umis(caplog):
    """Astra re-review Finding #4b: off-panel UMIs cannot suppress the PLN shallow-depth warning."""
    panel_ids = tuple(f"g{i}" for i in range(100))
    assay_ids = (*panel_ids, "off_panel_gene")
    genes = pd.DataFrame(
        {
            "gene": assay_ids,
            "chromosome": "chr1",
            "position": np.arange(1, len(assay_ids) + 1),
        }
    )
    p1 = np.r_[np.full(20, 0.80 / 20), np.full(80, 0.20 / 80)]
    p2 = np.r_[np.full(20, 0.20 / 20), np.full(80, 0.80 / 80)]
    panel = ReferencePanel(
        "off_panel_test",
        "hg38",
        "test",
        panel_ids,
        ("p1", "p2"),
        np.column_stack([p1, p2]),
        pd.DataFrame({"id": ["p1", "p2"]}),
        {},
    )
    # 1,000 UMIs on fitting genes + 99,000 UMIs on an off-panel gene = 100,000 total UMIs
    counts = np.r_[np.full(100, 10.0), 99_000.0]
    caplog.clear()
    with caplog.at_level("WARNING", logger="barcodecnv.prep.reference"):
        fit = fit_reference(
            panel, assay_ids, counts, genes, genome="hg38", method="pln"
        )
    assert fit.audit["pooled_umi_total"] == pytest.approx(100_000.0)
    assert fit.audit["fitting_umi_total"] == pytest.approx(1_000.0)
    assert "shallow pooled depth on fitting genes" in caplog.text


def test_pln_median_abs_log_error_computes_actual_median_abs_residual(caplog):
    """Astra 9ba27ce Finding #5: median_abs_log_error reports median |residual|, not zero-valued MAD."""
    ids_1k = tuple(f"g{i}" for i in range(1000))
    genes_1k = pd.DataFrame(
        {"gene": ids_1k, "chromosome": "chr1", "position": np.arange(1, 1001)}
    )
    p1 = np.r_[np.full(100, 0.70 / 100), np.full(900, 0.30 / 900)]
    p2 = np.r_[np.full(100, 0.99 / 100), np.full(900, 0.01 / 900)]
    panel = ReferencePanel(
        "shallow_2k",
        "hg38",
        "test",
        ids_1k,
        ("p1", "p2"),
        np.column_stack([p1, p2]),
        pd.DataFrame({"id": ["p1", "p2"]}),
        {},
    )
    rng = np.random.default_rng(0)
    counts_2k = rng.multinomial(2_000, 0.5 * p1 + 0.5 * p2).astype(float)
    caplog.clear()
    with caplog.at_level("INFO", logger="barcodecnv.prep.reference"):
        fit = fit_reference(
            panel, ids_1k, counts_2k, genes_1k, genome="hg38", method="pln"
        )
    # Most low-expression genes are zero-count, so MAD around the median residual is near 0,
    # whereas the true median |log error| is large (> 1.0) and matches the logged value.
    assert fit.audit["median_abs_log_error"] > 1.0
    assert fit.audit["mad_log_error"] < fit.audit["median_abs_log_error"]
    assert f"median |log error| {fit.audit['median_abs_log_error']:.4f}" in caplog.text
    assert "shallow pooled depth on fitting genes" in caplog.text


def test_fit_reference_maps_unambiguous_gene_symbols_to_panel_ensembl_ids():
    """Gene-symbol assays (e.g. TP53/MYC) map via GTF gene_name to Ensembl reference panels."""
    panel = ReferencePanel(
        "sym-panel",
        "hg38",
        "test",
        ("ENSG00000141510", "ENSG00000136997", "ENSG00000111640"),
        ("p1", "p2"),
        np.array([[0.60, 0.10], [0.30, 0.20], [0.10, 0.70]], dtype=float),
        pd.DataFrame({"id": ["p1", "p2"]}),
        {},
    )
    genes = pd.DataFrame(
        {
            "gene": ["ENSG00000141510", "ENSG00000136997", "ENSG00000111640"],
            "gene_name": ["TP53", "MYC", "GAPDH"],
            "chromosome": ["chr17", "chr8", "chr12"],
            "position": [7_661_779, 127_735_434, 6_534_517],
        }
    )
    # 70% p1 + 30% p2 -> [0.45, 0.27, 0.28]
    counts = np.array([4500.0, 2700.0, 2800.0])
    fitted = fit_reference(
        panel,
        ["TP53", "MYC", "GAPDH"],
        counts,
        genes,
        genome="hg38",
        method="global",
        min_cpm=0,
    )
    assert fitted.weights["p1"] == pytest.approx(0.7, abs=1e-3)
    assert fitted.weights["p2"] == pytest.approx(0.3, abs=1e-3)
    assert set(fitted.audit["fitting_gene_ids"]) == {
        "ENSG00000141510",
        "ENSG00000136997",
        "ENSG00000111640",
    }


def test_reference_canonicalisation_dotted_symbols_and_par_y():
    from barcodecnv.calling.clonal_hmm import _resolve_external_reference_map
    from barcodecnv.prep.evidence import PreparedCountsEvidence

    gene_ids = (
        "AC001234.1",
        "AC001234.2",
        "ENSG00000182378",
        "ENSG00000182378_PAR_Y",
    )
    starts = np.array([10_000, 20_000, 30_000, 40_000], dtype=np.int64)
    ends = starts + 5_000
    cb = CellBundle(
        grid=Grid(("chr1", "chr1", "chrX", "chrY"), starts, ends),
        loci=Loci([], [], []),
        gene_ids=gene_ids,
        gene_markers=np.arange(4, dtype=np.int64),
        reference_fractions=np.zeros(4, dtype=float),
        cell_ids=("c1", "c2"),
        barcode_labels=("B1", "B2"),
        libraries=np.array([100.0, 100.0]),
        expression=csc_matrix(np.ones((4, 2), dtype=np.int64) * 5),
        h1=csc_matrix((0, 2), dtype=np.int64),
        h2=csc_matrix((0, 2), dtype=np.int64),
        het=np.array([], dtype=float),
        gene_starts=starts,
        gene_ends=ends,
    )
    prep = PreparedCountsEvidence(bundle=cb, genome="hg38")
    ref = {"AC001234.1": 0.1, "ENSG00000182378.13_PAR_Y": 0.1}

    attached = bcnv.with_reference(prep, ref)
    np.testing.assert_allclose(
        attached.bundle.reference_fractions, [0.1, 0.0, 0.0, 0.1]
    )

    direct = _resolve_external_reference_map(prep, ref)
    assert direct == {
        "AC001234.1": pytest.approx(0.1),
        "ENSG00000182378_PAR_Y": pytest.approx(0.1),
    }

    # Ambiguous versioned Ensembl keys must fail identically through both entry points
    ambiguous = {"ENSG00000182378.12": 0.1, "ENSG00000182378.13": 0.0}
    with pytest.raises(ValueError, match="ambiguous"):
        bcnv.with_reference(prep, ambiguous)
    with pytest.raises(ValueError, match="ambiguous"):
        _resolve_external_reference_map(prep, ambiguous)
