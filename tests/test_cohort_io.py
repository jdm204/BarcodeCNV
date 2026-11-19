import numpy as np
import pandas as pd
import pytest
from test_reference_depth import _make_counts_bundle
from test_shared_boundaries import dual_prepared

from barcodecnv import DepthOptions, api
from barcodecnv.cohort_reference import SharedReferenceCohortEvidence
from barcodecnv.model import Parameters
from barcodecnv.workspaces import DepthParameters


@pytest.mark.parametrize("kind", ["counts", "dual"])
def test_saved_cohort_restores_reviews_and_location_laws(tmp_path, kind, monkeypatch):
    counts = np.array([[80, 83, 43, 40], [80, 76, 118, 126], [79, 80, 118, 119]])
    dual = kind == "dual"
    if dual:
        a = np.array([[12, 8, 1, 2], [8, 11, 8, 9], [11, 10, 10, 8]])
        prepared = dual_prepared(counts, a, a[:, ::-1], reference=np.full(4, 0.001))
    else:
        prepared = _make_counts_bundle(counts, np.full(4, 0.001), [80000] * 3)
    g = prepared.bundle.grid
    ann = pd.DataFrame(
        dict(gene=["host"], chromosome=g.chrom[0], start=[g.start[0]], end=[g.end[-1]])
    )
    result = api.infer_cohort(
        prepared,
        model=(api.HaplotypeCNModel1 if dual else api.TotalCNModel3States)(
            depth_family="nb"
        ),
        parameters=(Parameters if dual else DepthParameters)(0.02),
        options=api.SharedBoundaryOptions(search_threads=1, focal_candidates=2),
        depth_options=DepthOptions(reference_error_sd=0.15, likelihood_threads=1),
        ase_annotation=ann if dual else None,
        ase_probability=0.03 if dual else 0.0,
    )
    assert result.domains and result.converged
    path = result.save(tmp_path / "native")
    with pytest.raises(FileExistsError):
        result.save(path)

    def unexpected(*args, **kwargs):
        pytest.fail("loading ran a discovery fit")

    monkeypatch.setattr(SharedReferenceCohortEvidence, "infer", unexpected)
    monkeypatch.setattr(SharedReferenceCohortEvidence, "search_redraws", unexpected)
    restored = api.load_result(path)
    pd.testing.assert_frame_equal(result.memberships, restored.memberships)
    assert result.kind == restored.kind == kind
    assert result.settings == restored.settings
    assert result.settings["parameters"]["alpha"] == 0.02
    assert result.history == restored.history and result.score == restored.score
    assert result.initializations == restored.initializations
    for before, after in zip(result.domains, restored.domains, strict=True):
        for obj, domain in [(result, before), (restored, after)]:
            w, p, r = domain
            loc = api.cohort_boundary_locations(w, p, r).condition()
            review = api.review_cohort_region(obj.prepared, w, p)
            calls = api.cohort_gene_calls(obj.prepared, w, p, ann)
            values = (
                review.genes,
                review.alleles,
                calls.segment_states,
                loc.gaps_table(),
                loc.gene_probabilities(ann),
            )
            if obj is result:
                expected = values
            else:
                for x, y in zip(expected, values, strict=True):
                    pd.testing.assert_frame_equal(x, y)
        old = before[1]
        np.testing.assert_array_equal(
            p.barcode_probabilities, old.barcode_probabilities
        )
        np.testing.assert_array_equal(p.phase_probabilities, old.phase_probabilities)
        assert p.cuts == old.cuts and p.clone_labels == old.clone_labels
        for old_ref, new_ref in zip(
            old.reference_factors, p.reference_factors, strict=True
        ):
            for z, q in zip(old_ref.genes, new_ref.genes, strict=True):
                np.testing.assert_array_equal(z.nodes, q.nodes)
                np.testing.assert_array_equal(z.weights, q.weights)
                assert (z.constant, z.log_normalizer) == (q.constant, q.log_normalizer)
        if dual:
            assert p.ase_factors
            np.testing.assert_array_equal(w.ase.units, before[0].ase.units)
    with (path / "domain-0.npz").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="changed snapshot dependency"):
        api.load_result(path)


def test_native_empty_assessment_roundtrip(tmp_path):
    prepared = _make_counts_bundle(np.zeros((2, 3), int), np.zeros(3), [100, 100])
    result = api.group_cohort_fits(prepared, [])
    loaded = api.CohortCloneResult.load(result.save(tmp_path / "empty"))
    assert loaded.domains == () and loaded.converged and loaded.score is None
    assert loaded.memberships.group.tolist() == [0, 0]


@pytest.mark.parametrize(
    "command,flag", [("infer-cohort", "--config"), ("infer", "--cohort-config")]
)
def test_native_cli_config_reproduces_python_result(tmp_path, command, flag):
    import json

    from barcodecnv.cli import main

    x = _make_counts_bundle(
        np.array([[80, 45, 40], [80, 116, 130]]), np.full(3, 0.001), [80000, 80000]
    )
    source = tmp_path / "input.h5"
    x.write(source)
    config = tmp_path / "fit.json"
    config.write_text(
        json.dumps(
            dict(
                parameters={"alpha": 0.03, "mu": 0.01},
                model={"type": "TotalCNModel3States", "fields": {"depth_family": "nb"}},
                depth_options={"reference_error_sd": 0, "likelihood_threads": 1},
                options={"focal_candidates": 2, "search_threads": 1},
            )
        )
    )
    out = tmp_path / "fit"
    assert main([command, str(source), flag, str(config), "--out", str(out)]) == 0
    saved = api.load_result(out)
    direct = api.infer_cohort(
        x,
        model=api.TotalCNModel3States(depth_family="nb"),
        parameters=DepthParameters(0.03, 0.01),
        depth_options=DepthOptions.cohort_robust(
            reference_error_sd=0, likelihood_threads=1
        ),
        options=api.SharedBoundaryOptions(focal_candidates=2, search_threads=1),
    )
    assert saved.score == direct.score and saved.converged
    pd.testing.assert_frame_equal(direct.memberships, saved.memberships)
    assert [p.cuts for _, p, _ in saved.domains] == [
        p.cuts for _, p, _ in direct.domains
    ]
    for (_, a, _), (_, b, _) in zip(direct.domains, saved.domains, strict=True):
        np.testing.assert_array_equal(a.barcode_probabilities, b.barcode_probabilities)
    if command == "infer":
        # An explicitly supplied legacy default still conflicts with native settings.
        assert (
            main(
                [
                    command,
                    str(source),
                    flag,
                    str(config),
                    "--region-filter",
                    "supported",
                    "--out",
                    str(tmp_path / "conflict"),
                ]
            )
            == 1
        )
        assert not (tmp_path / "conflict").exists()
    config.write_text('{"parameters":{"alpha":-1}}')
    assert (
        main(
            [
                "infer-cohort",
                str(source),
                "--config",
                str(config),
                "--out",
                str(tmp_path / "invalid"),
            ]
        )
        == 1
    )
    assert not (tmp_path / "invalid").exists()
