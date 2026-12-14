import pandas as pd

from barcodecnv.grouping.reporting import GroupReport


def test_unrooted_paths_and_internal_private():
    # 7 is latent. 3 is an observed singleton between primary groups.
    edges = [
        dict(parent=u, child=v, allele_support=support)
        for u, v, support in [
            (1, 7, "rna_only"),
            (3, 7, "allele_supported"),
            (3, 2, "allele_supported"),
            (7, 4, "rna_only"),
            (4, 5, "unavailable"),
        ]
    ]
    report = GroupReport.from_fit([0, 0, 1, 1, 2, 3, 4, 5], edges)
    assert report.primary == {1, 2}
    assert report.evidence[0] == "unresolved"
    assert report.evidence[1] == "replicated"
    assert report.evidence[2] == "allele_supported_private"
    assert report.internal_private == {3, 4}
    assert report.connects_primary == [True, True, True, False, False]
    assert report.summary(None)["unresolved_barcodes"] == 2
    assert report.summary(None)["assigned_groups"] == 5
    assert not any(GroupReport.from_fit([1, 3, 4, 5], edges).connects_primary)


def test_flat_report_counts_regions_once_and_preserves_missing_calls():
    report = GroupReport.from_fit([1, 1, 2, 2, 8], [])
    assert report.evidence[8] == "uncorroborated_private"
    states = pd.DataFrame(
        {
            "group": [1, 2, 8] * 4,
            "region_id": list("aaabbbcccddd"),
            "state": ["2", "1", None, "2", None, "1", None, None, "1", "2", "2", None],
        }
    )
    result = report.annotate_states(states)
    pd.testing.assert_frame_equal(result[states.columns], states)
    assert result.contrast.tolist() == (
        ["primary_contrast"] * 3
        + ["private_only"] * 3
        + ["insufficient_primary"] * 3
        + ["no_state_difference"] * 3
    )
    assert report.summary(result)["primary_contrasts"] == 1
    assert report.summary(result)["private_only"] == 1
    assert report.annotate_states(pd.DataFrame()).empty
