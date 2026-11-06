"""The reusable path metric survives retirement of its old orchestration."""

import numpy as np

from barcodecnv.clone_calling import path_distances


def test_path_distances_match_pairwise_disagreement_and_preserve_draw_axis():
    paths = np.array(
        [
            [[0, 0, 1, 1], [0, 1, 1, 1], [2, 2, 2, 2]],
            [[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 0, 0]],
        ],
        dtype=np.uint8,
    )
    original = paths.copy()
    expected = (
        (paths[:, :, None, :] != paths[:, None, :, :]).mean(-1).transpose(1, 2, 0)
    )
    np.testing.assert_allclose(path_distances(paths), expected)
    np.testing.assert_array_equal(paths, original)
