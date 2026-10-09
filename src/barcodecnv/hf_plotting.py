"""Colour conventions for observed haplotype fractions (always on 0–1)."""

from matplotlib import colormaps
from matplotlib.colors import LinearSegmentedColormap


def hf_colormap(palette="signed"):
    """Signed preserves orientation; symmetric highlights allele-ratio magnitude.

    Symmetric anchors: purple at 0/1, orange at 1/4 and 3/4, blue at
    1/3 and 2/3, white at 1/2. These are colour anchors, not CN assignments.
    """
    if palette == "signed":
        return colormaps["PuOr_r"]
    if palette == "symmetric":
        return LinearSegmentedColormap.from_list(
            "hf_symmetric",
            [
                (0, "#542788"),
                (0.25, "#E69F00"),
                (1 / 3, "#0072B2"),
                (0.5, "#ffffff"),
                (2 / 3, "#0072B2"),
                (0.75, "#E69F00"),
                (1, "#542788"),
            ],
            N=1025,
        )
    raise ValueError("hf_palette must be 'signed' or 'symmetric'")
