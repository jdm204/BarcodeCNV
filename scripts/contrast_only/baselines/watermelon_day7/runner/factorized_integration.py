"""Algebraically equivalent shared-effect integration, with bounded temporaries.

The pair integral factors into a dot product over quadrature nodes. Row shifts
keep exponentials bounded. Extremely small overlap uses the original log-space
calculation to avoid underflow. Only floating-point evaluation order changes.
"""

import numpy as np
from scipy.special import logsumexp


def assemble(self, terms, left, right):
    merged = np.empty((len(terms), self.k))
    split = np.empty((len(terms), self.k * self.k))
    for start in range(0, len(terms), 32):
        end = min(start + 32, len(terms))
        chunk = terms[start:end]
        lhs = chunk[:, list(left)].sum(1)
        rhs = chunk[:, list(right)].sum(1)
        merged[start:end] = logsumexp(lhs + rhs + self.lw, axis=-1)
        aa, bb = lhs + self.lw / 2, rhs + self.lw / 2
        la, lb = aa.max(-1), bb.max(-1)
        integral = np.einsum(
            "gkq,glq->gkl",
            np.exp(aa - la[:, :, None]),
            np.exp(bb - lb[:, :, None]),
            optimize=True,
        )
        tiny = integral < 1e-200
        with np.errstate(divide="ignore"):
            value = np.log(integral) + la[:, :, None] + lb[:, None, :]
        if tiny.any():
            gi, ki, li = np.nonzero(tiny)
            value[gi, ki, li] = logsumexp(lhs[gi, ki] + rhs[gi, li] + self.lw, axis=-1)
        # The diagonal is exactly the merged hypothesis. Preserve this identity
        # bit-for-bit so zero-effect genes retain the original stable tie order.
        diagonal = np.arange(self.k)
        value[:, diagonal, diagonal] = merged[start:end]
        split[start:end] = value.reshape(end - start, -1)
    return merged, split
