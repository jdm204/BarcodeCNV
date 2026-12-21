"""Clone-wise expression profiles and cell fit diagnostics."""

import numpy as np
from scipy.special import gammaln, xlogy


def barcode_units(ci, barcodes):
    """Index unique (clone, barcode) units once for pooling and classifier weights."""
    _, bc_codes = np.unique(barcodes, return_inverse=True)
    n_bc = int(bc_codes.max()) + 1 if len(bc_codes) else 1
    unit_keys = ci * n_bc + bc_codes
    uniq_units, unit_inv, unit_counts = np.unique(
        unit_keys, return_inverse=True, return_counts=True
    )
    return uniq_units // n_bc, unit_inv, unit_counts


def pool_profiles(y, libraries, ci, n_clones, units):
    """Estimate expression rates by clone and bin, optionally balancing barcodes."""
    sizes = np.bincount(ci, minlength=n_clones)
    if units is None:
        return np.array(
            [
                (y[ci == k].sum(0) + 0.5) / (libraries[ci == k].sum() + 1)
                for k in range(n_clones)
            ]
        ), sizes
    unit_clone, unit_inv, _ = units
    counts = np.zeros((len(unit_clone), y.shape[1]))
    np.add.at(counts, unit_inv, y)
    totals = np.bincount(unit_inv, weights=libraries)
    rates = (counts + 0.5) / (totals[:, None] + 1.0)
    return np.array([rates[unit_clone == k].mean(0) for k in range(n_clones)]), sizes


def fit_dispersions(y, libraries, ci, rate, sizes):
    """Shrink per-bin NB dispersions and account for finite clone support."""
    mu = rate[ci] * libraries[:, None]
    numerator = ((y - mu) ** 2 - mu).sum(0)
    denominator = (mu**2).sum(0)
    global_phi = max(1e-4, numerator.sum() / max(denominator.sum(), 1))
    phi = np.clip(
        (numerator + 20 * global_phi * np.mean(mu**2, axis=0))
        / np.maximum(denominator + 20 * np.mean(mu**2, axis=0), 1e-12),
        1e-4,
        100,
    )
    return phi[None, :] * (1 + 1 / sizes[:, None])


def _nb_logpmf(y, mu, size):
    return (
        gammaln(y + size)
        - gammaln(size)
        - gammaln(y + 1.0)
        + size * (np.log(size) - np.log(size + mu))
        + xlogy(y, mu)
        - y * np.log(size + mu)
    )


def goodness_of_fit(
    expression,
    libraries,
    chromosomes,
    *,
    rate,
    expression_dispersion,
    top_indices,
    expression_mask,
):
    """Per-cell library-size-invariant NB fit diagnostics under top clone."""
    n_cells = len(libraries)
    expr_dev = np.full(n_cells, np.nan, dtype=float)
    expr_chi2 = np.full(n_cells, np.nan, dtype=float)
    expr_max_chr_z = np.full(n_cells, np.nan, dtype=float)

    valid_expr = libraries > 0
    if expression_mask.any() and valid_expr.any():
        vi = np.flatnonzero(valid_expr)
        y = expression[vi][:, expression_mask]
        libs = libraries[vi]
        ci = top_indices[vi]
        mu = rate[ci][:, expression_mask] * libs[:, None]
        phi = expression_dispersion[ci][:, expression_mask]
        size = 1.0 / phi
        ll = _nb_logpmf(y, mu, size)
        ll_sat = _nb_logpmf(y, y, size)
        expr_dev[vi] = np.mean(2.0 * np.maximum(ll_sat - ll, 0.0), axis=1)
        var = np.maximum(mu + phi * (mu**2), 1e-8)
        z2 = ((y - mu) ** 2) / var
        expr_chi2[vi] = np.mean(np.minimum(z2, 25.0), axis=1)

        region_chroms = chromosomes[expression_mask]
        chrom_z = []
        for chrom in sorted(set(region_chroms)):
            cidx = np.flatnonzero(region_chroms == chrom)
            num_c = (y[:, cidx] - mu[:, cidx]).sum(axis=1)
            var_c = np.maximum(var[:, cidx].sum(axis=1), 1e-8)
            chrom_z.append(np.abs(num_c) / np.sqrt(var_c))
        if chrom_z:
            expr_max_chr_z[vi] = np.max(np.column_stack(chrom_z), axis=1)

    return dict(
        expression_deviance=expr_dev,
        expression_chi2=expr_chi2,
        expression_max_chrom_z=expr_max_chr_z,
    )
