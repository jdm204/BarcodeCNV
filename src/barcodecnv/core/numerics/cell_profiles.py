"""Clone-wise expression and allele profiles and cell fit diagnostics."""

import numpy as np
from scipy.special import betaln, gammaln, xlogy


def relative_phase(log_transitions, bins, eligible, depth):
    """P(same orientation as the deepest eligible SNP in the same feature).

    A symmetric binary transition multiplies the expected phase sign by
    P(stay) - P(flip). Compose through *all* intervening loci, including
    masked SNPs. A disconnected locus has probability 0.5.
    """
    phase = np.full(len(bins), 0.5)
    active = np.flatnonzero(eligible)
    if not len(active):
        return phase
    if not np.allclose(log_transitions, log_transitions[:, ::-1, ::-1]):
        raise ValueError("Relative phase requires symmetric transitions")
    sign = np.exp(log_transitions[:, 0, 0]) - np.exp(log_transitions[:, 0, 1])
    # Eligible positions are in genomic order, so each bin is one run.
    for ix in np.split(active, np.flatnonzero(np.diff(bins[active])) + 1):
        anchor = ix[np.argmax(depth[ix])]
        lo, hi = ix[0], ix[-1]
        if depth[anchor] == 0:
            continue
        phase[anchor] = 1.0
        phase[lo:anchor] = (1 + np.cumprod(sign[lo:anchor][::-1])[::-1]) / 2
        phase[anchor + 1 : hi + 1] = (1 + np.cumprod(sign[anchor:hi])) / 2
    return phase


def barcode_units(ci, barcodes):
    """Index unique (clone, barcode) units once for pooling and classifier weights."""
    _, bc_codes = np.unique(barcodes, return_inverse=True)
    n_bc = int(bc_codes.max()) + 1 if len(bc_codes) else 1
    unit_keys = ci * n_bc + bc_codes
    uniq_units, unit_inv, unit_counts = np.unique(
        unit_keys, return_inverse=True, return_counts=True
    )
    return uniq_units // n_bc, unit_inv, unit_counts


def pool_profiles(y, a, n, libraries, ci, n_clones, units):
    """Estimate rates, haplotype fractions and support by clone and bin."""
    n_bins = y.shape[1]
    rates, fractions, support, sizes = [], [], [], []
    if units is not None:
        unit_clone, unit_inv, unit_counts = units
        n_units = len(unit_clone)
        u_y = np.zeros((n_units, n_bins), dtype=np.float64)
        u_a = np.zeros((n_units, n_bins), dtype=np.float64)
        u_n = np.zeros((n_units, n_bins), dtype=np.float64)
        u_lib = np.bincount(unit_inv, weights=libraries, minlength=n_units)
        np.add.at(u_y, unit_inv, y)
        np.add.at(u_a, unit_inv, a)
        np.add.at(u_n, unit_inv, n)
        u_rates = (u_y + 0.5) / (u_lib[:, None] + 1.0)
        u_fracs = (u_a + 0.5) / (u_n + 1.0)
        for idx_c in range(n_clones):
            sel = unit_clone == idx_c
            rates.append(u_rates[sel].mean(axis=0))
            fractions.append(u_fracs[sel].mean(axis=0))
            support.append(u_n[sel].sum(axis=0))
            sizes.append(int(unit_counts[sel].sum()))
    else:
        for idx_c in range(n_clones):
            mask = ci == idx_c
            rates.append((y[mask].sum(0) + 0.5) / (libraries[mask].sum() + 1))
            fractions.append((a[mask].sum(0) + 0.5) / (n[mask].sum(0) + 1))
            support.append(n[mask].sum(0))
            sizes.append(int(mask.sum()))
    rate, fraction, support = map(np.asarray, (rates, fractions, support))
    return rate, fraction, support, np.asarray(sizes)


def fit_dispersions(y, a, n, libraries, ci, rate, fraction, support, sizes):
    """Shrink per-bin dispersions and account for finite clone support."""
    mu = rate[ci] * libraries[:, None]
    # NB and Beta-Binomial dispersion estimates feed goodness_of_fit() OOD diagnostics.
    numerator = ((y - mu) ** 2 - mu).sum(0)
    denominator = (mu**2).sum(0)
    global_phi = max(1e-4, numerator.sum() / max(denominator.sum(), 1))
    phi = np.clip(
        (numerator + 20 * global_phi * np.mean(mu**2, axis=0))
        / np.maximum(denominator + 20 * np.mean(mu**2, axis=0), 1e-12),
        1e-4,
        100,
    )
    pp = fraction[ci]
    variance = pp * (1 - pp)
    numerator = ((a - n * pp) ** 2 - n * variance).sum(0)
    denominator = (n * (n - 1) * variance).sum(0)
    global_rho = np.clip(numerator.sum() / max(denominator.sum(), 1), 1e-4, 0.95)
    rho = np.clip((numerator + 20 * global_rho) / (denominator + 20), 1e-4, 0.95)
    phi = phi[None, :] * (1 + 1 / sizes[:, None])
    rho = rho[None, :] + (1 - rho[None, :]) / (support + 1)
    rho = np.clip(rho, 1e-4, 0.99)
    return phi, rho


def _nb_logpmf(y, mu, size):
    return (
        gammaln(y + size)
        - gammaln(size)
        - gammaln(y + 1.0)
        + size * (np.log(size) - np.log(size + mu))
        + xlogy(y, mu)
        - y * np.log(size + mu)
    )


def _bb_logpmf_unnorm(a, n, prob, conc):
    alpha, beta = prob * conc, (1.0 - prob) * conc
    return betaln(a + alpha, n - a + beta) - betaln(alpha, beta)


def goodness_of_fit(
    expression,
    haplotype,
    allele_total,
    libraries,
    chromosomes,
    *,
    rate,
    expression_dispersion,
    fraction,
    allele_dispersion,
    top_indices,
    expression_mask,
    allele_mask,
):
    """Per-cell library-size-invariant NB and Beta-Binomial fit diagnostics under top clone."""
    n_cells = len(libraries)
    expr_dev = np.full(n_cells, np.nan, dtype=float)
    expr_chi2 = np.full(n_cells, np.nan, dtype=float)
    expr_max_chr_z = np.full(n_cells, np.nan, dtype=float)
    allele_dev = np.full(n_cells, np.nan, dtype=float)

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

    if allele_mask.any():
        a = haplotype[:, allele_mask]
        n = allele_total[:, allele_mask]
        has_reads = n > 0
        obs_bins = has_reads.sum(axis=1)
        valid_al = obs_bins > 0
        if valid_al.any():
            vi = np.flatnonzero(valid_al)
            a_v, n_v = a[vi], n[vi]
            hr_v = has_reads[vi]
            ci = top_indices[vi]
            prob = fraction[ci][:, allele_mask]
            rho = allele_dispersion[ci][:, allele_mask]
            conc = np.maximum(1.0 / rho - 1.0, 1e-3)
            ll = _bb_logpmf_unnorm(a_v, n_v, prob, conc)
            p_hat = np.clip(np.divide(a_v, np.maximum(n_v, 1.0)), 1e-6, 1.0 - 1e-6)
            ll_sat = _bb_logpmf_unnorm(a_v, n_v, p_hat, conc)
            dev_mat = np.where(hr_v, 2.0 * np.maximum(ll_sat - ll, 0.0), 0.0)
            allele_dev[vi] = dev_mat.sum(axis=1) / obs_bins[vi]

    return dict(
        expression_deviance=expr_dev,
        expression_chi2=expr_chi2,
        expression_max_chrom_z=expr_max_chr_z,
        allele_deviance=allele_dev,
    )
