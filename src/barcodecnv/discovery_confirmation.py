"""Expression-guided HF replication diagnostics, separate from seed selection."""

import logging

import numpy as np
import pandas as pd

from .discovery_data import partition_modes
from .discovery_phase import emissions, fit, predictive

LOG = logging.getLogger("barcodecnv")


def confirm_expression_modes(data, windows, raw, alleles, neff, options):
    regions = []
    for (chrom, arm), table in windows.groupby(["chrom", "arm"], sort=False):
        left = int(table.start.min())
        right = int(table.end.max())
        for width in options.hf_confirmation_widths:
            for lo in range(left, right, width):
                regions.append(
                    dict(
                        chrom=chrom,
                        arm=arm,
                        start=lo,
                        end=min(lo + width, right),
                        scale_bp=width,
                    )
                )
        regions.append(
            dict(chrom=chrom, arm=arm, start=left, end=right, scale_bp=right - left)
        )
    rows = []
    assignments = []
    b = data.bundle
    for region_id, r in enumerate(regions):
        genes = (
            (data.chrom == r["chrom"])
            & (data.position >= r["start"])
            & (data.position < r["end"])
        )
        ix = np.flatnonzero(
            (data.locus_chrom == r["chrom"])
            & (data.locus_position >= r["start"])
            & (data.locus_position < r["end"])
        )
        row = dict(
            **r,
            genes=int(genes.sum()),
            loci=len(ix),
            hf_ab=np.nan,
            hf_ba=np.nan,
            hf_score=np.nan,
            partition_agreement=np.nan,
            min_group_size=0,
            converged=False,
        )
        if (
            genes.sum() >= options.min_genes
            and len(ix) >= options.min_loci
            and len(data.members) >= 2 * options.hf_minimum_mode_barcodes
        ):
            tr = data.phase_transitions(ix)
            em = [
                emissions(a[ix], bb[ix], b.het[ix], options.allele_concentration)
                for a, bb in alleles
            ]
            labels = []
            convergence = []
            for side in [0, 1]:
                lab = partition_modes(
                    raw[side][genes].mean(0),
                    neff[side],
                    options.hf_minimum_mode_barcodes,
                )
                labels.append(lab)
                grouped = np.stack(
                    [em[side][:, lab == g].sum(1) for g in [0, 1]], axis=1
                )
                null, alt, diag = fit(
                    grouped,
                    tr,
                    seed=options.seed,
                    prior_sd=options.allele_prior_sd,
                    max_iterations=options.phase_iterations,
                )
                row[["hf_ab", "hf_ba"][side]] = float(
                    predictive(em[side], em[1 - side], tr, alt[lab])
                    - predictive(em[side], em[1 - side], tr, null[lab])
                )
                convergence.append(diag["converged"])
                assignments.extend(
                    dict(region=region_id, side=side, barcode=barcode, mode=int(g))
                    for barcode, g in zip(b.barcodes, lab)
                )
            row["partition_agreement"] = float(
                max(np.mean(labels[0] == labels[1]), np.mean(labels[0] != labels[1]))
            )
            row["min_group_size"] = int(min(np.bincount(v).min() for v in labels))
            row["hf_score"] = min(row["hf_ab"], row["hf_ba"])
            row["converged"] = all(convergence)
        rows.append(row)
    LOG.info("Expression-guided HF diagnostics complete: %s regions", len(rows))
    return pd.DataFrame(rows), pd.DataFrame(assignments)
