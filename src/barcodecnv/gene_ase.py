"""Gene-level allelic outliers for the experimental cohort likelihood.

Each barcode and assigned gene draws one indicator. Inliers use the CNA
state's haplotype ratio at each SNP. An outlier draws one donor-oriented
ratio, shared over the gene's SNPs and independent of copy number. Both
explanations retain the same site dispersion, heterozygosity weights and
phase process. The outlier prior is uniform over a finite midpoint grid.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit, logsumexp, xlogy
from scipy.stats import betabinom


def locus_hosts(data, marker_indices, annotation):
    """Assign assayed SNPs to host genes using one-based inclusive coordinates.

    When an observed SNP overlaps multiple genes, join their allelic evidence
    into one unit. An intergenic SNP keeps its ordinary site likelihood. The
    returned labels describe genomic overlap, not transcript-of-origin calls.
    """
    from .gene_annotation import gene_spans

    genes = gene_spans(annotation)
    active = (data.alleles.het > 0) & ((data.alleles.h1 + data.alleles.h2) > 0)
    observed = np.unique(data.alleles.locus[active])
    loc = data.loci
    observed = observed[np.isin(loc.marker[observed], marker_indices)]
    chrom = np.array(data.grid.chrom)[loc.marker[observed]]
    result = np.full(len(loc), -1, int)
    groups = []
    for c in np.unique(chrom):
        loci = observed[chrom == c]
        positions = loc.position[loci]
        region = genes[
            (genes.chromosome == c)
            & (genes.end >= positions.min())
            & (genes.start <= positions.max())
        ]
        parents = {}
        assignments = {}

        def root(g, parents=parents):
            while parents[g] != g:
                parents[g] = parents[parents[g]]
                g = parents[g]
            return g

        for gene in region.itertuples():
            lo = positions.searchsorted(gene.start)
            hi = positions.searchsorted(gene.end, side="right")
            if hi == lo:
                continue
            parents.setdefault(gene.gene, gene.gene)
            for locus in loci[lo:hi]:
                other = assignments.setdefault(locus, gene.gene)
                parents[root(gene.gene)] = root(other)
        names = {}
        for gene in parents:
            names.setdefault(root(gene), []).append(gene)
        indices = {}
        for representative, members in sorted(names.items()):
            indices[representative] = len(groups)
            groups.append(tuple(sorted(members)))
        for locus, gene in assignments.items():
            result[locus] = indices[root(gene)]
    return result, tuple(groups)


@dataclass(frozen=True)
class ASEPosterior:
    probabilities: np.ndarray
    constant: float


class GeneASEFactors:
    def __init__(self, data, model, parameters, ix, terms, hosts, probability, bins):
        hosts = np.asarray(hosts)
        if (
            hosts.shape != (len(data.loci),)
            or not np.issubdtype(hosts.dtype, np.integer)
            or np.any(hosts < -1)
        ):
            raise ValueError("ASE needs one integer host per SNP (-1 for unassigned)")
        if (
            isinstance(bins, bool)
            or not isinstance(bins, (int, np.integer))
            or bins < 2
        ):
            raise ValueError("ASE ratio grid needs at least two bins")
        if not np.isfinite(probability) or not 0 < probability < 1:
            raise ValueError(
                "ASE mixture probability must lie strictly between zero and one"
            )
        alleles = data.alleles
        self.probability = probability
        self.host_loci = np.flatnonzero(hosts >= 0)
        self.host_ids = hosts[self.host_loci]
        ids = hosts[alleles.locus]
        keep = (ids >= 0) & (alleles.het > 0) & ((alleles.h1 + alleles.h2) > 0)
        self.barcode = alleles.group[keep]
        self.marker = np.searchsorted(ix, data.loci.marker[alleles.locus[keep]])
        self.units, self.unit = np.unique(
            np.column_stack((self.barcode, ids[keep])), axis=0, return_inverse=True
        )
        self.inlier = terms[keep]
        self.prior = np.r_[1 - probability, np.full(bins, probability / bins)]
        self.ratios = (np.arange(bins) + 0.5) / bins
        fraction = np.clip(
            expit(logit(self.ratios) + parameters.allele_logit_bias), 1e-6, 1 - 1e-6
        )
        concentration = model.allele_concentration
        a, b = fraction * concentration, (1 - fraction) * concentration
        counts = np.column_stack((alleles.h1[keep], alleles.h2[keep]))
        self.alternative = (
            np.stack(
                [
                    betabinom.logpmf(counts[:, ph, None], counts.sum(1)[:, None], a, b)
                    for ph in (0, 1)
                ],
                axis=-1,
            )
            * alleles.het[keep, None, None]
        )

    def initial(self):
        # The old emission is exactly the conditional all-inlier model.
        weights = np.zeros((len(self.units), len(self.prior)))
        weights[:, 0] = 1
        return ASEPosterior(weights, len(self.units) * np.log(self.prior[0]))

    def update(self, cn, phase, cuts):
        segment = np.searchsorted(cuts[1:], self.marker, side="right")
        orient = phase[self.marker]
        cn_weights = cn[self.barcode, segment]
        inlier = np.einsum("rks,rk,rs->r", self.inlier, cn_weights, orient)
        alt = np.einsum("rjs,rs->rj", self.alternative, orient)
        scores = np.broadcast_to(
            np.log(self.prior), (len(self.units), len(self.prior))
        ).copy()
        np.add.at(scores, self.unit, np.column_stack((inlier, alt)))
        weights = np.exp(scores - logsumexp(scores, axis=1, keepdims=True))
        constant = np.sum(weights * np.log(self.prior) - xlogy(weights, weights))
        return ASEPosterior(weights, float(constant))

    def emission(self, base, posterior):
        weights = posterior.probabilities[self.unit]
        alternative = np.einsum("rj,rjs->rs", weights[:, 1:], self.alternative)
        delta = alternative[:, None, :] - (1 - weights[:, :1, None]) * self.inlier
        effective = base.copy()
        np.add.at(effective, (self.barcode, self.marker), delta)
        return effective
