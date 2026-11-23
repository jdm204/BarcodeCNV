"""Compare balance and a single-homolog gain on three frozen RBL1 intervals.

Run with the archive root (benchmarks/results) and an output directory. The
two allele likelihoods use the same molecule keys and allele-blind anchors.
The linked version uses all co-observed sites within the chosen gene unit.
The genetic-map prior allows one switch per cM on average. The two states
have an equal initial prior, integrating over the identity of the gained
homolog. A gene has a 5% prior probability of either shared allelic bias or
focal-private ASE, with equal prior weight on the two possibilities.

RNA calibration uses other autosomes in the focal and comparison barcodes.
Report both fixed 1.5-fold and attenuated regional RNA responses. Scores are
natural log marginal likelihood ratios conditional on the proposed group,
boundaries, and calibration. Deletions remove one overlapping gene block or
unannotated 100 kb unit from both evidence channels.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.sparse import csc_matrix, csr_matrix
from scipy.special import betaln, expit, logit, logsumexp

from barcodecnv.preprocessing_settings import AlleleCountingOptions
from barcodecnv.read_patterns import iter_patterns, write_patterns

REGIONS = [
    ("D007.S005", "chr6", "B03", ["B17"]),
    ("D012.S002", "chr10", "B07", ["B04", "B06", "B11", "B13"]),
    ("D017.S002", "chr15", "B07", ["B04", "B06", "B11", "B13"]),
]
IDENTITY = np.array([[0.0, -np.inf], [-np.inf, 0.0]])


def gene_islands(annotation):
    result = {}
    for chrom, genes in annotation.groupby("chromosome"):
        spans = (
            genes[["gene_start", "gene_end"]]
            .drop_duplicates()
            .sort_values("gene_start")
        )
        starts, ends = spans.to_numpy().T
        right = np.maximum.accumulate(ends)
        first = np.r_[True, starts[1:] > right[:-1]]
        last = np.r_[first[1:], True]
        result[chrom] = starts[first], right[last]
    return result


def marker_units(positions, islands):
    starts, ends = islands
    ix = starts.searchsorted(positions, side="right") - 1
    covered = (ix >= 0) & (positions <= ends[ix])
    return np.where(covered, starts[ix], -(positions // 100_000 + 1))


def product(a, b):
    return np.logaddexp(
        a[..., :, 0, None] + b[..., None, 0, :], a[..., :, 1, None] + b[..., None, 1, :]
    )


def transition(distance):
    p = -np.expm1(-2 * distance) / 2
    with np.errstate(divide="ignore"):
        return np.log([[1 - p, p], [p, 1 - p]])


def molecule_patterns(payload, labels, runs, donor):
    counts = defaultdict(Counter)
    audit = Counter()
    for _, cell, _, _, pats in iter_patterns(payload):
        audit["keys"] += 1
        # Select a single witnessed pattern by coverage and position only.
        # Avoid claiming that disjoint alignments with the same UMI establish phase.
        votes = defaultdict(set)
        for pattern in pats:
            for j, a in pattern:
                votes[j].add(a)
        clean = []
        for pattern in pats:
            per_run = defaultdict(list)
            for j, a in pattern:
                if len(votes[j]) == 1:
                    per_run[runs[j]].append((j, int(a == donor[j])))
            clean.extend(map(tuple, per_run.values()))
        if not clean:
            audit["uninformative"] += 1
            continue
        pat = min(clean, key=lambda p: (-len(p), tuple(j for j, _ in p)))
        audit["multisite"] += len(pat) > 1
        counts[runs[pat[0][0]]][labels[cell], pat] += 1
    return counts, audit


def transfer(start, end, cm, patterns, fractions, linked):
    """Exact transfer over all switch paths spanned by a same-read factor."""
    left = start
    spans = np.arange(start, end)
    grouped = defaultdict(list)
    for (g, pat), n in patterns.items():
        if not linked:
            pat = pat[:1]
        first, last = pat[0][0], pat[-1][0]
        spans[first - start] = max(spans[first - start], last)
        grouped[first].append((g, pat, n))
    result = IDENTITY.copy()
    while left < end:
        right = left
        j = left
        while j <= right:
            right = max(right, spans[j - start])
            j += 1
        nsites = right - left + 1
        if nsites > 18:
            raise ValueError("read span too wide for the enumerated regional oracle")
        states = (np.arange(2**nsites)[:, None] >> np.arange(nsites)) & 1
        prob = np.zeros((len(fractions), len(states)))
        for j in range(left + 1, right + 1):
            h, k = states[:, j - left - 1], states[:, j - left]
            prob += transition(cm[j] - cm[j - 1])[h, k]
        for j in range(left, right + 1):
            for g, pat, n in grouped[j]:
                # 1% symmetric base error, marginalize one originating homolog per molecule.
                mismatch = sum(states[:, i - left] != a for i, a in pat)
                l0 = mismatch * np.log(0.01) + (len(pat) - mismatch) * np.log(0.99)
                l1 = (len(pat) - mismatch) * np.log(0.01) + mismatch * np.log(0.99)
                f = fractions[:, g, None]
                prob += n * np.logaddexp(np.log(f) + l0, np.log1p(-f) + l1)
        operator = np.full((len(fractions), 2, 2), -np.inf)
        for a in range(2):
            for b in range(2):
                take = (states[:, 0] == a) & (states[:, -1] == b)
                if take.any():
                    operator[:, a, b] = logsumexp(prob[:, take], axis=1)
        entry = transition(cm[left] - cm[left - 1]) if left else IDENTITY
        result = product(result, product(entry, operator))
        left = right + 1
    return result


def allele_operators(cm, runs, patterns, linked, ase):
    # Shared gene bias or focal-private ASE. The same nuisance prior is used in
    # both hypotheses. Other barcodes supply allele-parity information only.
    grid = (np.arange(8) + 0.5) / 8
    out = [[], []]
    for h in range(2):
        focal = (0.5, 2 / 3)[h]
        fractions = np.array(
            [[focal, 0.5, 0.5]]
            + [[expit(logit(q) + h * np.log(2)), q, 0.5] for q in grid]
            + [[q, 0.5, 0.5] for q in grid]
        )
        prior = np.r_[1 - ase, np.full(2 * len(grid), ase / (2 * len(grid)))]
        with np.errstate(divide="ignore"):
            prior = np.log(prior)
        for r in np.unique(runs):
            sites = np.flatnonzero(runs == r)
            op = transfer(sites[0], sites[-1] + 1, cm, patterns[r], fractions, linked)
            out[h].append(logsumexp(op + prior[:, None, None], axis=0))
    return out


def phase_scores(ops, cm, runs, units, all_units):
    # Replace an omitted unit by its bare donor switch process. This propagates
    # phase across the gap and removes that unit's data under both hypotheses.
    null = [
        transition(cm[ix[-1]] - cm[max(0, ix[0] - 1)])
        for r in np.unique(runs)
        for ix in [np.flatnonzero(runs == r)]
    ]
    drops = np.r_[np.iinfo(np.int64).min, all_units]
    scores = np.zeros((2, len(drops)))
    for h, chain in enumerate(ops):
        forward = np.full((len(drops), 2), -np.log(2.0))
        for i, op in enumerate(chain):
            mat = np.where((drops == units[i])[:, None, None], null[i], op)
            forward = np.logaddexp(
                forward[:, 0, None] + mat[:, 0], forward[:, 1, None] + mat[:, 1]
            )
        scores[h] = np.logaddexp(forward[:, 0], forward[:, 1])
    return scores[1] - scores[0]


def rna_terms(
    h5, chrom, limits, cell_groups, islands, *, calibration_exclusions=(), order=24
):
    reads = h5["counts/expression"]
    shape = tuple(reads["shape"][:])
    ptr = reads["indptr"][:]
    counts = (csr_matrix if len(ptr) == shape[0] + 1 else csc_matrix)(
        (reads["data"][:], reads["indices"][:], ptr), shape=shape
    ).tocsr()
    ids = h5["cells/id"].asstr()[:]
    who = np.array([cell_groups[s] for s in ids])
    lib = h5["cells/library"][:]
    x, y = [np.asarray(counts[:, who == j].sum(1)).ravel() for j in range(2)]
    exposure = np.log(lib[who == 0].sum() / lib[who == 1].sum())
    marker = h5["genes/marker"][:]
    chroms = h5["grid/chrom"].asstr()[:][marker]
    pos = ((h5["grid/start"][:] + h5["grid/end"][:]) // 2)[marker]
    active = (h5["genes/reference_fraction"][:] > 0) & (x + y > 0)
    bg = (
        active
        & (chroms != chrom)
        & np.isin(chroms, ["chr" + str(i) for i in range(1, 23)])
    )

    for lo, hi in calibration_exclusions:
        bg &= (marker < lo) | (marker > hi)

    def ll(a, b, eta, precision):
        q = expit(eta) * precision
        return betaln(a + q, b + precision - q) - betaln(q, precision - q)

    def loss(par):
        return -ll(x[bg], y[bg], exposure + par[0], np.exp(par[1])).sum()

    cal = minimize(loss, [0.0, 3.0], method="L-BFGS-B", bounds=[(-3, 3), (-2, 11)])
    if not cal.success:
        raise RuntimeError(cal.message)
    eta = exposure + cal.x[0]
    precision = np.exp(cal.x[1])
    keep = active & (chroms == chrom) & (marker >= limits[0]) & (marker <= limits[1])
    # The strict column is the originally posed 3-copy expression model.
    # Independently marginalize one shared response over log(1)..log(1.5)
    # for the secondary sensitivity column, including on every deletion.
    nodes, weights = np.polynomial.legendre.leggauss(order)
    shift = np.r_[np.log(1.5), (nodes + 1) * np.log(1.5) / 2]
    delta = ll(x[keep, None], y[keep, None], eta + shift, precision) - ll(
        x[keep, None], y[keep, None], eta, precision
    )
    gene_units = marker_units(pos[keep], islands)
    terms = defaultdict(lambda: np.zeros(len(shift)))
    for u, d in zip(gene_units, delta):
        terms[u] += d
    fold = np.nan
    if np.any(keep):
        estimate = minimize_scalar(
            lambda shift: -ll(x[keep], y[keep], eta + shift, precision).sum(),
            method="bounded",
            bounds=(-np.log(2.0), np.log(2.0)),
        )
        fold = np.exp(estimate.x)
    return (
        terms,
        np.log(weights / 2),
        dict(
            rna_fold=fold,
            rna_offset=cal.x[0],
            rna_precision=precision,
            genes=int(keep.sum()),
        ),
    )


def run(root, out):
    arch = root / "rbl1-genome-include-dual-20261117/result"
    out.mkdir(exist_ok=True, parents=True)
    aliases = (
        pd.read_csv(
            root
            / "rbl1-preferred-region-union-20261116/preferred_barcode_partition.tsv",
            sep="\t",
        )
        .set_index("lineage_barcode")
        .barcode_alias
    )
    ann = pd.read_csv(
        root / "baseline-gates-20261119/rbl1-dual-calls/genes-by-region.tsv.gz",
        sep="\t",
    )
    islands = gene_islands(ann)
    segments = pd.read_csv(arch / "segments.tsv", sep="\t").set_index("segment_id")
    report = []
    with h5py.File(arch / "prepared.h5") as f:
        records = json.loads(bytes(f["allele_evidence/records"][:]))
        source = f["allele_evidence/derived/source_rows"][:]
        ori = f["allele_evidence/derived/h1_is_alt"][:]
        marker = f["snps/marker"][:]
        bam = json.loads(f["preparation_provenance"][()])["arguments"]["bam"]
        for seg, chrom, focal, peers in REGIONS:
            st = perf_counter()
            ix = np.fromstring(
                segments.loc[seg, "marker_indices"].strip("(),"), sep=",", dtype=int
            )
            snps = np.flatnonzero(
                (marker >= ix[0]) & (marker <= ix[-1]) & (f["snps/het"][:] > 0)
            )
            keys = dict(
                zip(
                    f["cells/id"].asstr()[:], aliases.loc[f["cells/barcode"].asstr()[:]]
                )
            )
            labels = {
                c: 0 if a == focal else 1 if a in peers else 2 for c, a in keys.items()
            }
            rows = [records[source[i]] for i in snps]
            payload = out / (chrom + ".jsonl.gz")
            write_patterns(
                payload,
                bam,
                rows,
                set(labels),
                [chrom],
                AlleleCountingOptions(),
                "samtools",
            )
            extraction = perf_counter() - st
            cm = f["snps/genetic_cm"][:][snps]
            pos = f["snps/position"][:][snps]
            unit = marker_units(pos, islands[chrom])
            runs = np.cumsum(np.r_[False, np.diff(unit) != 0])
            run_units = unit[np.r_[True, np.diff(runs) != 0]]
            pats, audit = molecule_patterns(
                payload.read_bytes(), labels, runs, ori[snps]
            )
            rna, log_weights, meta = rna_terms(
                f, chrom, (ix[0], ix[-1]), labels, islands[chrom]
            )
            units = np.unique(np.r_[list(rna), run_units]).astype(int)
            total = sum(rna.values(), np.zeros(len(log_weights) + 1))
            rna_grid = np.stack([total, *[total - rna[u] for u in units]])
            expression = rna_grid[:, 0]
            attenuated = logsumexp(rna_grid[:, 1:] + log_weights, axis=1)
            for linked in [False, True]:
                t = perf_counter()
                ops = allele_operators(cm, runs, pats, linked, 0.05)
                alleles = phase_scores(ops, cm, runs, run_units, units)
                score = expression + alleles
                omit = score[1:].argmin() + 1
                sensitivity = attenuated + alleles
                omit_sens = sensitivity[1:].argmin() + 1
                record = dict(
                    flexible_rna=attenuated[0],
                    flexible_joint=sensitivity[0],
                    flexible_weakest=sensitivity[omit_sens],
                    flexible_omitted=units[omit_sens - 1],
                    allele_weakest=alleles[1:].min(),
                    allele_omitted=units[alleles[1:].argmin()],
                    segment=seg,
                    chromosome=chrom,
                    focal=focal,
                    peers=",".join(peers),
                    linked=linked,
                    allele_log_lr=alleles[0],
                    rna_log_lr=expression[0],
                    joint_log_lr=score[0],
                    weakest_after_deletion=score[omit],
                    deleted_unit=units[omit - 1],
                    allele_after_deletion=alleles[omit],
                    rna_after_deletion=expression[omit],
                    scoring_seconds=perf_counter() - t,
                    extraction_seconds=extraction,
                    sites=len(snps),
                    **audit,
                    **meta,
                )
                report.append(record)
                print(
                    chrom,
                    linked,
                    record["joint_log_lr"],
                    record["weakest_after_deletion"],
                    flush=True,
                )
                pd.DataFrame(report).to_csv(
                    out / "comparison.tsv", sep="\t", index=False
                )
                pd.DataFrame(
                    dict(
                        unit=units,
                        allele_log_lr=alleles[1:],
                        rna_log_lr=expression[1:],
                        joint_log_lr=score[1:],
                        flexible_joint=sensitivity[1:],
                    )
                ).to_csv(out / f"{chrom}-{linked}-omissions.tsv", sep="\t", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.results, args.out)
