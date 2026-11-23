"""One allele-blind anchor per molecule key, with separate same-read phase evidence."""

import json
from collections import Counter
from dataclasses import replace
from itertools import groupby
from pathlib import Path

import numpy as np
from scipy.sparse import csc_matrix

from barcodecnv import api

OUT = Path(__file__).resolve().parent


def witnessed_pattern(patterns, eligible):
    """Retain a single actual alignment. Never stitch disjoint observations."""
    seen = {}
    for pattern in patterns:
        for row, allele in pattern:
            if row in eligible:
                seen[row] = seen[row] | {allele} if row in seen else {allele}
    options = [
        tuple(
            sorted(
                (eligible[row], a)
                for row, a in pat
                if row in eligible and len(seen[row]) == 1
            )
        )
        for pat in patterns
    ]
    return min(options, key=lambda pat: (-len(pat), tuple(j for j, _ in pat))), len(
        seen
    )


def records_for_key(rows):
    if len(rows) == 1:
        return [rows[0][4]]
    # A reused UMI on distinct annotated genes with disjoint SNPs is distinguishable.
    # Otherwise conservatively allow the ambiguous cell/UMI only one count.
    sites = set()
    for _, _, _, gene, patterns in rows:
        observed = {s for p in patterns for s, a in p}
        if not gene or ";" in gene or sites.intersection(observed):
            return [[p for r in rows for p in r[4]]]
        sites.update(observed)
    return [r[4] for r in rows]


def main():
    cfg = json.loads((OUT / "input-settings.json").read_text())
    prep = api.load_prepared(cfg["prepared"])
    alleles = prep.alleles
    deriv = prep.allele_derivation
    cells = {c: i for i, c in enumerate(alleles.cell_ids)}
    eligible = {
        int(r): i for i, r in enumerate(deriv.source_rows) if alleles.het[i] > 0
    }
    orientation = deriv.h1_is_alt.tolist()
    shape = alleles.h1.shape
    counts = np.zeros((2, *shape), np.int32)
    links = Counter()
    stats = Counter()
    by_chrom = {}
    stream = prep.measured_alleles.iter_read_patterns()
    for chrom, chrom_records in groupby(stream, lambda r: r[0]):
        before = stats.copy()
        for (_, cell, _umi), group in groupby(
            chrom_records, lambda r: (r[0], r[1], r[2])
        ):
            records = list(group)
            stats["catalogue_entries"] += len(records)
            for patterns in records_for_key(records):
                pat, distinct = witnessed_pattern(patterns, eligible)
                if not pat:
                    continue
                anchor, base = pat[0]
                counts[int(base != orientation[anchor]), anchor, cells[cell]] += 1
                stats["molecules"] += 1
                stats["observed_site_votes_in_chosen_alignments"] += len(pat)
                stats["distinct_eligible_sites_before_conflict_filter"] += distinct
                if len(pat) > 1:
                    stats["linked_molecules"] += 1
                    # Copy-state-independent parity vector, invariant to changing homolog.
                    haps = [int(a != orientation[j]) for j, a in pat]
                    links[tuple((j, h ^ haps[0]) for (j, _), h in zip(pat, haps))] += 1
        by_chrom[chrom] = dict(stats - before)
        print(chrom, by_chrom[chrom], flush=True)
    assert (
        counts.sum() == stats["molecules"]
        and sum(links.values()) == stats["linked_molecules"]
    )
    h1, h2 = (csc_matrix(a) for a in counts)
    candidate = replace(
        prep,
        alleles=replace(alleles, h1=h1, h2=h2),
        allele_derivation=None,
        provenance={
            **prep.provenance,
            "molecule_test": "Single witnessed pattern per molecule; allele-blind leftmost dosage anchor; physical parity recorded separately.",
        },
    )
    candidate.write(OUT / "molecule-input.h5")
    assert (
        int(candidate.bundle.h1.sum() + candidate.bundle.h2.sum()) == stats["molecules"]
    )
    stats["control_site_votes"] = int(alleles.h1.sum() + alleles.h2.sum())
    with (OUT / "physical-factors.jsonl").open("w") as f:
        for key, v in sorted(links.items()):
            print(json.dumps([key, v]), file=f)
    (OUT / "count-audit.json").write_text(
        json.dumps(dict(totals=dict(stats), by_chromosome=by_chrom), indent=2)
    )
    cfg["prepared"] = str(OUT / "molecule-input.h5")
    (OUT / "settings.json").write_text(json.dumps(cfg, indent=2) + "\n")


if __name__ == "__main__":
    main()
