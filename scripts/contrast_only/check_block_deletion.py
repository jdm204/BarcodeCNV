"""Challenge each ASE-aware pair constraint by withholding its most influential evidence unit."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from ase_state_sensitivity import advance, block_transfer
from evidence import _gene_islands
from regional_states import fit_region
from run import ARCHIVES, write_json
from scipy.special import logsumexp
from try_regional_states import color

from barcodecnv import api
from barcodecnv.depth_controls import DepthOptions, DepthWorkspace
from barcodecnv.gene_ase import GeneASEFactors, locus_hosts
from barcodecnv.model import allele_terms
from barcodecnv.phase_paths import compress_phase


def marker_blocks(positions, spans, cells, gap):
    """Overlapping genes form one unit. Outside genes, link nearby SNPs observed in a common cell."""
    starts, ends = spans
    k = np.searchsorted(starts, positions, side="right") - 1
    inside = (
        (k >= 0) & (positions <= ends[k])
        if len(k) and len(ends)
        else np.zeros(len(k), bool)
    )
    linked = np.zeros(len(k) + 1, int)
    last = {}
    for i, pos in enumerate(positions):
        if inside[i]:
            if i and inside[i - 1] and k[i - 1] == k[i]:
                linked[i] += 1
                linked[i + 1] -= 1
            last.clear()
        else:
            for cell in cells.get(i, ()):
                j = last.get(cell)
                if j is not None and pos - positions[j] <= gap:
                    linked[j + 1] += 1
                    linked[i + 1] -= 1
                last[cell] = i
    return np.cumsum(linked.cumsum()[:-1] == 0) - 1


def compose(first, second):
    return np.logaddexp(
        first[:, :, 0, None] + second[:, None, 0, :],
        first[:, :, 1, None] + second[:, None, 1, :],
    )


def omitted_alleles(terms, alt, hosts, phase, initial, unit, n_units):
    """Forward/backward integration, replacing each omitted unit by phase transitions alone."""
    states = terms.shape[1]
    before = np.tile(initial, (states, 1))
    kernels = []
    starts = np.r_[0, np.flatnonzero(np.diff(unit)) + 1, len(unit)]
    for a, z in zip(starts[:-1], starts[1:]):
        if a == z:
            continue
        bounds = np.r_[a, a + 1 + np.flatnonzero(np.diff(hosts[a:z])), z]
        kernel = None
        for x, y in zip(bounds[:-1], bounds[1:]):
            part = block_transfer(terms[x:y], phase[x:y])
            if hosts[x] >= 0:
                ase = block_transfer(alt[x:y], phase[x:y])
                part = np.logaddexp(
                    np.log(0.97) + part,
                    np.log(0.03 / len(ase)) + logsumexp(ase, axis=0),
                )
            kernel = part if kernel is None else compose(kernel, part)
        bridge = block_transfer(np.zeros((z - a, 1, 2)), phase[a:z])[0]
        kernels.append((unit[a], before, kernel, bridge))
        before = advance(before, kernel)
    full = logsumexp(before, axis=1)
    omitted = np.tile(full, (n_units, 1))
    after = np.zeros_like(before)
    for u, before, kernel, bridge in reversed(kernels):
        tail = bridge[None, :, :] + after[:, None, :]
        omitted[u] = logsumexp(
            before + np.logaddexp(tail[:, :, 0], tail[:, :, 1]), axis=1
        )
        tail = kernel + after[:, None, :]
        after = np.logaddexp(tail[:, :, 0], tail[:, :, 1])
    return full, omitted


def run(results, out, gap):
    start = perf_counter()
    archive = results / ARCHIVES["rbl1-dual"]
    base = results / "multistate-20261119/ase-rbl1-dual"
    out.mkdir(exist_ok=True, parents=True)
    calls = api.load_result(archive / "result")
    bundle = calls.prepared.bundle
    data = bundle.prepared()
    cached = np.load(base / "direct-posterior.npz")
    baseline = np.load(base / "ase-region-evidence.npz")
    edges = cached["edges"]
    np.testing.assert_array_equal(cached["barcodes"], calls.barcodes)
    np.testing.assert_array_equal(cached["segments"], calls.segments.segment_id)
    coords = pd.read_csv(
        results / "baseline-gates-20261119/rbl1-dual-calls/genes-by-region.tsv.gz",
        sep="\t",
        usecols=["gene", "gene_start", "gene_end", "chromosome"],
    ).drop_duplicates()
    islands = _gene_islands(coords)
    coords = coords.rename(columns={"gene_start": "start", "gene_end": "end"})
    coords["position"] = (coords.start + coords.end) // 2
    all_markers = np.arange(len(data.grid))
    hosts, _ = locus_hosts(data, all_markers, coords)
    rec = data.alleles
    marker = data.loci.marker[rec.locus]
    host = hosts[rec.locus]
    active = (rec.het > 0) & (rec.h1 + rec.h2 > 0)
    terms = allele_terms(data, calls.model, calls.parameters)
    factors = GeneASEFactors(
        data, calls.model, calls.parameters, all_markers, terms, hosts, 0.03, 32
    )
    alt = np.zeros((len(marker), 32, 2))
    alt[active & (host >= 0)] = factors.alternative
    opts = calls.metadata["depth_options"]
    depths = DepthWorkspace(
        data,
        calls.model,
        DepthOptions(
            outlier_probability=opts["outlier_probability"],
            outlier_log_sd=opts["outlier_log_sd"],
            likelihood_threads=2,
        ),
    ).emissions(calls.parameters)
    phase = np.load(archive / "phase-transitions.npy")
    initial = np.load(archive / "phase-initial.npy")
    positions = (bundle.grid.start + bundle.grid.end) // 2
    coverage = (bundle.h1 + bundle.h2).tocsr()
    keys = [(max(s.h1, s.h2), min(s.h1, s.h2)) for s in calls.model.states]
    cats = [[i for i, k in enumerate(keys) if k == c] for c in dict.fromkeys(keys)]
    prior = calls.model.initial

    def collapse(raw):
        vals = np.stack(
            [
                logsumexp(
                    raw[..., ids] + np.log(prior[ids] / prior[ids].sum()), axis=-1
                )
                for ids in cats
            ],
            axis=-1,
        )
        return vals - vals.max(axis=-1, keepdims=True)

    kept = np.zeros_like(edges)
    records = []
    maximum_error = 0.0
    nfits = 0
    for j in np.flatnonzero(edges.any((1, 2))):
        seg = calls.segments.iloc[j]
        # The archived ASE fit integrates the complete span, including neutral markers.
        a, z = seg.marker_indices[0], seg.marker_indices[-1] + 1
        ix = np.arange(a, z)
        snps = np.flatnonzero(
            (bundle.loci.marker >= a) & (bundle.loci.marker < z) & (bundle.het > 0)
        )
        cells = {
            bundle.loci.marker[v] - a: coverage.indices[
                coverage.indptr[v] : coverage.indptr[v + 1]
            ]
            for v in snps
        }
        units = marker_blocks(
            positions[ix], islands.get(seg.chromosome, ([], [])), cells, gap
        )
        starts = np.r_[0, 1 + np.flatnonzero(np.diff(units))]
        ends = np.r_[starts[1:], len(ix)]
        full = []
        omitted = []
        for b in range(len(calls.barcodes)):
            rows = np.flatnonzero(
                active & (rec.group == b) & (marker >= a) & (marker < z)
            )
            rows = rows[np.argsort(marker[rows], kind="stable")]
            trans = compress_phase(phase[a : z - 1], np.r_[a, marker[rows]] - a)
            full_af, drop_af = omitted_alleles(
                terms[rows],
                alt[rows],
                host[rows],
                trans,
                initial[a],
                units[marker[rows] - a],
                len(starts),
            )
            by_unit = np.add.reduceat(depths[b, a:z], starts, axis=0)
            depth = by_unit.sum(0)
            full.append(collapse(full_af + depth))
            omitted.append(collapse(drop_af + depth - by_unit))
        full = np.asarray(full)
        error = np.max(np.abs(full - baseline["likelihoods"][:, j]))
        np.testing.assert_allclose(error, 0, atol=2e-6)
        maximum_error = max(maximum_error, error)
        drop = np.swapaxes(omitted, 0, 1)
        q = drop - logsumexp(drop, axis=2, keepdims=True)
        pairs = np.stack(np.where(np.triu(edges[j], 1)), axis=1)
        # Maximizing the common-state likelihood overlap minimizes the unpooled
        # different-vs-same Bayes factor under the existing uniform-catalogue guard.
        worst = np.array(
            [np.argmax(logsumexp(q[:, u] + q[:, v], axis=-1)) for u, v in pairs]
        )
        for unit in np.unique(worst):
            _, _, probs, accepted, _ = fit_region(drop[unit], seed=7311 + 10 * j)
            nfits += 1
            for u, v in pairs[worst == unit]:
                kept[j, u, v] = kept[j, v, u] = accepted[u, v]
                records.append(
                    dict(
                        segment=seg.segment_id,
                        first=calls.barcodes[u],
                        second=calls.barcodes[v],
                        removed_first_marker=positions[ix[starts[unit]]],
                        removed_last_marker=positions[ix[ends[unit] - 1]],
                        full_probability=cached["pair_different"][j, u, v],
                        omitted_probability=probs[u, v],
                        survives=accepted[u, v],
                    )
                )
    frame = pd.DataFrame(records)
    frame.to_csv(out / "block-deletion.tsv", sep="\t", index=False)
    groups = (
        pd.read_csv(
            results
            / "rbl1-preferred-region-union-20261116/preferred_barcode_partition.tsv",
            sep="\t",
        )
        .set_index("lineage_barcode")
        .clone.loc[list(calls.barcodes)]
        .to_numpy()
    )
    truth = groups[:, None] != groups

    def report(e):
        g = e.any(0)
        fit = color(g)
        return dict(
            within=int(np.triu(g & ~truth, 1).sum()),
            between=int(np.triu(g & truth, 1).sum()),
            groups=fit["minimum"],
            certified=fit["certified"],
            pair_regions=int(np.triu(e, 1).sum()),
        )

    summary = dict(
        full=report(edges),
        robust=report(kept),
        maximum_reconstruction_error=maximum_error,
        refits=nfits,
        gap=gap,
        seconds=perf_counter() - start,
    )
    write_json(out / "summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--results", type=Path, default=Path("benchmarks/results"))
    p.add_argument("--gap", type=int, default=250)
    args = p.parse_args()
    run(args.results, args.out, args.gap)
