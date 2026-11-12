"""Whole-cell observations and correlated resamples for event assessment."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import block_diag, helmert
from scipy.sparse import csr_matrix

from .discovery_data import DiscoveryData


@dataclass
class EventObservations:
    keys: list
    parts: list
    genes: np.ndarray
    halves: list
    full: tuple
    bootstrap: np.ndarray
    barcodes: tuple
    excluded: tuple
    min_genes: int
    min_alleles: int
    gene_counts: list
    gene_ids: list
    libraries: list

    def design(self, parts):
        gn, halves, full, boots = self.genes, self.halves, self.full, self.bootstrap
        B = len(self.barcodes)
        ys = [[], []]
        bs = [[], []]
        floors = [[], []]
        rows = []
        A = []
        channels = []
        windows = []
        for channel in [0, 1]:
            for part in parts:
                if channel == 0 and (
                    gn[part] < self.min_genes or not np.isfinite(full[0][part]).all()
                ):
                    continue
                ok = (
                    np.ones(B, bool)
                    if channel == 0
                    else (
                        (full[4][part] >= self.min_alleles)
                        & (halves[0][4][part] > 0)
                        & (halves[1][4][part] > 0)
                    )
                )
                if ok.sum() < (2 if channel == 0 else 3):
                    continue
                indices = np.flatnonzero(ok)
                h = helmert(len(indices))
                a = np.zeros((len(indices) - 1, 2 * B))
                a[:, channel * B + indices] = h
                A.append(a)
                channels.extend([channel] * len(h))
                windows.extend([part] * len(h))
                rows.append(
                    (channel, part, h, indices, len(channels) - len(h), len(channels))
                )
                for side in [0, 1]:
                    ys[side].append(h @ halves[side][channel][part, indices])
                    bs[side].append(boots[side, :, channel, part][:, indices] @ h.T)
                    if channel == 0:
                        variance = 1 / (
                            np.log(2) ** 2 * (halves[side][2][part, indices] + 0.5)
                        )
                    else:
                        variance = 1 / (halves[side][3][part, indices] + 0.5) + 1 / (
                            halves[side][4][part, indices]
                            - halves[side][3][part, indices]
                            + 0.5
                        )
                    floors[side].append((h * variance) @ h.T)
        if not A:
            return None
        return dict(
            y=[np.concatenate(v) for v in ys],
            boot=[np.concatenate(v, axis=1) for v in bs],
            floor=[block_diag(*v) for v in floors],
            A=np.concatenate(A),
            channel=np.array(channels),
            window=np.array(windows),
            rows=rows,
        )


def collect_observations(discovery, options, regions):
    data = DiscoveryData(discovery.prepared, options.seed)
    b = data.bundle
    B = len(b.barcodes)
    w = discovery.windows
    # Split every candidate at original discovery-window boundaries, clipping endpoints.
    keys = []
    event_parts = []
    for r in regions.itertuples():
        parts = []
        for t in w[
            (w.chrom == r.chromosome) & (w.start < r.end) & (w.end > r.start)
        ].itertuples():
            k = (t.chrom, max(r.start, t.start), min(r.end, t.end))
            if k not in keys:
                keys.append(k)
            parts.append(keys.index(k))
        event_parts.append(parts)
    # Canonical genomic order keeps window permutation order independent of
    # which candidate first introduced a shared observation bin.
    ordered = sorted(keys)
    lookup = {key: i for i, key in enumerate(ordered)}
    event_parts = [[lookup[keys[i]] for i in parts] for parts in event_parts]
    keys = ordered
    basekeys = [(r.chrom, r.start, r.end) for r in w.itertuples()]
    allkeys = keys + basekeys
    G = np.array(
        [
            (data.chrom == c) & (data.position >= a) & (data.position < z)
            for c, a, z in allkeys
        ]
    )
    gn = G.sum(1)
    counts = csr_matrix(G.astype(float)) @ data.expression
    L = csr_matrix(
        np.array(
            [
                (data.locus_chrom == c)
                & (data.locus_position >= a)
                & (data.locus_position < z)
                for c, a, z in keys
            ],
            float,
        ).reshape(len(keys), len(data.locus_chrom))
    )
    phase = getattr(discovery, "shared_phase", None)
    phase = np.full(len(b.het), np.nan) if phase is None else phase
    het = b.het * np.isfinite(phase)
    phase = np.nan_to_num(phase, nan=0.5)
    ha = L @ b.h1.multiply((het * phase)[:, None]) + L @ b.h2.multiply(
        (het * (1 - phase))[:, None]
    )
    hn = L @ (b.h1 + b.h2).multiply(het[:, None])
    basegood = gn[len(keys) :] >= options.min_genes
    K = len(keys)

    def observations(weights):
        pool = csr_matrix(
            (weights, (np.arange(len(weights)), b.membership)), shape=(len(weights), B)
        )
        count = (counts @ pool).toarray()
        lib = np.asarray(b.libraries @ pool).ravel()
        common = count.sum(1) / lib.sum()
        e = np.log2((count + 0.5) / (common[:, None] * lib[None, :] + 0.5))
        # Sample-wide relative baseline, recomputed in every cell resample; no external reference.
        if basegood.any():
            e -= np.median(e[K:][basegood], axis=0)
        else:
            e[:] = np.nan
        a = (ha @ pool).toarray()
        n = (hn @ pool).toarray()
        h = np.log((a + 0.5) / (n - a + 0.5))
        return e[:K], h, count[:K], a, n

    pooled = [data.pool(data.weights(h)) for h in data.halves]
    gene_counts = [[v[0][mask] for mask in G[:K]] for v in pooled]
    gene_ids = [data.gene_ids[mask] for mask in G[:K]]
    libraries = [v[1] for v in pooled]
    halves = [observations(data.weights(h)) for h in data.halves]
    full = observations(data.weights(data.members))
    rng = np.random.default_rng(options.seed + 43012)
    boots = []
    for side in [0, 1]:
        draw = []
        for _ in range(options.bootstraps):
            v = observations(data.weights(data.halves[side], rng=rng))
            draw.append(np.stack(v[:2]))
        boots.append(np.asarray(draw))
    boots = np.asarray(boots)
    return EventObservations(
        keys,
        event_parts,
        gn[:K],
        halves,
        full,
        boots,
        tuple(b.barcodes),
        data.excluded,
        options.min_genes,
        options.min_alleles,
        gene_counts,
        gene_ids,
        libraries,
    )
