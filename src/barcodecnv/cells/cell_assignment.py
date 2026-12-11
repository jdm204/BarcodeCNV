"""Conditional assignment to a frozen clone partition, with explicit abstention.

These are empirical regional classifiers, not de novo CN or clone callers.
Scores and normalized score weights are not calibrated posterior probabilities.
"""

import hashlib
import json
import warnings
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import betaln, gammaln, softmax, xlogy

from ..core.genome import DEFAULT_GENOME, canonical_genome_build
from ..core.genome import normalize_chromosome as chromosome
from ..io.fs import publish_staged_file
from ..io.fs import readonly_array as _array
from ..io.prepared_io import publish, verify
from ..io.stage_codec import Decoder, Encoder
from ..prep.preprocessing_io import variant_key
from .cell_evidence import PreparedCellEvidence

_OOD_EXPRESSION_METRICS = (
    "expression_deviance",
    "expression_chi2",
    "expression_max_chrom_z",
)
_OOD_ALLELE_METRICS = ("allele_deviance",)
_OOD_METRICS = _OOD_EXPRESSION_METRICS + _OOD_ALLELE_METRICS
_OOD_MODES = ("auto", "expression_fit", "chrom_fit", "allele_fit", "none")
_MIN_OOD_ALLELE_READS = 5


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


@dataclass(frozen=True)
class CellAssignmentOptions:
    """Classifier, evidence channel and training-only clone-prior choices.

    Uses barcode-balanced ridge multinomial logistic regression
    (``method="logistic"``) and defaults to ``channel="auto"`` (``"joint"``
    when source alleles and shared phase are available, otherwise
    ``"expression"``). Acceptance is controlled separately by ``predict()``'s
    decision and held-out calibration.
    """

    method: str = "logistic"
    channel: str = "auto"
    pooling: str = "barcode"
    prior: str = "uniform"
    discriminant_l2: float = 0.01
    min_genes: int = 3
    min_source_alleles: int = 10
    phase_confidence: float = 0.9
    min_het: float = 0.9

    def __post_init__(self):
        for name, choices in (
            ("method", ("logistic",)),
            ("channel", ("auto", "expression", "allele", "joint")),
            ("pooling", ("barcode", "cell")),
            ("prior", ("uniform", "cell_frequency")),
        ):
            if getattr(self, name) not in choices:
                raise ValueError(f"{name} must be one of {choices}")
        for name in ("min_genes", "min_source_alleles"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not 0.5 < self.phase_confidence <= 1 or not 0 <= self.min_het <= 1:
            raise ValueError("invalid phase_confidence or min_het")
        if not np.isfinite(self.discriminant_l2) or self.discriminant_l2 <= 0:
            raise ValueError("discriminant_l2 must be finite and positive")


@dataclass(frozen=True)
class CellAssignmentObservations:
    """Small cell-by-region matrices projected onto a particular frozen schema."""

    schema_id: str
    cell_ids: tuple[str, ...]
    libraries: np.ndarray
    expression: np.ndarray
    haplotype: np.ndarray
    allele_total: np.ndarray
    expression_available: np.ndarray
    allele_available: np.ndarray

    def __post_init__(self):
        object.__setattr__(self, "cell_ids", tuple(self.cell_ids))
        if len(set(self.cell_ids)) != len(self.cell_ids):
            raise ValueError("duplicate cell IDs")
        shape = np.shape(self.expression)
        if len(shape) != 2 or shape[0] != len(self.cell_ids):
            raise ValueError("observation cell axes disagree")
        for name in ("libraries", "expression", "haplotype", "allele_total"):
            value = _array(getattr(self, name), float)
            expected = (shape[0],) if name == "libraries" else shape
            if (
                value.shape != expected
                or not np.isfinite(value).all()
                or (value < 0).any()
                or (name != "libraries" and np.any(value != np.floor(value)))
            ):
                raise ValueError(f"invalid {name} observations")
            object.__setattr__(self, name, value)
        if np.any(self.haplotype > self.allele_total):
            raise ValueError("haplotype counts exceed total")
        for name in ("expression_available", "allele_available"):
            value = _array(getattr(self, name), bool)
            if value.shape != (shape[1],):
                raise ValueError("availability axis disagrees")
            object.__setattr__(self, name, value)

    def subset(self, cells):
        index = _cell_index(self.cell_ids, cells)
        return CellAssignmentObservations(
            self.schema_id,
            tuple(self.cell_ids[i] for i in index),
            self.libraries[index],
            self.expression[index],
            self.haplotype[index],
            self.allele_total[index],
            self.expression_available,
            self.allele_available,
        )


def _cell_index(axis, cells):
    if cells is None:
        return np.arange(len(axis))
    cells = tuple(cells)
    lookup = {c: i for i, c in enumerate(axis)}
    if not cells or len(set(cells)) != len(cells) or set(cells) - lookup.keys():
        raise ValueError("cells must be unique, nonempty and present in the evidence")
    return np.array([lookup[c] for c in cells], dtype=int)


def _aggregate(matrix, rows, bins, n_bins):
    if not len(rows):
        return np.zeros((matrix.shape[1], n_bins))
    # Multiply directly with a small (n_bins x n_genes) CSR projection so callers
    # never convert a full (genes x cells) CSC matrix to CSR before row subsetting.
    mapping = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float64), (bins, rows)),
        shape=(n_bins, matrix.shape[0]),
    )
    return (mapping @ matrix).toarray().T


def _orient_and_aggregate_alleles(alt, ref, orientation, bins, n_bins):
    flip = np.asarray(orientation, dtype=bool)[:, None]
    h = alt.multiply(flip) + ref.multiply(~flip)
    rows = np.arange(alt.shape[0])
    return (
        _aggregate(h.tocsr(), rows, bins, n_bins),
        _aggregate(alt + ref, rows, bins, n_bins),
    )


def _log_cpm(y, libraries):
    denom = np.where(libraries[:, None] > 0, libraries[:, None], 1.0)
    return np.log1p(1e4 * y / denom)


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


def _eval_ood_gates(gof, acount, ood_thresholds, n_cells):
    """Evaluate expression and allele OOD gates; return ``(expr_fail, allele_fail)``."""
    ood_expr_fail = np.zeros(n_cells, bool)
    for metric in _OOD_EXPRESSION_METRICS:
        if metric in ood_thresholds:
            vals = np.asarray(gof[metric], dtype=float)
            ood_expr_fail |= np.isfinite(vals) & (vals > ood_thresholds[metric])
    ood_allele_fail = np.zeros(n_cells, bool)
    if "allele_deviance" in ood_thresholds:
        avals = np.asarray(gof["allele_deviance"], dtype=float)
        ood_allele_fail |= (
            (acount >= _MIN_OOD_ALLELE_READS)
            & np.isfinite(avals)
            & (avals > ood_thresholds["allele_deviance"])
        )
    return ood_expr_fail, ood_allele_fail


def _selective_reasons(
    informative,
    preference,
    calibration,
    complete,
    ood_expr_fail,
    ood_allele_fail,
    accepted,
):
    """Assign mutually exclusive diagnostic reason strings for selective decisions."""
    n = len(preference)
    return np.select(
        [
            ~informative,
            preference == 0,
            np.full(n, calibration is None, dtype=bool),
            np.full(n, not complete, dtype=bool),
            ood_expr_fail & ood_allele_fail,
            ood_expr_fail,
            ood_allele_fail,
            accepted,
        ],
        [
            "no_informative_observations",
            "tied",
            "uncalibrated",
            "incomplete_features",
            "ood_joint",
            "ood_expression",
            "ood_allele",
            "accepted",
        ],
        default="below_threshold",
    )


@dataclass(frozen=True)
class CellAssignmentSchema:
    """Selected intervals, genes and source-oriented variant identities."""

    regions: tuple
    genes: tuple[str, ...]
    gene_bins: tuple[int, ...]
    variants: tuple
    variant_bins: tuple[int, ...]
    haplotype_is_alt: tuple[bool, ...]
    source_partition: tuple
    genome: str = DEFAULT_GENOME
    paralog_clusters: tuple[tuple[str, tuple[str, ...]], ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "genome", canonical_genome_build(self.genome))
        if self.paralog_clusters:
            normalized = tuple(
                (str(rep), tuple(str(m) for m in members))
                for rep, members in self.paralog_clusters
            )
            object.__setattr__(self, "paralog_clusters", normalized)

    @property
    def identity(self):
        return _digest(asdict(self))

    def _match_allele_catalogue(self, measured):
        count = len(self.regions)
        # Reject duplicate identities rather than selecting an arbitrary row.
        lookup, duplicates = {}, set()
        wanted = set(self.variants)
        for i, record in enumerate(measured.records):
            key = variant_key(record)
            if key in wanted:
                if key in lookup:
                    duplicates.add(key)
                lookup[key] = i
        for key in duplicates:
            del lookup[key]
        present = np.array([k in lookup for k in self.variants], bool)
        bins = np.array(self.variant_bins, int)
        allele_available = np.bincount(bins[~present], minlength=count) == 0
        allele_available &= np.bincount(bins, minlength=count) > 0
        return lookup, present, allele_available

    def allele_catalogue_availability(self, evidence) -> np.ndarray:
        """Return per-bin allele catalogue compatibility without inspecting cell reads."""
        if isinstance(evidence, CellAssignmentObservations):
            if evidence.schema_id != self.identity:
                raise ValueError("observation schema does not match the model")
            return np.asarray(evidence.allele_available, dtype=bool)
        if not isinstance(evidence, PreparedCellEvidence):
            raise TypeError("assignment targets must be PreparedCellEvidence")
        if evidence.measured_alleles is None or not self.variants:
            return np.zeros(len(self.regions), bool)
        _, _, allele_available = self._match_allele_catalogue(evidence.measured_alleles)
        return allele_available

    def project(self, evidence, *, cells=None, include_alleles=True):
        if not isinstance(evidence, PreparedCellEvidence):
            raise TypeError("assignment targets must be PreparedCellEvidence")
        if evidence.genome != self.genome:
            raise ValueError("source and target genome disagree")
        ci = _cell_index(evidence.cell_ids, cells)
        e = evidence.expression
        count = len(self.regions)
        lookup = {g: i for i, g in enumerate(e.genes)}
        cluster_members = {rep: members for rep, members in self.paralog_clusters}
        paralog_prov = (
            evidence.provenance.get("paralogs")
            if isinstance(evidence.provenance, Mapping)
            else None
        )
        explicit_collapsed = e.metadata.get("paralogs_collapsed")
        if explicit_collapsed is None and isinstance(paralog_prov, Mapping):
            if "counts_collapsed" in paralog_prov:
                explicit_collapsed = paralog_prov["counts_collapsed"]
            elif "applied" in paralog_prov:
                explicit_collapsed = paralog_prov["applied"]
        already_collapsed = (
            bool(explicit_collapsed) if explicit_collapsed is not None else False
        )
        incompatible: set[str] = set()
        if already_collapsed:
            target_clusters = e.metadata.get("paralog_clusters")
            if target_clusters is None and isinstance(paralog_prov, Mapping):
                target_clusters = paralog_prov.get("clusters")
            if isinstance(target_clusters, Mapping):
                target_map = {
                    str(rep): frozenset(str(m) for m in members)
                    for rep, members in target_clusters.items()
                }
                member_to_target_rep = {
                    m: rep for rep, ms in target_map.items() for m in ms
                }
                active_clusters = {}
                for rep, members in cluster_members.items():
                    if rep in target_map and target_map[rep] == frozenset(members):
                        continue
                    if not any(m in member_to_target_rep for m in members):
                        active_clusters[rep] = members
                    else:
                        incompatible.add(rep)
            else:
                active_clusters = {}
        else:
            active_clusters = cluster_members
            if self.paralog_clusters and explicit_collapsed is None:
                collapsed_siblings = {
                    m
                    for rep, members in self.paralog_clusters
                    for m in members
                    if m != rep
                }
                if collapsed_siblings:
                    present_siblings = sum(1 for m in collapsed_siblings if m in lookup)
                    missing_nearly_all = (
                        (present_siblings / len(collapsed_siblings)) < 0.05
                        if len(collapsed_siblings) >= 20
                        else present_siblings == 0
                    )
                    reps_present = any(
                        rep in lookup for rep, _ in self.paralog_clusters
                    )
                    if missing_nearly_all and reps_present:
                        warnings.warn(
                            "CellAssignmentSchema.project(): source schema has "
                            f"collapsed paralog clusters ({len(self.paralog_clusters)}), "
                            f"but {len(collapsed_siblings) - present_siblings}/"
                            f"{len(collapsed_siblings)} collapsed sibling genes are "
                            "absent from target expression and no paralog-collapse "
                            "metadata was provided; affected bins will be marked "
                            "unavailable. If target counts are already "
                            "paralog-collapsed, construct target evidence via "
                            "PreparedCellEvidence.from_prepared(...) or set "
                            "expression.metadata['paralogs_collapsed'] = True.",
                            UserWarning,
                            stacklevel=2,
                        )
        present = np.array(
            [
                (g not in incompatible)
                and all(m in lookup for m in active_clusters.get(g, (g,)))
                for g in self.genes
            ],
            bool,
        )
        bins = np.array(self.gene_bins, int)
        available = np.bincount(bins[~present], minlength=count) == 0
        available &= np.bincount(bins, minlength=count) > 0
        row_list: list[int] = []
        bin_list: list[int] = []
        seen_pairs: set[tuple[int, int]] = set()
        for g, b_idx in zip(self.genes, self.gene_bins):
            if g in incompatible or g not in lookup:
                continue
            members = active_clusters.get(g, (g,))
            for m in members:
                row_i = lookup.get(m)
                if row_i is not None:
                    pair = (row_i, int(b_idx))
                    if pair not in seen_pairs:
                        seen_pairs.add(pair)
                        row_list.append(row_i)
                        bin_list.append(int(b_idx))
        rows = np.array(row_list, int)
        row_bins = np.array(bin_list, int)
        expr_sub = e.counts if cells is None else e.counts[:, ci]
        y = _aggregate(expr_sub, rows, row_bins, count)
        a = np.zeros_like(y)
        n = np.zeros_like(y)
        allele_available = np.zeros(count, bool)
        measured = evidence.measured_alleles
        if include_alleles and measured is not None and self.variants:
            lookup, present, allele_available = self._match_allele_catalogue(measured)
            bins = np.array(self.variant_bins, int)
            rows = np.array([lookup[k] for k in self.variants if k in lookup], int)
            a, n = _orient_and_aggregate_alleles(
                measured.alt[rows][:, ci].tocsr(),
                measured.ref[rows][:, ci].tocsr(),
                np.array(self.haplotype_is_alt)[present],
                bins[present],
                count,
            )
        return CellAssignmentObservations(
            self.identity,
            tuple(e.cells[i] for i in ci),
            e.libraries[ci],
            y,
            a,
            n,
            available,
            allele_available,
        )


@dataclass(frozen=True)
class CellAssignmentDesign:
    schema: CellAssignmentSchema
    observations: CellAssignmentObservations
    groups: np.ndarray
    barcodes: tuple[str, ...]
    options: CellAssignmentOptions

    def _resolve_options(self, options):
        options = options or self.options
        if options.channel == "auto":
            options = replace(options, channel=self.options.channel)
        return options

    def fit(self, *, training_cells=None, options=None):
        """Fit only named reference cells; every established clone must remain."""
        options = self._resolve_options(options)
        if options.channel != "expression" and not self.schema.variants:
            raise ValueError(
                "expression-only design has no allele features; prepare a new design"
            )
        # Feature thresholds belong to the design; channel/pooling/prior/L2 may vary.
        for name in ("min_genes", "min_source_alleles", "phase_confidence", "min_het"):
            if getattr(options, name) != getattr(self.options, name):
                raise ValueError(
                    "feature options changed; prepare a new assignment design"
                )
        index = _cell_index(self.observations.cell_ids, training_cells)
        index = index[self.groups[index] > 0]
        clones = tuple(sorted(set(map(int, self.groups)) - {0}))
        if len(clones) < 2:
            raise ValueError("assignment needs at least two established clones")
        if set(self.groups[index]) != set(clones):
            raise ValueError("training cells must represent every established clone")
        obs = self.observations.subset([self.observations.cell_ids[i] for i in index])
        labels = self.groups[index]
        barcodes = np.asarray(self.barcodes)[index]
        if np.any(obs.libraries <= 0):
            raise ValueError("training cells need positive library sizes")
        return _fit(self.schema, obs, labels, barcodes, clones, options)

    def out_of_fold_predictions(self, *, options=None, n_folds=10, seed=0):
        """Generate barcode-held-out out-of-fold predictions for calibration.

        Clones represented by a single barcode stay in training in every fold and
        do not contribute held-out predictions. Pass ``n_folds=None`` for exact
        leave-one-barcode-out cross-validation across all multi-barcode clones.
        """
        if n_folds is not None and (
            isinstance(n_folds, bool) or not isinstance(n_folds, int) or n_folds < 2
        ):
            raise ValueError("n_folds must be None or an integer >= 2")
        options = self._resolve_options(options)
        groups = np.asarray(self.groups, dtype=int)
        labelled_pos = np.flatnonzero(groups > 0)
        clones = tuple(sorted(set(map(int, groups[labelled_pos]))))
        if len(clones) < 2:
            raise ValueError("assignment needs at least two established clones")

        barcodes_arr = np.asarray(self.barcodes, dtype=object)
        fold_bcs: dict[int, set[str]] = {}
        if n_folds is None:
            fold_idx = 0
            for clone in clones:
                c_bcs = sorted(set(barcodes_arr[groups == clone]))
                if len(c_bcs) < 2:
                    continue
                for bc in c_bcs:
                    fold_bcs.setdefault(fold_idx, set()).add(bc)
                    fold_idx += 1
        else:
            rng = np.random.default_rng(seed)
            for clone in clones:
                c_bcs = sorted(set(barcodes_arr[groups == clone]))
                if len(c_bcs) < 2:
                    continue
                rng.shuffle(c_bcs)
                k_eff = min(n_folds, len(c_bcs))
                for idx, bc in enumerate(c_bcs):
                    fold_bcs.setdefault(idx % k_eff, set()).add(bc)

        if not fold_bcs:
            raise ValueError(
                "barcode-held-out calibration needs at least one clone with multiple barcodes"
            )

        cell_ids = self.observations.cell_ids
        parts = []
        for f_idx in sorted(fold_bcs):
            val_set = fold_bcs[f_idx]
            val_mask = (groups > 0) & np.isin(barcodes_arr, list(val_set))
            train_mask = (groups > 0) & (~val_mask)
            val_pos = np.flatnonzero(val_mask)
            if len(val_pos) == 0:
                continue
            train_cells = [cell_ids[i] for i in np.flatnonzero(train_mask)]
            val_cells = [cell_ids[i] for i in val_pos]
            fold_model = self.fit(training_cells=train_cells, options=options)
            fold_scores = fold_model.predict(
                self.observations.subset(val_cells), decision="maximum_score"
            ).table()
            fold_scores["true_group"] = groups[val_pos]
            fold_scores["barcode"] = [self.barcodes[i] for i in val_pos]
            parts.append(fold_scores)
        return pd.concat(parts, ignore_index=True)

    def calibrate(
        self,
        *,
        options=None,
        max_error=0.05,
        min_cells=20,
        min_barcodes=2,
        ood_mode="auto",
        ood_quantile=0.95,
        n_folds=10,
        seed=0,
    ):
        """Calibrate selective margin and OOD thresholds via barcode-level CV."""
        options = self._resolve_options(options)
        oof = self.out_of_fold_predictions(options=options, n_folds=n_folds, seed=seed)
        model = self.fit(options=options)
        return calibrate_cell_assignment(
            model,
            oof,
            max_error=max_error,
            min_cells=min_cells,
            min_barcodes=min_barcodes,
            ood_mode=ood_mode,
            ood_quantile=ood_quantile,
        )


def prepare_cell_assignment(grouping, *, options=None):
    """Freeze the selected segments, subdivided at 5 Mb bins.

    Segments/phase are conditioned on the source boundary fit, even in subsequent
    held-out classification. This is not independent validation of boundary calls.
    """
    from ..grouping.grouping_result import CloneGroupingResult

    if not isinstance(grouping, CloneGroupingResult):
        raise TypeError("cell assignment requires a CloneGroupingResult")
    if grouping.calls.metadata.get("clone_borrowing"):
        raise ValueError("cell assignment requires unborrowed source evidence")
    options = options or CellAssignmentOptions()
    calls = grouping.calls
    p = calls._require_prepared("prepare_cell_assignment")
    b = p.bundle
    phase_probs = getattr(calls, "shared_phase", None)
    if phase_probs is None and getattr(calls, "phase_paths", None) is not None:
        phase_probs = calls.phase_paths.probabilities
    have_alleles = (
        getattr(p, "measured_alleles", None) is not None
        and getattr(p, "allele_derivation", None) is not None
        and phase_probs is not None
    )
    if options.channel in ("allele", "joint") and not have_alleles:
        raise ValueError(
            "allele assignment requires source raw variant identities and phase"
        )
    region_filter = grouping.metadata.get("region_filter", "supported")
    selected_mask = calls.region_mask(region_filter=region_filter)
    active_segments = [
        s
        for s in calls.segments.itertuples()
        if selected_mask[list(s.marker_indices)].any()
    ]
    intervals = []
    for s in active_segments:
        chrom = chromosome(s.chromosome)
        a, z = int(s.start), int(s.end)
        cuts = sorted(
            {
                a,
                z,
                *range(((a // 5_000_000) + 1) * 5_000_000, z, 5_000_000),
            }
        )
        intervals.extend((chrom, lo, hi) for lo, hi in zip(cuts[:-1], cuts[1:]))
    if not intervals:
        raise ValueError("cell assignment requires selected regions")

    # Each gene/locus enters at most one feature; nested events cannot double count.
    def assign(chroms, positions):
        result = np.full(len(positions), -1, int)
        chroms = np.array([chromosome(x) for x in chroms])
        for j, (chrom, start, end) in enumerate(intervals):
            result[(chroms == chrom) & (positions >= start) & (positions < end)] = j
        return result

    grid_chrom = np.asarray(b.grid.chrom)
    # Point grids carry gene midpoints; legacy interval grids use their midpoint.
    gene_bins = assign(
        grid_chrom[b.gene_markers],
        ((b.grid.start.astype(float) + b.grid.end) / 2)[b.gene_markers] - 1,
    )
    genes = tuple(g for g, j in zip(b.gene_ids, gene_bins) if j >= 0)
    variants, variant_bins, orientations = (), (), ()
    source_rows = np.array([], int)
    if have_alleles:
        from ..core.genome import is_chrx_nonpar_position
        from ..prep.paralogs import paralog_snp_mask_spans, positions_in_paralog_mask

        locus_chroms = grid_chrom[b.loci.marker]
        locus_pos = b.loci.position
        locus_bins = assign(locus_chroms, locus_pos - 1)
        phase = np.asarray(phase_probs, dtype=float)
        keep = (locus_bins >= 0) & (b.het >= options.min_het)
        keep &= (phase >= options.phase_confidence) | (
            phase <= 1 - options.phase_confidence
        )
        # Apply the same sex-chromosome allele eligibility policy as calling:
        # non-PAR chrX (XCI/haploid) and chrY SNPs are excluded even when min_het=0.
        if np.any(keep):
            sex_excluded = np.array(
                [
                    chromosome(str(c)) == "chrY"
                    or is_chrx_nonpar_position(str(c), float(pos), genome=p.genome)
                    for c, pos in zip(locus_chroms, locus_pos)
                ],
                dtype=bool,
            )
            keep &= ~sex_excluded
        snp_mask_spans = paralog_snp_mask_spans(p, require_persisted_when_masked=True)
        if snp_mask_spans and np.any(keep):
            masked_loci = positions_in_paralog_mask(
                locus_chroms, locus_pos, snp_mask_spans
            )
            keep &= ~masked_loci
        source_rows = p.allele_derivation.source_rows[keep]
        variants = tuple(
            variant_key(p.measured_alleles.records[i]) for i in source_rows
        )
        if len(set(variants)) != len(variants):
            raise ValueError("source variant identities are not unique")
        variant_bins = tuple(map(int, locus_bins[keep]))
        # shared_phase is P(corrected H1 is source H1).
        orientations = tuple(
            map(bool, p.allele_derivation.h1_is_alt[keep] ^ (phase[keep] < 0.5))
        )
    par_prov = p.paralog_provenance
    paralog_clusters: tuple[tuple[str, tuple[str, ...]], ...] = ()
    if par_prov is not None and par_prov.has_clusters:
        gene_set = set(genes)
        raw_clusters = par_prov.clusters
        paralog_clusters = tuple(
            (str(rep), tuple(str(m) for m in members))
            for rep, members in sorted(raw_clusters.items())
            if str(rep) in gene_set
        )
    schema = CellAssignmentSchema(
        tuple(intervals),
        genes,
        tuple(map(int, gene_bins[gene_bins >= 0])),
        variants,
        variant_bins,
        orientations,
        tuple(zip(b.barcodes, map(int, grouping.groups))),
        p.genome,
        paralog_clusters,
    )
    y = _aggregate(
        b.expression,
        np.flatnonzero(gene_bins >= 0),
        gene_bins[gene_bins >= 0],
        len(intervals),
    )
    a, n = np.zeros_like(y), np.zeros_like(y)
    if len(source_rows):
        a, n = _orient_and_aggregate_alleles(
            p.measured_alleles.alt[source_rows].tocsr(),
            p.measured_alleles.ref[source_rows].tocsr(),
            orientations,
            variant_bins,
            len(intervals),
        )
    obs = CellAssignmentObservations(
        schema.identity,
        b.cell_ids,
        b.libraries,
        y,
        a,
        n,
        np.bincount(schema.gene_bins, minlength=len(intervals)) >= options.min_genes,
        np.bincount(variant_bins, minlength=len(intervals)) > 0,
    )
    resolved_channel = (
        ("joint" if (have_alleles and len(variants) > 0) else "expression")
        if options.channel == "auto"
        else options.channel
    )
    resolved_options = (
        replace(options, channel=resolved_channel)
        if resolved_channel != options.channel
        else options
    )
    return CellAssignmentDesign(
        schema,
        obs,
        _array(grouping.groups[b.membership], int),
        tuple(b.barcode_labels),
        resolved_options,
    )


def _fit(schema, obs, labels, barcodes, clones, options):
    from .cell_discriminant import fit as fit_discriminant

    y, a, n = obs.expression, obs.haplotype, obs.allele_total
    n_bins = y.shape[1]
    rates, fractions, support, sizes = [], [], [], []
    clone_to_idx = {int(c): ci for ci, c in enumerate(clones)}
    ci = np.array([clone_to_idx[int(g)] for g in labels], dtype=np.int64)
    if options.pooling == "barcode":
        # Group cells by (clone_idx, barcode) in O(N log N) without allocating B full-length masks.
        _, bc_codes = np.unique(barcodes, return_inverse=True)
        n_bc = int(bc_codes.max()) + 1 if len(bc_codes) else 1
        unit_keys = ci * n_bc + bc_codes
        uniq_units, unit_inv, unit_counts = np.unique(
            unit_keys, return_inverse=True, return_counts=True
        )
        n_units = len(uniq_units)
        unit_clone = uniq_units // n_bc
        u_y = np.zeros((n_units, n_bins), dtype=np.float64)
        u_a = np.zeros((n_units, n_bins), dtype=np.float64)
        u_n = np.zeros((n_units, n_bins), dtype=np.float64)
        u_lib = np.bincount(unit_inv, weights=obs.libraries, minlength=n_units)
        np.add.at(u_y, unit_inv, y)
        np.add.at(u_a, unit_inv, a)
        np.add.at(u_n, unit_inv, n)
        u_rates = (u_y + 0.5) / (u_lib[:, None] + 1.0)
        u_fracs = (u_a + 0.5) / (u_n + 1.0)
        for idx_c in range(len(clones)):
            sel = unit_clone == idx_c
            rates.append(u_rates[sel].mean(axis=0))
            fractions.append(u_fracs[sel].mean(axis=0))
            support.append(u_n[sel].sum(axis=0))
            sizes.append(int(unit_counts[sel].sum()))
    else:
        for idx_c in range(len(clones)):
            mask = ci == idx_c
            rates.append((y[mask].sum(0) + 0.5) / (obs.libraries[mask].sum() + 1))
            fractions.append((a[mask].sum(0) + 0.5) / (n[mask].sum(0) + 1))
            support.append(n[mask].sum(0))
            sizes.append(int(mask.sum()))
    rate, fraction, support = map(np.asarray, (rates, fractions, support))
    mu = rate[ci] * obs.libraries[:, None]
    # NB and Beta-Binomial dispersion estimates feed _goodness_of_fit() OOD diagnostics.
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
    phi = phi[None, :] * (1 + 1 / np.array(sizes)[:, None])
    rho = rho[None, :] + (1 - rho[None, :]) / (support + 1)
    rho = np.clip(rho, 1e-4, 0.99)
    expression_use = (
        obs.expression_available & (y.sum(0) > 0) & (np.ptp(rate, axis=0) > 1e-10)
    )
    allele_use = (
        obs.allele_available
        & (support.min(0) >= options.min_source_alleles)
        & (np.ptp(fraction, axis=0) > 1e-6)
    )
    parameters = dict(
        rate=rate,
        fraction=fraction,
        phi=phi,
        rho=rho,
        expression_use=expression_use,
        allele_use=allele_use,
        source_alleles=support,
        source_cells=np.array(sizes),
        clone_prior=np.array(sizes) / np.sum(sizes)
        if options.prior == "cell_frequency"
        else np.full(len(clones), 1 / len(clones)),
    )
    parameters.update(
        fit_discriminant(obs, labels, barcodes, clones, options, parameters)
    )
    return CellAssignmentModel(
        schema,
        options,
        clones,
        obs.cell_ids,
        parameters,
        dict(
            training_groups=tuple(map(int, labels)),
            training_barcodes=tuple(barcodes),
            scope="conditional on fixed source partition, selected regions and phase",
        ),
    )


def _goodness_of_fit(schema, obs, parameters, top_indices, eu, au):
    """Per-cell library-size-invariant NB and Beta-Binomial fit diagnostics under top clone."""
    n_cells = len(obs.cell_ids)
    expr_dev = np.full(n_cells, np.nan, dtype=float)
    expr_chi2 = np.full(n_cells, np.nan, dtype=float)
    expr_max_chr_z = np.full(n_cells, np.nan, dtype=float)
    allele_dev = np.full(n_cells, np.nan, dtype=float)

    valid_expr = obs.libraries > 0
    if eu.any() and valid_expr.any():
        vi = np.flatnonzero(valid_expr)
        y = obs.expression[vi][:, eu]
        libs = obs.libraries[vi]
        ci = top_indices[vi]
        mu = parameters["rate"][ci][:, eu] * libs[:, None]
        phi = parameters["phi"][ci][:, eu]
        size = 1.0 / phi
        ll = _nb_logpmf(y, mu, size)
        ll_sat = _nb_logpmf(y, y, size)
        expr_dev[vi] = np.mean(2.0 * np.maximum(ll_sat - ll, 0.0), axis=1)
        var = np.maximum(mu + phi * (mu**2), 1e-8)
        z2 = ((y - mu) ** 2) / var
        expr_chi2[vi] = np.mean(np.minimum(z2, 25.0), axis=1)

        region_chroms = np.array(
            [chromosome(str(r[0])) for r in schema.regions], dtype=object
        )[eu]
        chrom_z = []
        for chrom in sorted(set(region_chroms)):
            cidx = np.flatnonzero(region_chroms == chrom)
            num_c = (y[:, cidx] - mu[:, cidx]).sum(axis=1)
            var_c = np.maximum(var[:, cidx].sum(axis=1), 1e-8)
            chrom_z.append(np.abs(num_c) / np.sqrt(var_c))
        if chrom_z:
            expr_max_chr_z[vi] = np.max(np.column_stack(chrom_z), axis=1)

    if au.any():
        a = obs.haplotype[:, au]
        n = obs.allele_total[:, au]
        has_reads = n > 0
        obs_bins = has_reads.sum(axis=1)
        valid_al = obs_bins > 0
        if valid_al.any():
            vi = np.flatnonzero(valid_al)
            a_v, n_v = a[vi], n[vi]
            hr_v = has_reads[vi]
            ci = top_indices[vi]
            prob = parameters["fraction"][ci][:, au]
            rho = parameters["rho"][ci][:, au]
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


@dataclass(frozen=True)
class CellAssignmentCalibration:
    """Per-preferred-clone empirical margin thresholds and optional OOD fit gates."""

    signature: str
    thresholds: dict[int, float]
    metadata: dict = field(default_factory=dict)
    ood_thresholds: dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        if any(
            isinstance(k, bool)
            or not isinstance(k, (int, np.integer))
            or k <= 0
            or not np.isfinite(v)
            or v < 0
            for k, v in self.thresholds.items()
        ):
            raise ValueError("calibration thresholds must be finite and nonnegative")
        if any(
            not isinstance(k, str)
            or k not in _OOD_METRICS
            or isinstance(v, bool)
            or not np.isfinite(v)
            or v < 0
            for k, v in self.ood_thresholds.items()
        ):
            raise ValueError(
                "ood_thresholds must map valid metrics to finite nonnegative floats"
            )
        object.__setattr__(self, "thresholds", dict(self.thresholds))
        object.__setattr__(self, "metadata", deepcopy(self.metadata))
        object.__setattr__(
            self,
            "ood_thresholds",
            {k: float(v) for k, v in self.ood_thresholds.items()},
        )


@dataclass(frozen=True)
class CellAssignmentModel:
    schema: CellAssignmentSchema
    options: CellAssignmentOptions
    clones: tuple[int, ...]
    training_cells: tuple[str, ...]
    parameters: dict
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(
            self, "parameters", {k: _array(v) for k, v in self.parameters.items()}
        )
        object.__setattr__(self, "metadata", deepcopy(self.metadata))

    @property
    def signature(self):
        """Calibration compatibility, shared across training folds."""
        options = asdict(self.options)
        # Preserve compatibility with the initial uniform-prior snapshots.
        if options["prior"] == "uniform":
            options.pop("prior")
        return _digest(
            dict(
                schema=self.schema.identity,
                options=options,
                clones=self.clones,
            )
        )

    def project(self, evidence, *, cells=None):
        return self.schema.project(
            evidence,
            cells=cells,
            include_alleles=(self.options.channel != "expression"),
        )

    @property
    def clone_prior(self):
        return _array(
            self.parameters.get(
                "clone_prior", np.full(len(self.clones), 1 / len(self.clones))
            )
        )

    def predict(
        self, evidence, *, cells=None, calibration=None, decision="selective", out=None
    ):
        """Score cells; maximum_score returns all choices without an acceptance gate.

        Prior-only and tied choices are returned with explicit diagnostic reasons.
        """
        if decision not in ("selective", "maximum_score"):
            raise ValueError("decision must be selective or maximum_score")
        if decision == "maximum_score" and calibration is not None:
            raise ValueError("maximum_score does not use a calibration policy")
        obs = (
            evidence
            if isinstance(evidence, CellAssignmentObservations)
            else self.project(evidence, cells=cells)
        )
        if isinstance(evidence, CellAssignmentObservations) and cells is not None:
            obs = obs.subset(cells)
        if obs.schema_id != self.schema.identity:
            raise ValueError("observation schema does not match the model")
        if set(obs.cell_ids).intersection(self.training_cells):
            raise ValueError("prediction cells overlap model training cells")
        if calibration is not None and calibration.signature != self.signature:
            raise ValueError(
                "calibration belongs to a different assignment design/options"
            )
        if calibration is not None and set(calibration.thresholds) - set(self.clones):
            raise ValueError("calibration thresholds contain unknown clone IDs")
        from .cell_discriminant import score

        p = self.parameters
        eu = p["expression_use"] & obs.expression_available
        au = p["allele_use"] & obs.allele_available
        expression, allele = score(obs, p)
        channel = self.options.channel
        ecount = obs.expression[:, eu].sum(1)
        acount = obs.allele_total[:, au].sum(1)
        informative = (
            (ecount > 0) & (obs.libraries > 0)
            if channel == "expression"
            else acount > 0
            if channel == "allele"
            else ((ecount > 0) & (obs.libraries > 0)) | (acount > 0)
        )
        # No-data channels contribute no pseudo-evidence (including all-zero RNA).
        expression[(ecount == 0) | (obs.libraries == 0)] = 0
        scores = (
            expression
            if channel == "expression"
            else allele
            if channel == "allele"
            else expression + allele
        )
        evidence_scores = scores + informative[:, None] * p.get(
            "classifier_intercept", np.zeros(len(self.clones))
        )
        # Relative to uniform, so existing uniform-score snapshots reproduce.
        scores = evidence_scores + np.log(self.clone_prior * len(self.clones))
        evidence_order = np.argsort(-evidence_scores, axis=1, kind="stable")
        evidence_preference = np.where(
            informative, np.array(self.clones)[evidence_order[:, 0]], 0
        )
        evidence_margin = np.where(
            informative,
            np.take_along_axis(evidence_scores, evidence_order[:, :1], axis=1).ravel()
            - np.take_along_axis(
                evidence_scores, evidence_order[:, 1:2], axis=1
            ).ravel(),
            0.0,
        )
        order = np.argsort(-scores, axis=1, kind="stable")
        top, second = order[:, 0], order[:, 1]
        row = np.arange(len(top))
        margin = scores[row, top] - scores[row, second]
        preference = np.array(self.clones)[top]
        runner_up = np.where(informative, np.array(self.clones)[second], 0)
        if decision == "selective":
            preference[~informative | (margin <= 1e-10)] = 0
        thresholds = calibration.thresholds if calibration is not None else {}
        threshold = np.array([thresholds.get(int(g), np.inf) for g in preference])
        complete = (
            channel == "allele"
            or not np.any(p["expression_use"] & ~obs.expression_available)
        ) and (
            channel == "expression"
            or not np.any(p["allele_use"] & ~obs.allele_available)
        )
        gof = _goodness_of_fit(self.schema, obs, p, top, eu, au)
        ood_thresholds = calibration.ood_thresholds if calibration is not None else {}
        ood_expr_fail, ood_allele_fail = _eval_ood_gates(
            gof, acount, ood_thresholds, len(preference)
        )
        ood_fail = ood_expr_fail | ood_allele_fail
        # An OOF policy for a complete measurement schema is not calibrated for
        # an unmeasured gene/variant set. Still expose scores from what is present.
        accepted = (preference > 0) & (margin >= threshold) & complete & (~ood_fail)
        reason = _selective_reasons(
            informative,
            preference,
            calibration,
            complete,
            ood_expr_fail,
            ood_allele_fail,
            accepted,
        )
        if decision == "maximum_score":
            accepted = np.ones(len(preference), bool)
            reason = np.where(
                ~informative,
                np.where(margin <= 1e-10, "no_information_tie", "prior_only"),
                np.where(margin <= 1e-10, "maximum_score_tie", "maximum_score"),
            )
            threshold = np.full(len(preference), np.nan)
        table = pd.DataFrame(
            dict(
                cell_id=obs.cell_ids,
                preference=preference,
                runner_up=runner_up,
                group=np.where(accepted, preference, 0),
                margin=margin,
                threshold=threshold,
                reason=reason,
                informative=informative,
                expression_counts=ecount,
                allele_counts=acount,
                expression_features=int(eu.sum()),
                allele_features=(obs.allele_total[:, au] > 0).sum(1),
                library_size=obs.libraries,
                evidence_preference=evidence_preference,
                evidence_margin=evidence_margin,
                prior_changed_preference=informative
                & (np.array(self.clones)[top] != evidence_preference),
                expression_deviance=gof["expression_deviance"],
                expression_chi2=gof["expression_chi2"],
                expression_max_chrom_z=gof["expression_max_chrom_z"],
                allele_deviance=gof["allele_deviance"],
            )
        )
        result = CellAssignmentResult(
            self, obs, expression, allele, scores, table, calibration, decision
        )
        if out is not None:
            result.save(out)
        return result


@dataclass(frozen=True)
class CellAssignmentResult:
    model: CellAssignmentModel
    observations: CellAssignmentObservations
    expression_scores: np.ndarray
    allele_scores: np.ndarray
    scores: np.ndarray
    assignments: pd.DataFrame
    calibration: CellAssignmentCalibration | None = None
    decision: str = "selective"

    def __post_init__(self):
        for name in ("expression_scores", "allele_scores", "scores"):
            object.__setattr__(self, name, _array(getattr(self, name)))
        object.__setattr__(self, "assignments", self.assignments.copy(deep=True))

    @property
    def score_weights(self):
        """Uncalibrated relative weights, explicitly not assignment probabilities."""
        return softmax(self.scores, axis=1)

    def table(self):
        return self.assignments.copy(deep=True)

    def to_anndata(
        self, adata, *, key="barcodecnv", clone_names=None, copy=True, overwrite=False
    ):
        """Annotate AnnData by exact cell ID, returning a copy by default.

        Adds prefixed combined/reference/inferred clone labels, source labels
        and assignment diagnostics to obs; scores and uncalibrated weights to
        obsm; model/decision/join provenance to uns[key]. Reference memberships
        come from the fitted model's training metadata. Other cells are marked
        not_scored. Group zero remains unassigned, not an additional clone.

        clone_names optionally maps every integer clone ID to a unique display
        string (default: stringified IDs). Existing export fields require
        overwrite=True. copy=False modifies and returns an in-memory, non-view
        AnnData. Neither mode writes files; use the returned object's write_h5ad.
        """
        from .cell_assignment_anndata import to_anndata

        return to_anndata(
            self,
            adata,
            key=key,
            clone_names=clone_names,
            copy=copy,
            overwrite=overwrite,
        )

    def scores_table(self):
        """Long cell-by-clone scores, retaining both evidence channels."""
        n, k = self.scores.shape
        return pd.DataFrame(
            dict(
                cell_id=np.repeat(self.observations.cell_ids, k),
                group=np.tile(self.model.clones, n),
                expression_score=self.expression_scores.ravel(),
                allele_score=self.allele_scores.ravel(),
                intercept_score=(
                    self.assignments.informative.to_numpy()[:, None]
                    * self.model.parameters.get("classifier_intercept", np.zeros(k))
                ).ravel(),
                score=self.scores.ravel(),
                uncalibrated_score_weight=self.score_weights.ravel(),
                clone_prior=np.tile(self.model.clone_prior, n),
                prior_log_odds=np.tile(np.log(self.model.clone_prior * k), n),
            )
        )

    def save(self, out):
        """Save frozen model, sufficient target observations, scores and policy."""
        out = Path(out)
        if (out.exists() or out.is_symlink()) and not out.is_dir():
            raise FileExistsError(f"output path exists and is not a directory: {out}")
        for ancestor in out.parents:
            if ancestor.exists():
                if not ancestor.is_dir():
                    raise NotADirectoryError(
                        f"output parent is not a directory: {ancestor}"
                    )
                break
        h5_path = out / "assignment.h5"
        tsv_path = out / "assignments.tsv"
        for target in (h5_path, tsv_path):
            if target.exists() or target.is_symlink():
                raise FileExistsError(f"output file already exists: {target}")
        table = self.table()
        payload = dict(
            model=asdict(self.model),
            observations=asdict(self.observations),
            expression_scores=self.expression_scores,
            allele_scores=self.allele_scores,
            scores=self.scores,
            assignments=self.assignments,
            calibration=asdict(self.calibration) if self.calibration else None,
            decision=self.decision,
        )
        missing_parents = [p for p in (out, *out.parents) if not p.exists()]
        out.mkdir(parents=True, exist_ok=True)
        h5_written = False
        try:
            with TemporaryDirectory(prefix=".assignments.tsv-", dir=out) as stage:
                tsv_tmp = Path(stage) / "assignments.tsv"
                table.to_csv(tsv_tmp, sep="\t", index=False)
                _write(h5_path, payload)
                h5_written = True
                publish_staged_file(tsv_tmp, tsv_path, label="output file")
        except BaseException:
            if h5_written:
                h5_path.unlink(missing_ok=True)
            for parent in missing_parents:
                try:
                    parent.rmdir()
                except OSError:
                    break
            raise
        return out

    @classmethod
    def load(cls, path):
        path = Path(path)
        value = _read(path / "assignment.h5" if path.is_dir() else path)
        model = value.pop("model")
        model["schema"] = CellAssignmentSchema(**model["schema"])
        model["options"] = CellAssignmentOptions(**model["options"])
        calibration = value.pop("calibration")
        return cls(
            model=CellAssignmentModel(**model),
            observations=CellAssignmentObservations(**value.pop("observations")),
            calibration=CellAssignmentCalibration(**calibration)
            if calibration
            else None,
            **value,
        )


def calibrate_cell_assignment(
    model,
    predictions,
    *,
    max_error=0.05,
    min_cells=20,
    min_barcodes=2,
    ood_mode="auto",
    ood_quantile=0.95,
):
    """Choose maximum-coverage per-clone margin thresholds and ID-calibrated OOD gates.

    Required columns: cell_id, preference, margin, informative, true_group,
    barcode. Caller must supply out-of-fold predictions from matching models.
    Per-clone margin thresholds are always estimated on the full informative
    held-out set. When goodness-of-fit columns (expression_deviance,
    expression_chi2, expression_max_chrom_z, allele_deviance) are present,
    upper-quantile OOD thresholds are calibrated on the same held-out set
    according to ood_mode ('auto', 'expression_fit', 'chrom_fit', 'allele_fit',
    or 'none'), and both checks are required at prediction time so enabling the
    OOD gate can only remove assignments relative to margin-only calibration.
    """
    required = {
        "cell_id",
        "preference",
        "margin",
        "informative",
        "true_group",
        "barcode",
    }
    if (
        not required.issubset(predictions.columns)
        or predictions.cell_id.duplicated().any()
    ):
        raise ValueError(
            "calibration needs unique held-out cells and labelled predictions"
        )
    if not 0 <= max_error < 1 or min_cells < 1 or min_barcodes < 1:
        raise ValueError("invalid calibration controls")
    if ood_mode not in _OOD_MODES:
        raise ValueError(f"ood_mode must be one of {_OOD_MODES}")
    if (
        isinstance(ood_quantile, bool)
        or not np.isfinite(ood_quantile)
        or not 0 < ood_quantile < 1
    ):
        raise ValueError("ood_quantile must be strictly between 0 and 1")
    if not np.isfinite(predictions.margin).all() or (predictions.margin < 0).any():
        raise ValueError("invalid calibration margins")
    if set(predictions.true_group) - set(model.clones) or set(
        predictions.preference
    ) - {0, *model.clones}:
        raise ValueError("calibration labels must belong to the established clones")

    channel = model.options.channel
    if ood_mode == "none":
        selected_ood = ()
    elif ood_mode == "expression_fit":
        selected_ood = ("expression_deviance", "expression_chi2")
    elif ood_mode == "chrom_fit":
        selected_ood = ("expression_max_chrom_z",)
    elif ood_mode == "allele_fit":
        selected_ood = ("allele_deviance",)
    else:  # "auto"
        cand = []
        if channel in ("expression", "joint") and {
            "expression_deviance",
            "expression_chi2",
        }.issubset(predictions.columns):
            cand.extend(("expression_deviance", "expression_chi2"))
        if channel in ("allele", "joint") and "allele_deviance" in predictions.columns:
            cand.append("allele_deviance")
        selected_ood = tuple(cand)

    if ood_mode != "auto" and selected_ood:
        missing = set(selected_ood) - set(predictions.columns)
        if missing:
            raise ValueError(
                f"ood_mode={ood_mode!r} requires diagnostic columns {sorted(missing)}"
            )

    inf_mask = predictions.informative.to_numpy(bool)
    acount_cal = (
        predictions["allele_counts"].to_numpy(float)
        if "allele_counts" in predictions.columns
        else np.full(len(predictions), _MIN_OOD_ALLELE_READS, dtype=float)
    )
    ood_thresholds: dict[str, float] = {}
    for metric in selected_ood:
        vals = predictions[metric].to_numpy(float)
        extra_ok = (
            acount_cal >= _MIN_OOD_ALLELE_READS
            if metric == "allele_deviance"
            else np.ones(len(predictions), dtype=bool)
        )
        fit_mask = inf_mask & extra_ok & np.isfinite(vals)
        if fit_mask.sum() < min_cells:
            if metric == "allele_deviance" and ood_mode == "allele_fit":
                raise ValueError(
                    "insufficient informative allele-covered cells to calibrate allele_deviance"
                )
            continue
        ood_thresholds[metric] = max(
            1e-2, float(np.quantile(vals[fit_mask], ood_quantile))
        )
    ood_expr_fail, ood_allele_fail = _eval_ood_gates(
        predictions, acount_cal, ood_thresholds, len(predictions)
    )
    ood_pass = ~(ood_expr_fail | ood_allele_fail)

    thresholds, audit = {}, []
    for clone in model.clones:
        rows = predictions.loc[
            (predictions.preference == clone)
            & predictions.informative
            & (predictions.margin > 1e-10)
        ].sort_values("margin", ascending=False, kind="mergesort")
        best = None
        if not rows.empty:
            margins_arr = rows["margin"].to_numpy(dtype=float)
            correct_arr = rows["true_group"].to_numpy() == clone
            barcodes_arr = rows["barcode"].to_numpy()
            n_rows = len(margins_arr)
            n_acc = 0
            n_err = 0
            seen_correct_barcodes: set = set()
            i = 0
            # Single O(N) sweep from highest to lowest margin; the last valid
            # threshold encountered is the lowest margin (maximum coverage).
            while i < n_rows:
                thr = float(margins_arr[i])
                while i < n_rows and float(margins_arr[i]) == thr:
                    n_acc += 1
                    if correct_arr[i]:
                        seen_correct_barcodes.add(barcodes_arr[i])
                    else:
                        n_err += 1
                    i += 1
                n_bc = len(seen_correct_barcodes)
                if (
                    n_acc >= min_cells
                    and n_bc >= min_barcodes
                    and (n_err / n_acc) <= max_error
                ):
                    best = dict(
                        clone=clone,
                        threshold=thr,
                        cells=int(n_acc),
                        errors=int(n_err),
                        correct_barcodes=int(n_bc),
                    )
        if best:
            thresholds[clone] = best["threshold"]
            audit.append(best)
    return CellAssignmentCalibration(
        model.signature,
        thresholds,
        dict(
            max_empirical_error=max_error,
            min_cells=min_cells,
            min_barcodes=min_barcodes,
            ood_mode=ood_mode,
            ood_quantile=float(ood_quantile),
            ood_thresholds=dict(ood_thresholds),
            calibration_cells=len(predictions),
            ood_passing_cells=int(ood_pass.sum()),
            per_clone=audit,
            interpretation="empirical held-out margin and goodness-of-fit policy; no posterior probability guarantee",
        ),
        ood_thresholds=ood_thresholds,
    )


def assign_cells(
    grouping,
    evidence,
    *,
    options=None,
    calibration=None,
    calibrate=False,
    cells=None,
    decision="selective",
    out=None,
    max_error=0.05,
    min_cells=20,
    min_barcodes=2,
    ood_mode="auto",
    ood_quantile=0.95,
    n_folds=10,
    seed=0,
):
    """Functional counterpart of grouping.assign_cells()."""
    if calibrate and calibration is not None:
        raise ValueError("pass either calibration or calibrate=True, not both")
    if calibrate and decision != "selective":
        raise ValueError("calibrate=True requires decision='selective'")

    auto_channel = options is None or options.channel == "auto"
    eff_options = options
    if (
        auto_channel
        and isinstance(evidence, PreparedCellEvidence)
        and evidence.measured_alleles is None
    ):
        eff_options = replace(options or CellAssignmentOptions(), channel="expression")

    design = prepare_cell_assignment(grouping, options=eff_options)
    model = design.fit()
    if auto_channel and design.options.channel == "joint":
        target_allele_avail = design.schema.allele_catalogue_availability(evidence)
        if np.any(model.parameters["allele_use"] & ~target_allele_avail):
            design = replace(
                design, options=replace(design.options, channel="expression")
            )
            model = design.fit()
    if calibrate:
        oof = design.out_of_fold_predictions(n_folds=n_folds, seed=seed)
        calibration = calibrate_cell_assignment(
            model,
            oof,
            max_error=max_error,
            min_cells=min_cells,
            min_barcodes=min_barcodes,
            ood_mode=ood_mode,
            ood_quantile=ood_quantile,
        )
    return model.predict(
        evidence, cells=cells, calibration=calibration, decision=decision, out=out
    )


def _validate_assignment_artifact(handle):
    if "payload" not in handle:
        raise ValueError("cannot seal an incomplete cell assignment artifact")


def _write(path, value):
    def payload(temporary):
        encoder = Encoder()
        encoded = encoder.encode(value)
        with h5py.File(temporary, "w") as f:
            f.create_dataset("payload", data=json.dumps(encoded, allow_nan=False))
            for key, array in encoder.arrays.items():
                f.create_dataset(
                    key, data=array, compression="gzip" if array.ndim else None
                )

    return publish(
        path,
        payload,
        schema="barcodecnv-cell-assignment",
        validate=_validate_assignment_artifact,
    )


def _read(path):
    with h5py.File(path, "r") as f:
        if not verify(f, schema="barcodecnv-cell-assignment"):
            raise ValueError("not a versioned cell assignment artifact")
        arrays = {k: f[k][()] for k in f if k.startswith("array_")}
        return Decoder(arrays).decode(json.loads(f["payload"][()]))
