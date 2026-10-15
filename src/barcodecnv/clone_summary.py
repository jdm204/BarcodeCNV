"""Descriptive clone profiles from original, informativeness-weighted soft votes."""

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd


def _owned(value):
    value = np.array(value, copy=True)
    value.flags.writeable = False
    return value


@dataclass(frozen=True, kw_only=True)
class CloneSummaryResult:
    """A descriptive agreement profile, not a homogeneous-clone posterior.

    Every barcode supplies its normalized regional likelihood, with weight equal
    to likelihood informativeness (0–1). Neither cell count nor borrowed states
    enter the votes. Group 0 is excluded from summaries, retained in barcode plots.
    """

    original: object

    def __post_init__(self):
        from .stages import CloneGroupingResult

        if not isinstance(self.original, CloneGroupingResult):
            raise TypeError("clone summaries require a CloneGroupingResult")
        if "clone_borrowing" in self.original.calls.metadata:
            raise ValueError("summarize original calls, not clone-borrowed calls")

    @property
    def kind(self):
        return self.original.kind

    @cached_property
    def groups(self):
        g = self.original.groups
        return _owned(sorted(set(g) - {0}, key=lambda x: (-sum(g == x), x)))

    @cached_property
    def weights(self):
        w = self.original.calls.assess_regions().informativeness
        return _owned(np.where(w < 1e-12, 0, w))

    @cached_property
    def vote_totals(self):
        e = self.original.calls.assess_regions()
        votes = self.weights[..., None] * e.likelihood_probabilities
        return _owned(
            np.array(
                [votes[self.original.groups == g].sum(0) for g in self.groups]
            ).reshape(len(self.groups), len(e.starts), len(e.state_labels))
        )

    @cached_property
    def information_weight(self):
        return _owned(self.vote_totals.sum(-1))

    @cached_property
    def vote_shares(self):
        total = self.information_weight[..., None]
        return _owned(
            np.divide(
                self.vote_totals,
                total,
                out=np.full_like(self.vote_totals, np.nan),
                where=total > 0,
            )
        )

    def table(self):
        e = self.original.calls.assess_regions()
        rows = []
        for j, g in enumerate(self.groups):
            members = np.flatnonzero(self.original.groups == g)
            for r, (ch, a, z) in enumerate(zip(e.chromosomes, e.starts, e.ends)):
                weight = self.weights[members, r]
                total = self.information_weight[j, r]
                q = self.vote_shares[j, r]
                state = int(np.argmax(q)) if total > 0 else None
                different = (
                    []
                    if state is None
                    else [
                        e.barcodes[i]
                        for i in members
                        if self.weights[i, r] > 0
                        and e.likelihood_probabilities[i, r].argmax() != state
                    ]
                )
                rows.append(
                    dict(
                        group=g,
                        region_id=f"R{r + 1:03d}",
                        chromosome=ch,
                        start=a,
                        end=z,
                        state=e.state_labels[state] if state is not None else None,
                        vote_share=float(q[state]) if state is not None else np.nan,
                        information_weight=total,
                        barcodes=len(members),
                        effective_voters=total**2 / np.sum(weight**2)
                        if total > 0
                        else 0,
                        alternative_vote_share=1 - q[state]
                        if state is not None
                        else np.nan,
                        different_likelihood_leader=",".join(different),
                    )
                )
        return pd.DataFrame(
            rows,
            columns=[
                "group",
                "region_id",
                "chromosome",
                "start",
                "end",
                "state",
                "vote_share",
                "information_weight",
                "barcodes",
                "effective_voters",
                "alternative_vote_share",
                "different_likelihood_leader",
            ],
        )

    def gene_table(self, genes, *, region_filter="all"):
        """Clone state and vote support per overlapping gene, including unmeasured genes."""
        from .gene_annotation import clone_genes

        return clone_genes(self, genes, region_filter=region_filter)

    def annotated_table(self, genes, *, region_filter="all"):
        """Clone/region summary with aligned gene-ID and symbol tuples and counts."""
        from .gene_annotation import annotated_clones

        return annotated_clones(self, genes, region_filter=region_filter)

    def barcode_votes_table(self):
        """Audit every member's weight and complete state vote; includes unresolved."""
        e = self.original.calls.assess_regions()
        b, r, k = e.log_likelihoods.shape
        return pd.DataFrame(
            dict(
                barcode=np.repeat(e.barcodes, r * k),
                group=np.repeat(self.original.groups, r * k),
                region_id=np.tile(np.repeat([f"R{i + 1:03d}" for i in range(r)], k), b),
                state=np.tile(e.state_labels, b * r),
                informativeness=np.repeat(self.weights.ravel(), k),
                likelihood_share=e.likelihood_probabilities.ravel(),
                vote=(self.weights[..., None] * e.likelihood_probabilities).ravel(),
            )
        )

    def plot(
        self,
        *,
        region_filter=None,
        cn_palette=None,
        cn_opacity="posterior",
        regions_only=True,
    ):
        """Clone agreement, contributing information, then unchanged barcode calls."""
        from .clone_summary_plotting import plot_clone_summary

        return plot_clone_summary(
            self,
            region_filter=region_filter,
            cn_palette=cn_palette,
            cn_opacity=cn_opacity,
            regions_only=regions_only,
        )

    def save(self, out, *, genes=None, **plot_options):
        import matplotlib.pyplot as plt

        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        self.table().to_csv(out / "clone_summary.tsv", sep="\t", index=False)
        if genes is not None:
            self.gene_table(genes).to_csv(
                out / "clone_gene_states.tsv", sep="\t", index=False
            )
            annotated = self.annotated_table(genes)
            import json

            for key in ("gene_ids", "gene_names"):
                annotated[key] = annotated[key].map(json.dumps)
            annotated.to_csv(out / "clone_regions_annotated.tsv", sep="\t", index=False)

        self.barcode_votes_table().to_csv(
            out / "barcode_votes.tsv", sep="\t", index=False
        )
        e = self.original.calls.assess_regions()
        np.savez_compressed(
            out / "clone_votes.npz",
            groups=self.groups,
            state_labels=e.state_labels,
            vote_shares=self.vote_shares,
            vote_totals=self.vote_totals,
            chromosomes=e.chromosomes,
            starts=e.starts,
            ends=e.ends,
        )
        fig = self.plot(**plot_options)
        try:
            fig.savefig(out / "clone_profiles.pdf")
            fig.savefig(out / "clone_profiles.png", dpi=240)
        finally:
            plt.close(fig)
        return out
