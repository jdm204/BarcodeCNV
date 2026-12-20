"""Discoverable handles to provisioned resources; loading never downloads."""

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import pandas as pd

from ..core.genome import DEFAULT_GENOME, canonical_genome_build
from .reference import ReferencePanel


@dataclass(frozen=True)
class Resources:
    """Resource paths returned by setup or load_resources.

    Pass this object as config to preprocessing or run_pipeline. Use genes and
    reference_panel directly in fit_reference, or load them for inspection.
    Loading an existing configuration does not provision or repair resources.
    """

    config_path: Path | None
    genome: str
    chromosomes: tuple[str, ...]
    genes: Path | pd.DataFrame | None
    reference_panel: Path | None
    genetic_map: Path | None
    snp_vcf: Path | None
    phasing_panel: Path | None
    beagle_jar: Path | None
    tools: dict = field(default_factory=dict)
    cache_root: Path | None = None
    expression_panels: dict = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "genome", canonical_genome_build(self.genome))

    @classmethod
    def from_paths(
        cls,
        *,
        genes=None,
        genome=DEFAULT_GENOME,
        chromosomes=(),
        reference_panel=None,
        genetic_map=None,
        snp_vcf=None,
        phasing_panel=None,
        beagle_jar=None,
        tools=None,
    ):
        """Use supplied resources in memory, without provisioning or config files."""
        return cls(
            None,
            genome,
            tuple(chromosomes),
            genes,
            reference_panel,
            genetic_map,
            snp_vcf,
            phasing_panel,
            beagle_jar,
            tools or {},
        )

    def configuration(self):
        return dict(
            genome=self.genome,
            chromosomes=self.chromosomes,
            tools=self.tools,
            resources={
                k: getattr(self, k)
                if isinstance(getattr(self, k), pd.DataFrame)
                else str(getattr(self, k))
                for k in (
                    "genes",
                    "genetic_map",
                    "snp_vcf",
                    "phasing_panel",
                    "beagle_jar",
                )
                if getattr(self, k) is not None
            },
        )

    def __fspath__(self):
        if self.config_path is None:
            raise TypeError(
                "in-memory Resources (from_paths) has no config_path on disk"
            )
        return str(self.config_path)

    def load_genes(self) -> pd.DataFrame:
        """Read gene coordinates into a new table for inspection or fitting."""
        from ..io.loading import read_gene_coordinates

        return read_gene_coordinates(self.genes)

    def load_reference_panel(self, name: str | None = None) -> ReferencePanel:
        """Load a named installed panel or an explicitly attached reference panel."""
        from .reference import read_panel

        if name is not None:
            if name not in self.expression_panels:
                raise ValueError(f"expression panel {name!r} is not installed")
            return read_panel(self.expression_panels[name])
        if self.reference_panel is None:
            raise ValueError(
                "no reference panel selected; pass a panel name or reference_panel="
            )
        return read_panel(self.reference_panel)

    def satisfies(
        self,
        requirements,
        *,
        chromosomes=None,
        expression_panel=None,
        genes_supplied=False,
        phased_vcf=None,
    ) -> bool:
        """Return True when all required assets, tools, and chromosomes exist read-only."""
        from .tools import resolve_resource, resolve_tools

        def _exists(value) -> bool:
            if value is None:
                return False
            if isinstance(value, pd.DataFrame):
                return True
            return Path(value).exists()

        assets = set(requirements.assets)
        if "genes" in assets and not genes_supplied and not _exists(self.genes):
            return False
        if "maps" in assets and not _exists(self.genetic_map):
            return False
        if "snp_vcf" in assets and not _exists(self.snp_vcf):
            return False
        if (
            "beagle_jar" in assets
            and phased_vcf is None
            and not _exists(self.beagle_jar)
        ):
            return False
        if (
            requirements.phasing_panels
            and phased_vcf is None
            and not _exists(self.phasing_panel)
        ):
            return False
        if expression_panel is not None:
            panel_path = self.expression_panels.get(expression_panel)
            if not _exists(panel_path):
                return False
        if requirements.tools:
            from .allele_counting import resolve_counter

            needed = [] if phased_vcf is not None else ["bcftools", "java"]
            try:
                resolve_counter(self.tools, self.genome)
                resolve_tools(needed, self.tools)
            except ValueError:
                return False
        need_maps = "maps" in assets
        need_panels = bool(requirements.phasing_panels and phased_vcf is None)
        if need_maps or need_panels:
            if chromosomes is None:
                if not self.chromosomes:
                    return False
                check_chroms = tuple(
                    str(c).strip().removeprefix("chr") for c in self.chromosomes
                )
            else:
                raw_chroms = (
                    chromosomes.split(",")
                    if isinstance(chromosomes, str)
                    else chromosomes
                )
                check_chroms = tuple(
                    str(c).strip().removeprefix("chr") for c in raw_chroms
                )
            from ..core.genome import get_genome

            valid_chroms = set(get_genome(self.genome).bare_dual_chromosomes)
            if not check_chroms or not set(check_chroms) <= valid_chroms:
                return False
            for chrom in check_chroms:
                try:
                    if need_maps:
                        resolve_resource(
                            self.genetic_map, "chr" + chrom, "map", genome=self.genome
                        )
                    if need_panels:
                        resolve_resource(
                            self.phasing_panel,
                            "chr" + chrom,
                            "panel",
                            genome=self.genome,
                        )
                except (ValueError, FileNotFoundError, OSError):
                    return False
        return True


@dataclass(frozen=True)
class ResourceStore:
    """Shared, incremental resource cache; evidence declares what to provision."""

    root: Path | None = None
    tools: str = "auto"
    panel_source: str = "zenodo"

    def ensure(
        self,
        evidence,
        *,
        expression_panel=None,
        chromosomes=None,
        requirements=None,
        panel_source=None,
        readonly_reuse=False,
        genes_supplied=False,
        phased_vcf=None,
    ):
        from .resources import cache_root, setup

        req = requirements or evidence.requirements()
        if readonly_reuse:
            base = (
                (Path(self.root) if self.root is not None else cache_root())
                .expanduser()
                .resolve()
            )
            config_path = base / evidence.genome / "config.json"
            existing = None
            if config_path.is_file():
                try:
                    existing = load_resources(config_path)
                except (ValueError, OSError, KeyError, json.JSONDecodeError):
                    existing = None
                if existing is not None and existing.satisfies(
                    req,
                    chromosomes=chromosomes,
                    expression_panel=expression_panel,
                    genes_supplied=genes_supplied,
                    phased_vcf=phased_vcf,
                ):
                    if (
                        expression_panel is not None
                        and expression_panel in existing.expression_panels
                    ):
                        return replace(
                            existing,
                            reference_panel=existing.expression_panels[
                                expression_panel
                            ],
                        )
                    return existing
            # The counter ships with BarcodeCNV. A resource download cannot fix
            # a missing installation, so fail before touching the shared cache.
            if req.tools:
                from .allele_counting import resolve_counter

                resolve_counter(
                    existing.tools if existing is not None else {}, evidence.genome
                )

        loaded = load_resources(
            setup(
                resource_dir=self.root,
                genome=evidence.genome,
                chromosomes=chromosomes,
                tools=self.tools,
                expression_panel=expression_panel,
                panel_source=self.panel_source
                if panel_source is None
                else panel_source,
                requirements=req,
            )
        )
        if (
            expression_panel is not None
            and expression_panel in loaded.expression_panels
        ):
            return replace(
                loaded, reference_panel=loaded.expression_panels[expression_panel]
            )
        return loaded


def load_resources(config) -> Resources:
    """Open an existing setup configuration without downloading anything."""
    from .resources import RESOURCE_SCHEMA, RESOURCE_SCHEMA_VERSION, _resolved_path

    config = Path(config).resolve()
    settings = json.loads(config.read_text())
    if ("schema" in settings and settings["schema"] != RESOURCE_SCHEMA) or (
        "schema_version" in settings
        and settings["schema_version"] != RESOURCE_SCHEMA_VERSION
    ):
        raise ValueError("unsupported resource configuration schema/version")
    base = config.parent
    paths = settings.get("resources", {})

    def path(value):
        if value is None:
            return None
        return _resolved_path(value, base)

    tools = {
        k: str(_resolved_path(v, base)) for k, v in settings.get("tools", {}).items()
    }
    panels = {
        k: _resolved_path(v, base)
        for k, v in settings.get("expression_panels", {}).items()
    }
    return Resources(
        config_path=config,
        genome=settings["genome"],
        chromosomes=tuple(settings.get("chromosomes", ())),
        genes=path(paths.get("genes")),
        reference_panel=None,
        tools=tools,
        cache_root=path(settings.get("resource_store")),
        expression_panels=panels,
        **{
            key: path(paths.get(key))
            for key in ("genetic_map", "snp_vcf", "phasing_panel", "beagle_jar")
        },
    )
