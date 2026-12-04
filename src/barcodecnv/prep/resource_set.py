"""Discoverable handles to provisioned resources; loading never downloads."""

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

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

    @classmethod
    def from_paths(
        cls,
        *,
        genes,
        genome="hg38",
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
    ):
        from dataclasses import replace

        from .resources import CHROMOSOMES, setup

        loaded = load_resources(
            setup(
                resource_dir=self.root,
                genome=evidence.genome,
                chromosomes=CHROMOSOMES if chromosomes is None else chromosomes,
                tools=self.tools,
                expression_panel=expression_panel,
                panel_source=self.panel_source
                if panel_source is None
                else panel_source,
                requirements=requirements or evidence.requirements(),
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
