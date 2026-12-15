"""AST architectural invariants locking the source layer DAG and test isolation."""

from __future__ import annotations

import ast
from pathlib import Path

_REPO_SRC = Path(__file__).resolve().parents[1] / "src" / "barcodecnv"
if _REPO_SRC.is_dir():
    SRC_ROOT = _REPO_SRC
else:
    import barcodecnv

    SRC_ROOT = Path(barcodecnv.__file__).resolve().parent
TESTS_ROOT = Path(__file__).resolve().parent

LEAF_MODULES = (
    "core/genome.py",
    "core/cn_states.py",
    "core/options.py",
    "core/provenance.py",
    "core/numerics/logmath.py",
    "core/numerics/quadrature.py",
    "core/numerics/hmm.py",
    "core/numerics/cohort_root.py",
    "core/numerics/smoothing.py",
)

FORBIDDEN_EDGES: dict[str, set[str]] = {
    "core": {
        "__init__",
        "io",
        "output",
        "prep",
        "calling",
        "grouping",
        "cells",
        "plotting",
        "stage_io",
        "api",
        "cli",
    },
    "io": {
        "__init__",
        "output",
        "prep",
        "calling",
        "grouping",
        "cells",
        "plotting",
        "stage_io",
        "api",
        "cli",
    },
    "output": {
        "__init__",
        "prep",
        "calling",
        "grouping",
        "cells",
        "plotting",
        "stage_io",
        "api",
        "cli",
    },
    "prep": {
        "__init__",
        "output",
        "calling",
        "grouping",
        "cells",
        "plotting",
        "stage_io",
        "api",
        "cli",
    },
    "calling": {"__init__", "grouping", "cells", "api", "cli"},
    "grouping": {"__init__", "api", "cli"},
    "cells": {"__init__", "api", "cli"},
    "plotting": {
        "__init__",
        "io",
        "output",
        "prep",
        "calling",
        "grouping",
        "cells",
        "stage_io",
        "api",
        "cli",
    },
}


def _resolve_package_root_name(name: str) -> str:
    if name != "*" and (
        (SRC_ROOT / name).is_dir() or (SRC_ROOT / f"{name}.py").is_file()
    ):
        return name
    return "__init__"


def _imported_subpackages_from_source(
    source: str, rel: Path, filename: str = "<memory>"
) -> list[tuple[int, str]]:
    parts = list(rel.parts[:-1])
    tree = ast.parse(source, filename=filename)
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level > 0:
                up = node.level - 1
                if up > len(parts):
                    continue
                base = parts[: len(parts) - up]
                mod_parts = (node.module or "").split(".") if node.module else []
                target_parts = [p for p in (*base, *mod_parts) if p]
                if target_parts:
                    found.append((node.lineno, target_parts[0]))
                else:
                    for alias in node.names:
                        found.append(
                            (node.lineno, _resolve_package_root_name(alias.name))
                        )
            elif node.module == "barcodecnv":
                for alias in node.names:
                    found.append((node.lineno, _resolve_package_root_name(alias.name)))
            elif node.module and node.module.startswith("barcodecnv."):
                found.append((node.lineno, node.module.split(".")[1]))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "barcodecnv":
                    found.append((node.lineno, "__init__"))
                elif alias.name.startswith("barcodecnv."):
                    segs = alias.name.split(".")
                    if len(segs) > 1:
                        found.append((node.lineno, segs[1]))
    return found


def _imported_subpackages(path: Path) -> list[tuple[int, str]]:
    return _imported_subpackages_from_source(
        path.read_text(), path.relative_to(SRC_ROOT), filename=str(path)
    )


def test_imported_subpackages_catches_package_root_imports():
    source = "\n".join(
        [
            "from ...prep import pipeline",
            "from ... import prep",
            "from ... import prep as p, api",
            "from barcodecnv import api",
            "from barcodecnv.calling import clonal_hmm",
            "import barcodecnv.grouping",
            "from barcodecnv import infer",
            "from ... import infer",
            "from barcodecnv import *",
            "import barcodecnv as bc",
            "from barcodecnv import core",
        ]
    )
    found = _imported_subpackages_from_source(source, Path("core/numerics/probe.py"))
    assert found == [
        (1, "prep"),
        (2, "prep"),
        (3, "prep"),
        (3, "api"),
        (4, "api"),
        (5, "calling"),
        (6, "grouping"),
        (7, "__init__"),
        (8, "__init__"),
        (9, "__init__"),
        (10, "__init__"),
        (11, "core"),
    ]


def test_leaf_modules_have_no_internal_imports():
    for name in LEAF_MODULES:
        path = SRC_ROOT / name
        assert path.is_file(), f"missing leaf module {name}"
        internal = _imported_subpackages(path)
        assert not internal, f"{name} must not import internal modules: {internal}"


def test_subpackage_layer_dag_has_no_upward_imports():
    violations: list[str] = []
    for path in sorted(SRC_ROOT.rglob("*.py")):
        rel = path.relative_to(SRC_ROOT).as_posix()
        src_pkg = rel.split("/")[0] if "/" in rel else Path(rel).stem
        forbidden = FORBIDDEN_EDGES.get(src_pkg)
        if not forbidden:
            continue
        for lineno, dst_pkg in _imported_subpackages(path):
            if dst_pkg in forbidden:
                violations.append(f"{rel}:{lineno} -> {dst_pkg}")
    assert not violations, "Forbidden subpackage dependencies:\n" + "\n".join(
        violations
    )


def test_numerical_backends_confined_to_core():
    """Numba kernels, optimisers, polynomial quadrature and spline mechanics must live in core/."""
    forbidden_modules = {
        "numba",
        "numpy.polynomial.legendre",
        "numpy.polynomial.hermite",
        "scipy.interpolate",
        "scipy.optimize",
    }
    violations: list[str] = []
    for path in sorted(SRC_ROOT.rglob("*.py")):
        rel = path.relative_to(SRC_ROOT).as_posix()
        if rel.startswith("core/"):
            continue
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [f"{node.module}.{alias.name}" for alias in node.names]
            else:
                continue
            for name in names:
                if any(
                    name == mod or name.startswith(f"{mod}.")
                    for mod in forbidden_modules
                ):
                    violations.append(f"{rel}:{node.lineno} imports {name}")
    assert not violations, (
        "Low-level numerical modules imported outside core/:\n" + "\n".join(violations)
    )


def _is_test_module_name(name: str) -> bool:
    return name.startswith("test_") or name.startswith("tests.test_")


def test_no_cross_test_file_imports():
    """Tests must import shared fixtures from conftest.py and helpers from _helpers.py."""
    violations: list[str] = []
    for path in sorted(TESTS_ROOT.glob("test_*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if _is_test_module_name(mod):
                    names = ", ".join(alias.name for alias in node.names)
                    violations.append(
                        f"{path.name}:{node.lineno} -> from {mod} import {names}"
                    )
                elif node.level > 0 and mod == "":
                    for alias in node.names:
                        if _is_test_module_name(alias.name):
                            violations.append(
                                f"{path.name}:{node.lineno} -> from . import {alias.name}"
                            )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if _is_test_module_name(alias.name):
                        violations.append(
                            f"{path.name}:{node.lineno} -> import {alias.name}"
                        )
    assert not violations, "Forbidden cross-test-file imports:\n" + "\n".join(
        violations
    )


def test_no_hardcoded_hg38_constants_or_comparisons_outside_genome_module():
    """All genome-specific facts must be owned by core/genome.py (via GenomeSpec).

    Outside core/genome.py (and backwards-compatible derived aliases in
    core/haploid.py), source modules must not import HG38_*/GRCH38_* constants
    or compare variables against literal 'hg38'/'GRCh38' strings.
    """
    forbidden_prefixes = ("HG38_", "GRCH38_")
    forbidden_exact_imports = {"CHROMOSOMES"}
    forbidden_literals = {"hg38", "grch38"}
    violations: list[str] = []

    for path in sorted(SRC_ROOT.rglob("*.py")):
        rel = path.relative_to(SRC_ROOT).as_posix()
        if rel in ("core/genome.py", "core/haploid.py"):
            continue
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name.startswith(forbidden_prefixes) or (
                        alias.name in forbidden_exact_imports
                        and rel != "prep/resources.py"
                    ):
                        violations.append(
                            f"{rel}:{node.lineno} imports {alias.name} "
                            "(use get_genome(genome) instead)"
                        )
            elif isinstance(node, ast.Compare):
                operands = [node.left, *node.comparators]
                for op in operands:
                    if (
                        isinstance(op, ast.Constant)
                        and isinstance(op.value, str)
                        and op.value.lower() in forbidden_literals
                    ):
                        violations.append(
                            f"{rel}:{node.lineno} compares against literal {op.value!r} "
                            "(use get_genome / GenomeSpec instead)"
                        )
                    elif isinstance(op, (ast.Tuple, ast.List, ast.Set)):
                        for elt in op.elts:
                            if (
                                isinstance(elt, ast.Constant)
                                and isinstance(elt.value, str)
                                and elt.value.lower() in forbidden_literals
                            ):
                                violations.append(
                                    f"{rel}:{node.lineno} checks membership against "
                                    f"literal {elt.value!r} (use get_genome / GenomeSpec instead)"
                                )

    assert not violations, (
        "Hardcoded hg38/GRCh38 assumptions found outside core/genome.py:\n"
        + "\n".join(violations)
    )


def test_core_has_no_private_cross_layer_imports():
    """Keep core implementation details inside core, including module aliases."""
    violations = []
    for path in SRC_ROOT.rglob("*.py"):
        rel = path.relative_to(SRC_ROOT)
        if rel.parts[0] == "core":
            continue
        tree = ast.parse(path.read_text(), filename=str(path))
        modules = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                module = (node.module or "").removeprefix("barcodecnv.")
                if module == "barcodecnv":
                    modules.update(
                        a.asname or a.name for a in node.names if a.name == "core"
                    )
                if module != "core" and not module.startswith("core."):
                    continue
                for alias in node.names:
                    if alias.name.startswith("_") or alias.name == "*":
                        violations.append(f"{rel}:{node.lineno} imports {alias.name}")
                    if module in ("core", "core.numerics"):
                        modules.add(alias.asname or alias.name)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "barcodecnv.core" or alias.name.startswith(
                        "barcodecnv.core."
                    ):
                        modules.add(alias.asname or alias.name)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and node.attr.startswith("_")
                and ast.unparse(node.value) in modules
            ):
                violations.append(f"{rel}:{node.lineno} uses {node.attr}")
    assert not violations, "\n".join(violations)
