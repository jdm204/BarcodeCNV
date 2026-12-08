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
        "output",
        "calling",
        "grouping",
        "cells",
        "plotting",
        "stage_io",
        "api",
        "cli",
    },
    "calling": {"grouping", "cells"},
    "plotting": {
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


def _imported_subpackages(path: Path) -> list[tuple[int, str]]:
    rel = path.relative_to(SRC_ROOT)
    parts = list(rel.parts[:-1])
    tree = ast.parse(path.read_text(), filename=str(path))
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level > 0:
                up = node.level - 1
                base = parts[: len(parts) - up] if up <= len(parts) else []
                mod_parts = (node.module or "").split(".") if node.module else []
                target_parts = [p for p in (*base, *mod_parts) if p]
                if target_parts:
                    found.append((node.lineno, target_parts[0]))
            elif node.module and node.module.startswith("barcodecnv."):
                found.append((node.lineno, node.module.split(".")[1]))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "barcodecnv" or alias.name.startswith("barcodecnv."):
                    segs = alias.name.split(".")
                    if len(segs) > 1:
                        found.append((node.lineno, segs[1]))
    return found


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
