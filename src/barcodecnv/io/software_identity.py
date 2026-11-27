"""Content-based software identity for editable checkouts and installed packages.

Relative source paths and bytes distinguish uncommitted edits without requiring
Git, and remain stable when a checkout is moved or committed unchanged. This is a
package-wide provenance identity; checkpoint compatibility is versioned separately.
Dependency versions describe the runtime, not a complete environment lockfile.
"""

import hashlib
import json
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

DEPENDENCIES = (
    "anndata",
    "numpy",
    "scipy",
    "numba",
    "llvmlite",
    "h5py",
    "pandas",
    "matplotlib",
)


def source_identity(root):
    """Hash every Python source, including relative names; ignore generated caches."""
    root = Path(root)
    files = {}
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.relative_to(root).parts:
            continue
        files[path.relative_to(root).as_posix()] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    if not files:
        raise ValueError("cannot identify BarcodeCNV software without package sources")
    payload = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return dict(sha256=hashlib.sha256(payload).hexdigest(), files=files)


def _version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_IMPORTED_SOURCE = source_identity(_PACKAGE_ROOT)


def software_identity():
    """Identify current on-disk package sources and runtime without path/mtime/Git noise.

    A process whose source files changed after import must restart: otherwise
    disk hashes could falsely label already-loaded code as the edited version.
    Missing distribution metadata is explicit.
    """
    source = source_identity(_PACKAGE_ROOT)
    if source != _IMPORTED_SOURCE:
        raise RuntimeError(
            "BarcodeCNV package sources changed since import; restart Python before preprocessing or saving artifacts"
        )
    return dict(
        schema="barcodecnv-software-v1",
        package_version=_version("barcodecnv"),
        source=source,
        runtime=dict(
            python=platform.python_version(),
            implementation=platform.python_implementation(),
            system=platform.system(),
            machine=platform.machine(),
            dependencies={name: _version(name) for name in DEPENDENCIES},
        ),
    )
