"""Development builds must be identifiable without version bumps or Git."""

import shutil

import pytest

from barcodecnv.io import software_identity as module


def test_source_identity_tracks_content_not_location_or_timestamp(tmp_path):
    package = tmp_path / "package"
    package.mkdir()
    (package / "__init__.py").write_text("VERSION = 1\n")
    (package / "nested").mkdir()
    code = package / "nested/operation.py"
    code.write_text("value = 1\n")
    original = module.source_identity(package)
    moved = tmp_path / "moved"
    shutil.copytree(package, moved)
    assert module.source_identity(moved) == original
    code.touch()
    (package / "__pycache__").mkdir()
    (package / "__pycache__/ignored.py").write_text("cache")
    (package / "README.md").write_text("docs")
    assert module.source_identity(package) == original
    code.write_text("value = 2\n")  # same length and same declared package version
    assert module.source_identity(package) != original
    code.write_text("value = 1\n")
    assert module.source_identity(package) == original
    code.rename(package / "nested/renamed.py")
    renamed = module.source_identity(package)
    assert renamed != original
    (package / "nested/new.py").write_text("value = 1\n")
    assert module.source_identity(package) != renamed
    code = package / "nested/new.py"
    code.unlink()
    assert module.source_identity(package) == renamed


def test_missing_sources_fail_closed(tmp_path):
    with pytest.raises(ValueError, match="without package sources"):
        module.source_identity(tmp_path)


def test_software_identity_includes_runtime_and_does_not_cache(monkeypatch):
    original = module.software_identity()
    assert original["package_version"]
    assert "io/software_identity.py" in original["source"]["files"]
    assert original["runtime"]["dependencies"]["numpy"]
    monkeypatch.setattr(
        module, "source_identity", lambda root: {"sha256": "edited", "files": {}}
    )
    with pytest.raises(RuntimeError, match="sources changed since import"):
        module.software_identity()
    monkeypatch.setattr(module, "source_identity", lambda root: original["source"])
    monkeypatch.setattr(module, "_version", lambda name: None)
    assert module.software_identity()["package_version"] is None


def test_package_exposes_version():
    import barcodecnv as bc

    assert "__version__" in bc.__all__
    assert bc.__version__ == module.software_identity()["package_version"]
