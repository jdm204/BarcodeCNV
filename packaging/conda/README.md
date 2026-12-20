# Conda Release Maintenance

The personal Conda channel is hosted at `https://jdm204.github.io/BarcodeCNV/channel` (Linux x86_64, Python 3.13).

## Files

- `meta.yaml`: conda-build recipe reading version and Python dependencies from `../../pyproject.toml`, building `bcnv-allele-counter` with locked Cargo dependencies and runtime pins for `bcftools` and `openjdk`.
- `publish_channel.py`: merges newly built packages into the `conda-channel` branch without overwriting previously published archives.
- `test_publish_channel.py`: unit tests for immutable channel publishing (`python -m unittest discover -s packaging/conda -p 'test_*.py'`).
- `.github/workflows/conda-release.yml`: builds, tests inside a fresh channel environment, updates `conda-channel`, and deploys GitHub Pages.

## Publishing a Release

1. Push any `docs/` edits to `main` **first** in a separate push (if the version-bump push also triggers `Docs`, GitHub Pages will cache `pages_build_version = <SHA>` before the tag build adds the new `.conda` archive, causing the subsequent same-SHA `Conda release` Pages deploy to serve the stale `repodata.json`).
2. Update `pyproject.toml` and `uv.lock`, commit, push `main`, and verify CI passes.
3. Create and push an annotated `vMAJOR.MINOR.PATCH` tag matching `pyproject.toml`.
4. Follow the **Conda release** GitHub Actions workflow through the Pages deployment job and confirm `https://jdm204.github.io/BarcodeCNV/channel/linux-64/repodata.json` lists the new version.

GitHub Pages must use **GitHub Actions** as its source under repository Settings → Pages. Never merge the `conda-channel` branch into `main`; retaining it keeps older releases installable. Increment `build.number` in `meta.yaml` if rebuilding a packaging fix for an already published version.

## Local Build Check

Build from a clean archive so conda-build does not copy local virtual environments or caches:

```sh
conda create -n bcnv-build --override-channels -c conda-forge \
  python=3.13 conda-build conda-index
conda activate bcnv-build
stage=$(mktemp -d)
git archive v0.3.0 | tar -x -C "$stage"
mkdir -p "$stage/packaging/conda"
cp packaging/conda/meta.yaml "$stage/packaging/conda/meta.yaml"
CONDA_CHANNEL_PRIORITY=strict conda-build "$stage/packaging/conda" \
  --override-channels -c conda-forge -c bioconda --no-anaconda-upload
```
