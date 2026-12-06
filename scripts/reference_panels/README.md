# Official BarcodeCNV Expression Reference Panels (`hg38`, GENCODE v44)

Reproducible builder scripts for BarcodeCNV's curated normal expression reference panels. Each release archive is a flat deterministic `.tar.gz` containing schema-1 `expression.h5` (gzip-compressed fractions), `profiles.tsv`, `panel.toml`, `SOURCES.md`, and `dataset.toml` (SHA-256 manifest covering all four files).

## Panel Catalog

| Panel ID | Coverage | Source Datasets (CC BY 4.0) | Assays Included |
| --- | --- | --- | --- |
| `b-cells-v2` | Normal B-lineage & plasma cells across tonsil, multi-organ tissues, and bone marrow (pro-B through plasma, 3' & 5') | `b-cells-v1` (Tabula Sapiens v2 + HCATonsilData 2.0) + Bone Marrow CHIP Atlas (`a43d1b30`) + Tabula Sapiens v2 5' B/plasma (`78b60b70`, excluding holdouts) | `10x` (various), `10x 3' v3`, `10x 3' v4` (GEM-X), `10x 5' v2` |
| `lung-epithelium-v1` | Normal human airway & alveolar epithelial cell types | Human Lung Cell Atlas Core (`688185ad`, Sikkema et al. *Nature Medicine* 2023) | `10x 3' v2`, `10x 3' v3`, `10x 5' v1`, `10x 5' v2` |
| `immune-v1` | Pan-immune leukocytes & bone marrow hematopoietic stem/progenitor/myeloid/lymphoid lineages (non-immune BM stromal/vascular niche excluded) | Tabula Sapiens v2 Immune (`78b60b70`, *Science* 2022) + Bone Marrow CHIP Atlas (`a43d1b30`) | `10x 3' v3`, `10x 5' v2`, `10x 3' v4` (GEM-X) |

All panels use **nuclear GENCODE v44 Ensembl IDs** (excluding `chrMT`) with HGNC gene symbols preserved in `expression.h5`.

## Reproducing Locally

Run inside the BarcodeCNV environment (streams one CZ CELLxGENE `.h5ad` at a time via disk-backed chunking and deletes each temporary `.h5ad` immediately after extraction):

```bash
python scripts/reference_panels/build_panels.py \
  --panels b-cells-v2 lung-epithelium-v1 immune-v1 \
  --out-dir scratch/panel_releases
```

Outputs per panel under `scratch/panel_releases/`:
- `<panel-id>/` — verified schema-1 panel directory
- `<panel-id>.tar.gz` — deterministic archive validated against `verify_panel_tarball()`
- `SHA256SUMS.txt` and `release_manifest.json` — SHA-256 digests and an `EXPRESSION_PANELS` snippet

## Hosting & Registration

Prebuilt archives are published on Zenodo ([`10.5281/zenodo.24891909`](https://zenodo.org/records/24891909)) and registered in `EXPRESSION_PANELS` inside `src/barcodecnv/prep/resources.py` (`b-cells-v2`, `lung-epithelium-v1`, `immune-v1`), so users can install them directly via:

```bash
barcodecnv setup --genome hg38 --expression-panel <panel-id>
```

For new panel releases:
1. Upload `<panel-id>.tar.gz` to Zenodo and publish a new version of the record.
2. Add or update the `(url, sha256)` entry in `EXPRESSION_PANELS` in `src/barcodecnv/prep/resources.py`.
