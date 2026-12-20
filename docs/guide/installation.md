# Installation and Setup

BarcodeCNV supports **Linux x86_64** with **Python 3.13** on human and mouse datasets.

Choose **expression-only (`--evidence counts`)** if you only have a UMI count matrix or `.h5ad` file, or **dual (`--evidence dual`)** for human GRCh38 data if you also have an indexed Cell Ranger BAM and want allele-specific copy numbers (gains, losses, and copy-neutral LOH).

---

## 1. Install BarcodeCNV

Pick one installation route.

### Conda / Mamba (recommended for dual mode)

The Conda recipe includes `bcnv-allele-counter` in the `barcodecnv` package and installs `bcftools` and OpenJDK from conda-forge and Bioconda:

```sh
conda create -n barcodecnv --override-channels --strict-channel-priority \
  -c https://jdm204.github.io/BarcodeCNV/channel \
  -c conda-forge -c bioconda barcodecnv
conda activate barcodecnv
```

*(For Mamba, replace `conda` with `mamba`. To pin a release, replace `barcodecnv` in the install command with `barcodecnv=<version>`.)*

### Pixi

Installs the same package globally without needing to activate an environment:

```sh
pixi global install \
  -c https://jdm204.github.io/BarcodeCNV/channel \
  -c conda-forge -c bioconda barcodecnv
```

### uv (directly from GitHub)

Installs the Python package into an isolated tool environment; `barcodecnv setup` will install bcftools and Java for dual mode into a private cache if they are not already on `PATH`:

```sh
uv tool install --python 3.13 \
  "git+https://github.com/jdm204/BarcodeCNV.git"
```

If `uv` reports that its tool directory is missing from `PATH`, run `uv tool update-shell` and open a new shell.

### Rust counter for source installs

BAM counting requires `bcnv-allele-counter`. The Conda and Pixi builds include it.
You can run counts-only workflows, load a prepared HDF5 dataset or provide
a phased allele TSV with `--alleles` without installing the counter.
For a Python installation from GitHub, build from the same revision using
Rust 1.91 or newer, a C compiler, CMake and libclang. From the repository root run

```sh
cargo build --manifest-path native/Cargo.toml --release --locked
export PATH="$PWD/native/target/release:$PATH"
```

For editable installs Python finds the release build in the checkout directly.
If you set `Resources.tools["bcnv-allele-counter"]`, it must point to an
executable file. Remove the setting to restore automatic discovery.
The counter is part of BarcodeCNV and is separate from the external tools
managed by `barcodecnv setup`. See `native/README.md` for validation commands.

### HPC and Shared-Cluster Tips

- **Keep environments and resources off `$HOME`:** use `mamba create -p /path/to/project/envs/barcodecnv ...` (or set `PIXI_HOME` / `PIXI_CACHE_DIR` on the same mount so Pixi hardlinks packages) and `export BARCODECNV_RESOURCE_DIR=/path/to/project/barcodecnv-resources` before running `barcodecnv setup` (dual mode needs ~10–12 GB on disk).
- **Run `barcodecnv setup` on a login or data-transfer node** where outbound internet is available; compute jobs run completely offline using `BARCODECNV_RESOURCE_DIR`. Pass `--tools path` with Conda/Pixi installs to verify the bundled native tools are used directly.
- **In batch job scripts:** export `BARCODECNV_RESOURCE_DIR`, set `OPENBLAS_NUM_THREADS=1` when using `--threads`, and optionally point `NUMBA_CACHE_DIR=/tmp/$USER/numba-cache` to node-local scratch.

---

## 2. Provision Reference Resources (`barcodecnv setup`)

`barcodecnv setup` downloads resources into a shared cache (`~/.local/share/barcodecnv` by default). Preprocessing can run setup automatically when required managed resources are missing. This includes adding dual resources to a counts-only cache. BarcodeCNV respects explicitly supplied resource paths.

For offline or parallel jobs, run setup once on a machine with internet access before starting the workers. Use the same cache, assembly, evidence mode and chromosome set for setup and analysis. BAM jobs also need the [Rust counter](#rust-counter-for-source-installs) in the analysis environment.

### Expression-only (`counts`)

Run the command for the assembly used to quantify your reads. Each downloads only its GENCODE gene annotation. The default is human `hg38`.

```sh
barcodecnv setup --evidence counts --genome hg38  # Human GRCh38, GENCODE v44
barcodecnv setup --evidence counts --genome mm10  # Mouse GRCm38, GENCODE M25
barcodecnv setup --evidence counts --genome mm39  # Mouse GRCm39, GENCODE M39
```

For [mouse counts](inputs-and-preprocessing.md#mouse-counts), repeat the assembly flag when running `preprocess`, `run` or `collect-cells`. Installing a mouse annotation leaves the default genome unchanged.

### Dual evidence (human hg38 only)

Adds the common SNP catalogue, GRCh38 genetic maps, pre-converted 1000 Genomes high-coverage Beagle `bref3` phasing panels (chromosomes 1–22 and X non-PAR, ~9.4 GB from Zenodo DOI `10.5281/zenodo.24837692`), Beagle 5.5, and external tools (`bcftools` and Java):

```sh
barcodecnv setup --evidence dual --genome hg38
```

> **Download size & disk space:** Full dual setup downloads **~9.5 GB** of SHA-256-verified pre-converted `.bref3` panels directly (no local VCF conversion required; allow ~10–12 GB free disk space). Pass `--panel-source ebi` if you prefer to download the ~32.4 GB upstream 1000 Genomes VCFs from EBI and convert them locally with `bcftools` + `bref3.jar`.

### Optional normal expression panels (human hg38 only)

When you do not pass an external reference, BarcodeCNV defaults to a **cohort self-reference**. To also install curated `hg38` normal expression panels from Zenodo ([`10.5281/zenodo.24891909`](https://zenodo.org/records/24891909)):

```sh
barcodecnv setup --evidence dual --genome hg38 --expression-panel b-cells-v2
```

Available panels: `b-cells-v2` (normal B-lineage & plasma cells, 3' and 5'), `lung-epithelium-v1` (HLCA normal lung epithelium), and `immune-v1` (pan-immune & bone marrow hematopoietic lineages). Installing a panel registers it under `expression_panels` so you can request `--reference-panel <name>` explicitly.

---

## 3. Useful Setup Options

```sh
# Preview every URL, destination path, and tool check without writing anything
barcodecnv setup --evidence dual --dry-run

# Quick smoke test on a single chromosome in a custom cache directory
barcodecnv setup --evidence dual --chromosomes 22 --resource-dir /scratch/barcodecnv-cache

# Fill in the remaining chromosomes later (verified files are reused)
barcodecnv setup --evidence dual --resource-dir /scratch/barcodecnv-cache

# Control native tool sourcing (default: auto = use PATH if all 3 tools exist, else install private env)
barcodecnv setup --evidence dual --tools path      # require bcftools and java on PATH
barcodecnv setup --evidence dual --tools managed   # always install private micromamba env (Linux x86_64)
```

### What `setup` downloads

| Resource                             | Used for                       | Source                                                                      |
|--------------------------------------|--------------------------------|-----------------------------------------------------------------------------|
| Gene coordinates                     | Counts & dual                  | GENCODE v44 (hg38), M25 (mm10) or M39 (mm39) |
| Common SNP catalogue                 | Dual                           | Native GRCh38 1000G high-coverage (3,202 samples, `20220422`), biallelic, MAF >= 1%, chrX non-PAR via Zenodo (`10.5281/zenodo.25424488`) |
| Genetic maps                         | Dual                           | Beagle PLINK GRCh38 maps                                                    |
| Phasing panel                        | Dual                           | Pre-converted 1000G high-coverage (3,202 samples, `20220422`) `.bref3` via Zenodo (`10.5281/zenodo.24837692`), or raw EBI VCFs via `--panel-source ebi` |
| Phasing engine                       | Dual                           | Beagle 5.5 (`27Feb25.75f`)                                                  |
| Normal expression panel *(optional)* | `--reference-panel b-cells-v2` | Built-in `hg38` normal panels (`b-cells-v2`, `lung-epithelium-v1`, `immune-v1`) via Zenodo (`10.5281/zenodo.24891909`) |

All downloads are verified by SHA-256 / upstream MD5 checksums before publishing, and interrupted downloads resume automatically when supported by the server.

---

## 4. Cache Location and Config Discovery

Setup writes a relocatable `<genome>/config.json` for each assembly inside your cache directory (you can move or container-mount the cache directory without rewriting paths).

When you run `preprocess`, `run`, or `collect-cells`, BarcodeCNV looks for `config.json` in this order:

1. Explicit `--config /path/to/config.json`
2. Environment variable `BARCODECNV_PREPROCESS_CONFIG`
3. `./.preprocessing/config.json` in the current working directory (or source checkout)
4. Default shared cache: `$XDG_DATA_HOME/barcodecnv/<genome>/config.json` (or `~/.local/share/barcodecnv/<genome>/config.json`, overridable via `BARCODECNV_RESOURCE_DIR`)

**Checking the SNP catalogue.** Preprocessing reuses a complete configuration without comparing its SNP file to the package default. For reproducible human BAM runs, check `resources.snp_vcf` in the selected `config.json`. The default file is `1kGP_HC.SNP_MAF1e2.chr1toX.hg38.vcf.gz`. Run `barcodecnv setup --evidence dual --genome hg38` to provision the default assets in the managed cache. Use `--resource-dir` for a custom cache root and select its `hg38/config.json` with `--config` when running preprocessing. A supplied `--snp-vcf` takes precedence for that run.

If an existing config points to a different assembly, select the matching file explicitly, for example `--genome mm10 --config ~/.local/share/barcodecnv/mm10/config.json`.

---

## Next

- [Inputs and Preprocessing](inputs-and-preprocessing.md) — format your count matrix, `cells.tsv`, BAM, and reference choice.
- [Running and Reading Outputs](running-and-outputs.md) — run inference and interpret `groups.tsv`, `calls/events.tsv`, `clone_states/clone_states.tsv`, and the plots.
