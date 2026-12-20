//! One bounded queue for the whole genome. The last worker on a chromosome
//! combines its arms, freeing the panel before the final output pass.
use super::{
    Options, Patterns, Result, Row, Site, count, panel,
    write::{self, Retained},
};
use rayon::prelude::*;
use rust_htslib::{
    bam::{self, Read},
    bcf,
};
use std::{
    cmp::Reverse,
    collections::{HashMap, HashSet},
    fs,
    ops::Range,
    path::Path,
    sync::{Arc, Mutex, OnceLock},
};

// Name, length and optional zero-based centromere cut from HG38_SPEC.
type Contig = (&'static str, i64, Option<i64>);

fn hg38(selected: &str) -> Result<Vec<Contig>> {
    let mut entries: Vec<Contig> = serde_json::from_str(include_str!("hg38.json"))?;
    let mut wanted = HashSet::new();
    for name in selected.split(',') {
        if name.is_empty() || !wanted.insert(name) {
            return Err("empty or repeated chromosome".into());
        }
    }
    entries.retain(|(name, _, _)| wanted.remove(name));
    if let Some(name) = wanted.iter().next() {
        return Err(format!("unsupported hg38 chromosome {name:?}").into());
    }
    Ok(entries)
}

struct Arm {
    start: i64,
    rows: Vec<Row>,
    patterns: Patterns,
}

struct Chromosome {
    name: &'static str,
    index: usize,
    tid: u32,
    sites: OnceLock<std::result::Result<Vec<Site>, String>>,
    // Whole chromosomes never wait. A split chromosome stores whichever
    // arm finishes first so its worker can immediately take the next task.
    pending: Option<Mutex<Option<Arm>>>,
}

impl Chromosome {
    fn scan(
        &self,
        bam: &Path,
        panel_path: &Path,
        ids: &HashMap<&str, usize>,
        range: Range<i64>,
        options: &Options,
    ) -> Result<Option<Retained>> {
        let sites = self
            .sites
            .get_or_init(|| panel(panel_path, self.name).map_err(|e| e.to_string()))
            .as_ref()
            .map_err(String::as_str)?;
        let mut patterns = Patterns::default();
        let start = range.start;
        let rows = count(bam, self.tid, ids, sites, range, &mut patterns, options)?;
        let mut arm = Arm {
            start,
            rows,
            patterns,
        };
        if let Some(pending) = &self.pending {
            let mut other = {
                let mut slot = pending.lock().unwrap();
                let Some(other) = slot.take() else {
                    *slot = Some(arm);
                    return Ok(None);
                };
                other
            };
            if other.start < arm.start {
                std::mem::swap(&mut arm, &mut other);
            }
            arm.rows.extend(other.rows);
            arm.patterns.append(other.patterns);
        }
        arm.patterns.project(&arm.rows, sites.len());
        Ok(Some(Retained {
            name: self.name.to_owned(),
            variants: arm.rows.iter().map(|r| sites[r.site]).collect(),
            rows: arm.rows,
            patterns: arm.patterns,
        }))
    }
}

/// Count selected hg38 chromosomes and publish the checkpoint in one rename.
pub fn run(
    bam: &Path,
    barcodes: &Path,
    panel: &Path,
    out: &Path,
    jobs: usize,
    selected: &str,
    options: &Options,
) -> Result<()> {
    if jobs == 0 {
        return Err("expected positive worker count".into());
    }
    if out.try_exists()? {
        return Err(format!("{} already exists", out.display()).into());
    }
    let barcodes = fs::read_to_string(barcodes)?;
    let mut cells: Vec<_> = barcodes.lines().collect();
    cells.sort_unstable();
    if cells.is_empty()
        || cells
            .iter()
            .any(|s| s.is_empty() || !s.is_ascii() || s.contains(char::is_whitespace))
        || cells.windows(2).any(|w| w[0] == w[1])
    {
        return Err("expected one unique, nonempty barcode per line".into());
    }
    let mut reader = bam::IndexedReader::from_path(bam)?;
    let stats = reader.index_stats()?;
    let mut tasks = Vec::new();
    for (index, (name, len, cut)) in hg38(selected)?.into_iter().enumerate() {
        // The panel and output use canonical names even for a bare BAM header.
        let header = reader.header();
        let tid = match (
            header.tid(name.as_bytes()),
            header.tid(name.trim_start_matches("chr").as_bytes()),
        ) {
            (Some(id), None) | (None, Some(id)) => id,
            (None, None) => return Err(format!("missing BAM contig {name}").into()),
            _ => return Err(format!("ambiguous BAM contig {name}").into()),
        };
        let (_, length, mapped, _) = stats[tid as usize];
        if i64::try_from(length)? != len {
            return Err(format!("unexpected hg38 length for {name}: {length}").into());
        }
        let chrom = Arc::new(Chromosome {
            name,
            index,
            tid,
            sites: OnceLock::new(),
            pending: cut.map(|_| Mutex::new(None)),
        });
        if let Some(mid) = cut {
            tasks.push((Reverse(mapped), Arc::clone(&chrom), 0..mid));
        }
        tasks.push((Reverse(mapped), chrom, cut.unwrap_or(0)..len));
    }
    drop(reader);
    tasks.sort_by_key(|task| task.0);
    let parent = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let work = tempfile::Builder::new()
        .prefix(".barcodecnv-")
        .tempdir_in(parent)?;
    // Older managed panels ship without an index. Keep shared resources
    // read-only, and build the index once for all workers without copying the VCF.
    let link = work.path().join("panel.vcf.gz");
    let panel = if panel.with_added_extension("tbi").is_file()
        || panel.with_added_extension("csi").is_file()
    {
        panel
    } else {
        std::os::unix::fs::symlink(panel.canonicalize()?, &link)?;
        bcf::index::build(&link, None, jobs.try_into()?, bcf::index::Type::Tbx)?;
        &link
    };
    let staged = work.path().join("output");
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(jobs.min(tasks.len()))
        .build()?;
    pool.install(|| -> Result<()> {
        let ids = cells.iter().enumerate().map(|(i, &cb)| (cb, i)).collect();
        let results = tasks
            .into_iter()
            .par_bridge()
            .map(|(_, chrom, range)| -> Result<_> {
                let result = chrom
                    .scan(bam, panel, &ids, range, options)
                    .map_err(|e| format!("{}: {e}", chrom.name))?;
                Ok(result.map(|data| (chrom.index, data)))
            })
            .collect::<Result<Vec<_>>>()?;
        drop(ids);
        let mut finished: Vec<_> = results.into_iter().flatten().collect();
        finished.sort_unstable_by_key(|(index, _)| *index);
        write::outputs(
            &staged,
            &cells,
            finished.into_iter().map(|(_, data)| data).collect(),
            options,
        )
    })?;
    fs::rename(staged, out)?;
    Ok(())
}
