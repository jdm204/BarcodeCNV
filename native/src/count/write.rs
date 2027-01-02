use super::{Counts, Options, Patterns, Result, Row, Site, patterns::PackedPatterns};
use flate2::{Compression, write::GzEncoder};
use rayon::prelude::*;
use rust_htslib::bgzf;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
};

const PATTERNS: &str = "patterns.bin.gz";
const COUNTS: &str = "counts.bin.gz";
const VCF: &str = "sites.vcf.gz";

fn start_file(dir: &Path, name: &str, meta: serde_json::Value) -> Result<BufWriter<File>> {
    let mut file = BufWriter::new(File::create(dir.join(name))?);
    file.write_all(&gzip(|out| Ok(writeln!(out, "{meta}")?))?)?;
    Ok(file)
}

fn gzip(write: impl FnOnce(&mut dyn Write) -> Result<()>) -> Result<Vec<u8>> {
    let mut gzip = GzEncoder::new(Vec::new(), Compression::new(3));
    {
        let mut buffered = BufWriter::with_capacity(128 * 1024, &mut gzip);
        write(&mut buffered)?;
        buffered.flush()?;
    }
    Ok(gzip.finish()?)
}

// Counts use chromosome-local rows and can be compressed immediately.
// Only the pattern stream needs global row offsets from the completed catalogue.
pub(super) struct Retained {
    name: String,
    variants: Vec<(Site, Counts)>,
    matrix: Vec<u8>,
    patterns: PackedPatterns,
}

impl Retained {
    pub(super) fn encode(
        name: &str,
        sites: &[Site],
        rows: Vec<Row>,
        patterns: Patterns,
    ) -> Result<Self> {
        let patterns = patterns.pack(name)?;
        let matrix = gzip(|out| write_counts(&rows, out))?;
        let variants = rows
            .into_iter()
            .map(|row| (sites[row.site], row.total))
            .collect();
        Ok(Self {
            name: name.to_owned(),
            variants,
            matrix,
            patterns,
        })
    }

    fn catalogue(&self, vcf: &mut impl Write, digest: &mut Sha256) -> Result<()> {
        let mut key = String::new();
        for (site, c) in &self.variants {
            use std::fmt::Write as _;
            let (chrom, pos, r, a) = (
                &self.name,
                site.pos + 1,
                char::from(site.reference),
                char::from(site.alt),
            );
            key.clear();
            writeln!(key, "{chrom}\t{pos}\t{r}\t{a}")?;
            digest.update(key.as_bytes());
            writeln!(
                vcf,
                "{chrom}\t{pos}\t.\t{r}\t{a}\t.\tPASS\tAD={};DP={};OTH={}",
                c.alt, c.depth, c.other
            )?;
        }
        Ok(())
    }
}

// One shared sparse axis. Compress like values together, including the
// long runs of zeros and ones in the three count columns.
fn write_counts(rows: &[Row], out: &mut dyn Write) -> Result<()> {
    let n: usize = rows.iter().map(|r| r.cells.len()).sum();
    writeln!(out, "{}\t{n}", rows.len())?;
    for row in rows {
        out.write_all(&u32::try_from(row.cells.len())?.to_le_bytes())?;
    }
    let entries = || rows.iter().flat_map(|row| &row.cells);
    for field in 0..4 {
        for (cell, c) in entries() {
            let value = [*cell, c.depth - c.alt, c.alt, c.other][field];
            out.write_all(&u32::try_from(value)?.to_le_bytes())?;
        }
    }
    Ok(())
}

pub(super) fn outputs(
    dir: &Path,
    cells: &[&str],
    chroms: Vec<Retained>,
    options: &Options,
) -> Result<()> {
    use serde_json::json;
    fs::create_dir(dir)?;
    let mut vcf = BufWriter::new(bgzf::Writer::from_path(dir.join(VCF))?);
    writeln!(
        vcf,
        "##fileformat=VCFv4.2\n##source={}",
        env!("CARGO_PKG_NAME")
    )?;
    for chrom in &chroms {
        writeln!(vcf, "##contig=<ID={}>", chrom.name)?;
    }
    for (tag, desc) in [("AD", "ALT"), ("DP", "REF and ALT"), ("OTH", "other bases")] {
        writeln!(
            vcf,
            "##INFO=<ID={tag},Number=1,Type=Integer,Description=\"UMIs supporting {desc}\">"
        )?;
    }
    writeln!(vcf, "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO")?;
    let mut digest = Sha256::new();
    let mut offsets = Vec::new();
    let mut rows = 0usize;
    for chrom in &chroms {
        offsets.push(rows);
        rows = rows
            .checked_add(chrom.variants.len())
            .ok_or("row overflow")?;
        chrom.catalogue(&mut vcf, &mut digest)?;
    }
    vcf.flush()?;
    drop(vcf);
    let mut names = chroms.iter().map(|c| c.name.as_str()).collect::<Vec<_>>();
    names.sort_unstable();
    let mut patterns = start_file(
        dir,
        PATTERNS,
        json!({
            "schema":"same-alignment-v2",
            "catalogue_sha256":format!("{:x}",digest.finalize()),
            "cells_sha256":format!("{:x}",Sha256::digest(serde_json::to_vec(cells)?)),
            "chromosomes":names,
            "cell_tag":std::str::from_utf8(&options.cell_tag)?,
            "umi_tag":std::str::from_utf8(&options.umi_tag)?,
            "min_baseq":super::PATTERN_MIN_BASEQ, "min_mapq":options.min_mapq,
            "min_length":options.min_read_length, "count_orphan":false,
            "exclude_flags":super::EXCLUDE | rust_htslib::htslib::BAM_FSUPPLEMENTARY as u16,
            "include_flags":0,
        }),
    )?;
    let mut counts = start_file(
        dir,
        COUNTS,
        json!({
            "schema":"sparse-counts-v1", "cells":cells, "rows":rows,
        }),
    )?;
    let parts = chroms
        .into_par_iter()
        .zip(offsets)
        .map(|(c, offset)| {
            let patterns = gzip(|out| c.patterns.emit(out, &c.name, offset))?;
            Ok((c.matrix, patterns))
        })
        .collect::<Result<Vec<_>>>()?;
    for (matrix, block) in parts {
        counts.write_all(&matrix)?;
        patterns.write_all(&block)?;
    }
    counts.flush()?;
    patterns.flush()?;
    Ok(())
}
