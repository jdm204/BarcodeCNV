//! Count distinct cell/UMI observations and collect same-alignment patterns.
mod patterns;
mod schedule;
mod write;
use patterns::Patterns;
pub use schedule::run;

use crate::{
    Options, Result,
    panel::{Site, panel},
};
use rust_htslib::{
    bam::{self, Read, record::Aux},
    htslib,
};
use std::{
    collections::{BTreeMap, HashMap},
    ops::Range,
    path::Path,
};

// The duplicate bit is not a molecule identifier. Collapse by cell and UMI.
const EXCLUDE: u16 = (htslib::BAM_FUNMAP | htslib::BAM_FSECONDARY | htslib::BAM_FQCFAIL) as u16;
const PATTERN_MIN_BASEQ: u8 = 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Allele {
    Ref,
    Alt,
    Other,
}

#[derive(Default, Debug)]
struct Counts {
    alt: usize,
    depth: usize,
    other: usize,
}

impl Counts {
    fn add(&mut self, allele: Allele) {
        match allele {
            Allele::Ref => self.depth += 1,
            Allele::Alt => {
                self.alt += 1;
                self.depth += 1;
            }
            Allele::Other => self.other += 1,
        }
    }
}

struct Row {
    site: usize,
    total: Counts,
    cells: Vec<(usize, Counts)>,
}

type Molecules = HashMap<(usize, Box<str>), Allele>;

#[derive(Default)]
struct Counter {
    active: BTreeMap<usize, Molecules>,
    rows: Vec<Row>,
}

impl Counter {
    fn observe(&mut self, site: usize, cell: usize, umi: &str, allele: Allele) {
        // Input order breaks ties. Gene, read quality and strand are not keys.
        self.active
            .entry(site)
            .or_default()
            .entry((cell, umi.into()))
            .or_insert(allele);
    }

    // A later alignment cannot reach a site before its start. Spliced reads
    // may already have contributed observations far ahead of that point.
    fn finish_before(&mut self, first: usize, min_site_umis: usize) {
        while self
            .active
            .first_key_value()
            .is_some_and(|(&idx, _)| idx < first)
        {
            let (site, molecules) = self.active.pop_first().unwrap();
            if molecules.len() < min_site_umis {
                continue;
            }
            let mut total = Counts::default();
            let mut cells = BTreeMap::<usize, Counts>::new();
            for ((cell, _), allele) in molecules {
                cells.entry(cell).or_default().add(allele);
                total.add(allele);
            }
            self.rows.push(Row {
                site,
                total,
                cells: cells.into_iter().collect(),
            });
        }
    }
}

fn tag<'a>(record: &'a bam::Record, name: &[u8]) -> Option<&'a str> {
    if let Ok(Aux::String(s)) = record.aux(name) {
        Some(s)
    } else {
        None
    }
}

fn aligned_len(cigar: &[u32]) -> usize {
    cigar
        .iter()
        .filter(|&&op| {
            matches!(
                op & htslib::BAM_CIGAR_MASK,
                htslib::BAM_CMATCH | htslib::BAM_CEQUAL | htslib::BAM_CDIFF
            )
        })
        .map(|op| (op >> htslib::BAM_CIGAR_SHIFT) as usize)
        .sum()
}

// Visit aligned bases only. The query and reference coordinates diverge on
// insertions, deletions, introns and clipping.
fn visit(
    record: &bam::Record,
    sites: &[Site],
    mut idx: usize,
    mut observe: impl FnMut(usize, usize, Allele),
) -> Result<()> {
    let mut pos = record.pos();
    let mut q = 0;
    let seq = record.seq();
    for &word in record.raw_cigar() {
        let len = word >> htslib::BAM_CIGAR_SHIFT;
        match word & htslib::BAM_CIGAR_MASK {
            htslib::BAM_CMATCH | htslib::BAM_CEQUAL | htslib::BAM_CDIFF => {
                if sites.get(idx).is_some_and(|s| i64::from(s.pos) < pos) {
                    idx += sites[idx..].partition_point(|s| i64::from(s.pos) < pos);
                }
                let end = pos + i64::from(len);
                while let Some(site) = sites.get(idx) {
                    if i64::from(site.pos) >= end {
                        break;
                    }
                    let query = q + (i64::from(site.pos) - pos) as usize;
                    if query >= seq.len() {
                        return Err("CIGAR extends beyond sequence".into());
                    }
                    let allele = match seq[query] {
                        b if b == site.reference => Allele::Ref,
                        b if b == site.alt => Allele::Alt,
                        _ => Allele::Other,
                    };
                    observe(idx, query, allele);
                    idx += 1;
                }
                pos = end;
                q += len as usize;
            }
            htslib::BAM_CDEL | htslib::BAM_CREF_SKIP => pos += i64::from(len),
            htslib::BAM_CINS | htslib::BAM_CSOFT_CLIP => q += len as usize,
            htslib::BAM_CHARD_CLIP | htslib::BAM_CPAD => {}
            _ => return Err("unsupported CIGAR operation".into()),
        }
    }
    Ok(())
}

fn count(
    path: &Path,
    tid: u32,
    ids: &HashMap<&str, usize>,
    sites: &[Site],
    region: Range<i64>,
    patterns: &mut Patterns,
    options: &Options,
) -> Result<Vec<Row>> {
    let mut reader = bam::IndexedReader::from_path(path)?;
    reader.fetch((tid, region.start, region.end))?;
    let boundary = |pos| sites.partition_point(|s| i64::from(s.pos) < pos);
    let owned = boundary(region.start)..boundary(region.end);
    let mut record = bam::Record::new();
    let mut counter = Counter::default();
    let mut first = 0;
    let mut previous = -1;
    let mut pattern = Vec::new();
    while let Some(result) = reader.read(&mut record) {
        result?;
        if record.mapq() < options.min_mapq
            || record.flags() & EXCLUDE != 0
            || (record.is_paired() && !record.is_proper_pair())
            || record.seq_len() == 0
        {
            continue;
        }
        let pos = record.pos();
        if pos < previous {
            return Err("unsorted BAM".into());
        }
        previous = pos;
        while first < sites.len() && i64::from(sites[first].pos) < pos {
            first += 1;
        }
        counter.finish_before(first, options.min_site_umis);
        let Some(site) = sites.get(first) else { break };
        // SAFETY: bam_endpos reads the live record without mutating it.
        if i64::from(site.pos) >= unsafe { htslib::bam_endpos(record.inner()) } {
            continue;
        }
        let Some(&cell) = tag(&record, &options.cell_tag).and_then(|cb| ids.get(cb)) else {
            continue;
        };
        let Some(umi) = tag(&record, &options.umi_tag) else {
            continue;
        };
        let countable = aligned_len(record.raw_cigar()) >= options.min_read_length;
        // Indexed queries include overlapping alignments. Count each SNP
        // only in its own interval, but keep the entire pattern (even over
        // a long splice) in the interval that owns the alignment start.
        let physical = region.contains(&pos)
            && !record.is_supplementary()
            && !umi.is_empty()
            && record.seq_len() >= options.min_read_length;
        if !countable && !physical {
            continue;
        }
        pattern.clear();
        visit(&record, sites, first, |idx, query, allele| {
            if countable && owned.contains(&idx) {
                counter.observe(idx, cell, umi, allele);
            }
            // BAM uses 255 for missing quality. Test the observed base itself.
            if physical
                && allele != Allele::Other
                && (PATTERN_MIN_BASEQ..255).contains(&record.qual()[query])
            {
                pattern.push((idx, u8::from(allele == Allele::Alt)));
            }
        })?;
        if !pattern.is_empty() {
            patterns.add(cell, umi, tag(&record, b"GX").unwrap_or(""), &pattern)?;
        }
    }
    counter.finish_before(sites.len(), options.min_site_umis);
    Ok(counter.rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_allele_per_cell_site_and_umi_wins() {
        let mut counts = Counter::default();
        counts.observe(0, 2, "AA", Allele::Other);
        counts.observe(0, 2, "AA", Allele::Alt);
        counts.observe(0, 2, "AA", Allele::Alt);
        counts.observe(0, 3, "AA", Allele::Ref);
        counts.observe(1, 2, "AA", Allele::Alt);
        counts.observe(1, 2, "CC", Allele::Ref);
        counts.finish_before(2, 2);
        assert_eq!(counts.rows.len(), 2);
        let a = &counts.rows[0];
        assert_eq!((a.total.alt, a.total.depth, a.total.other), (0, 1, 1));
        assert_eq!(a.cells[0].1.other, 1);
        assert_eq!(a.cells[1].1.depth, 1);
        let b = &counts.rows[1].total;
        assert_eq!((b.alt, b.depth, b.other), (1, 2, 0));
    }

    #[test]
    fn distant_splice_stays_active_and_singletons_drop() {
        let mut counts = Counter::default();
        counts.observe(0, 0, "AA", Allele::Ref);
        counts.observe(0, 0, "AA", Allele::Ref);
        counts.observe(10, 0, "CC", Allele::Other);
        counts.finish_before(1, 2);
        assert!(counts.rows.is_empty());
        counts.observe(4, 0, "AA", Allele::Alt);
        counts.observe(4, 0, "GG", Allele::Alt);
        counts.finish_before(10, 2);
        counts.observe(10, 0, "TT", Allele::Other);
        counts.finish_before(11, 2);
        assert_eq!(
            counts.rows.iter().map(|r| r.site).collect::<Vec<_>>(),
            [4, 10]
        );
        assert_eq!(counts.rows[1].total.depth, 0);
        assert_eq!(counts.rows[1].total.other, 2);
        assert!(counts.active.is_empty());
    }

    #[test]
    fn aligned_length_excludes_clipping_insertions_deletions_and_skips() {
        let ops = bam::record::CigarString::try_from("4S10M2I1=2D100N19X3H").unwrap();
        let mut read = bam::Record::new();
        read.set(b"test", Some(&ops), &[b'A'; 36], &[40; 36]);
        assert_eq!(aligned_len(read.raw_cigar()), 30);
    }
}
