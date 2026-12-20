//! Keep observations distinct until rejected sites have been projected out.
//! Store tags and hits contiguously so retaining a genome of observations
//! does not require three heap allocations per alignment.
use super::{Result, Row};
use std::{io::Write, ops::Range};

type Hit = (usize, u8);
struct Observation {
    cell: usize,
    umi: Range<usize>,
    gene_end: usize,
    hits: Range<usize>,
}

impl Observation {
    fn molecule<'a>(&self, tags: &'a str) -> (usize, &'a str, &'a str) {
        (
            self.cell,
            &tags[self.umi.clone()],
            &tags[self.umi.end..self.gene_end],
        )
    }
}

#[derive(Default)]
pub struct Patterns {
    tags: String,
    hits: Vec<Hit>,
    reads: Vec<Observation>,
}

impl Patterns {
    pub fn add(&mut self, cell: usize, umi: &str, gene: &str, pattern: &[Hit]) {
        let start = self.tags.len();
        self.tags.push_str(umi);
        let umi = start..self.tags.len();
        self.tags.push_str(gene);
        let first = self.hits.len();
        self.hits.extend_from_slice(pattern);
        self.reads.push(Observation {
            cell,
            umi,
            gene_end: self.tags.len(),
            hits: first..self.hits.len(),
        });
    }

    pub fn append(&mut self, mut other: Self) {
        for r in &mut other.reads {
            r.umi.start += self.tags.len();
            r.umi.end += self.tags.len();
            r.gene_end += self.tags.len();
            r.hits.start += self.hits.len();
            r.hits.end += self.hits.len();
        }
        self.tags.push_str(&other.tags);
        self.hits.append(&mut other.hits);
        self.reads.append(&mut other.reads);
    }

    pub fn project(&mut self, rows: &[Row], site_count: usize) {
        let mut row_for = vec![None; site_count];
        for (i, row) in rows.iter().enumerate() {
            row_for[row.site] = Some(i);
        }
        let Self { tags, hits, reads } = self;
        // Each alignment owns a disjoint slice. Compact retained hits into
        // the front of that slice, preserving query order through splices.
        reads.retain_mut(|r| {
            let mut end = r.hits.start;
            for i in r.hits.clone() {
                let (site, allele) = hits[i];
                if let Some(row) = row_for[site] {
                    hits[end] = (row, allele);
                    end += 1;
                }
            }
            r.hits.end = end;
            !r.hits.is_empty()
        });
        let key = |r: &Observation| (r.molecule(tags), &hits[r.hits.clone()]);
        reads.sort_unstable_by(|a, b| key(a).cmp(&key(b)));
        reads.dedup_by(|a, b| key(a) == key(b));
    }

    // Store one hit per column entry. Boundaries start a cell/UMI (3),
    // a gene (2), another alignment (1), or continue that alignment (0).
    pub fn emit(&self, out: &mut dyn Write, chrom: &str, offset: usize) -> Result<()> {
        let n: usize = self.reads.iter().map(|r| r.hits.len()).sum();
        let mut tags = Vec::new();
        let mut start = Vec::with_capacity(n);
        let mut previous = None;
        for read in &self.reads {
            let key @ (cell, umi, gene) = read.molecule(&self.tags);
            let boundary = match previous {
                Some(k) if k == key => 1,
                Some((c, u, _)) if (cell, umi) == (c, u) => 2,
                _ => 3,
            };
            if boundary >= 2 {
                if !umi
                    .bytes()
                    .chain(gene.bytes())
                    .all(|b| (32..=126).contains(&b))
                {
                    return Err(
                        format!("{chrom}: UMI and GX tags must contain printable ASCII").into(),
                    );
                }
                writeln!(tags, "{umi}\t{gene}")?;
            }
            previous = Some(key);
            start.push(boundary);
            start.resize(start.len() + read.hits.len() - 1, 0);
        }
        writeln!(out, "{chrom}\t{n}\t{}", tags.len())?;
        out.write_all(&start)?;
        for read in &self.reads {
            let cell = u32::try_from(read.cell)?.to_le_bytes();
            for _ in read.hits.clone() {
                out.write_all(&cell)?;
            }
        }
        for read in &self.reads {
            for &(row, allele) in &self.hits[read.hits.clone()] {
                let hit = u32::try_from(row + offset)?
                    .checked_mul(2)
                    .ok_or("too many variant rows")?
                    + u32::from(allele);
                out.write_all(&hit.to_le_bytes())?;
            }
        }
        out.write_all(&tags)?;
        Ok(())
    }
}
