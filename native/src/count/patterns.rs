//! Keep observations distinct until rejected sites have been projected out.
//! Pack each completed chromosome before retaining it for the final merge.
use super::{Result, Row};
use std::{collections::HashMap, io::Write, ops::Range};

// Only the arena offsets grow with the number of alignments. Keep them
// pointer-sized even on chromosomes with more than 4 GiB of observations.
struct Observation {
    cell: u32,
    gene: u32,
    umi_start: usize,
    umi_len: u32,
    hit_start: usize,
    hit_count: u32,
}

impl Observation {
    fn hits(&self) -> Range<usize> {
        self.hit_start..self.hit_start + self.hit_count as usize
    }

    fn molecule<'a>(&self, umis: &'a str, genes: &'a [String]) -> (u32, &'a str, &'a str) {
        (
            self.cell,
            &umis[self.umi_start..self.umi_start + self.umi_len as usize],
            &genes[self.gene as usize],
        )
    }
}

#[derive(Default)]
pub struct Patterns {
    umis: String,
    genes: Vec<String>,
    gene_ids: HashMap<String, u32>,
    hits: Vec<u32>,
    reads: Vec<Observation>,
}

impl Patterns {
    fn gene_id(&mut self, gene: &str) -> Result<u32> {
        if let Some(&id) = self.gene_ids.get(gene) {
            return Ok(id);
        }
        let id = u32::try_from(self.genes.len())?;
        self.genes.push(gene.to_owned());
        self.gene_ids.insert(gene.to_owned(), id);
        Ok(id)
    }

    pub fn add(
        &mut self,
        cell: usize,
        umi: &str,
        gene: &str,
        pattern: &[(usize, u8)],
    ) -> Result<()> {
        let read = Observation {
            cell: u32::try_from(cell)?,
            gene: self.gene_id(gene)?,
            umi_start: self.umis.len(),
            umi_len: u32::try_from(umi.len())?,
            hit_start: self.hits.len(),
            hit_count: u32::try_from(pattern.len())?,
        };
        self.umis.push_str(umi);
        // The low bit stores the allele, so integer order is (site, allele) order.
        for &(site, allele) in pattern {
            let base = u32::try_from(site)?
                .checked_mul(2)
                .ok_or("too many panel sites")?;
            self.hits.push(base + u32::from(allele));
        }
        self.reads.push(read);
        Ok(())
    }

    pub fn append(&mut self, mut other: Self) -> Result<()> {
        let ids = other
            .genes
            .iter()
            .map(|g| self.gene_id(g))
            .collect::<Result<Vec<_>>>()?;
        for r in &mut other.reads {
            r.gene = ids[r.gene as usize];
            r.umi_start += self.umis.len();
            r.hit_start += self.hits.len();
        }
        self.umis.push_str(&other.umis);
        self.hits.append(&mut other.hits);
        self.reads.append(&mut other.reads);
        Ok(())
    }

    pub fn project(&mut self, rows: &[Row], site_count: usize) {
        let mut row_for = vec![None; site_count];
        for (i, row) in rows.iter().enumerate() {
            row_for[row.site] = Some(i);
        }
        let Self {
            umis,
            genes,
            hits,
            reads,
            ..
        } = self;
        // Retained rows are a sorted subset of panel sites, so their indices
        // fit in the same high bits. Keep the original within-read order.
        reads.retain_mut(|r| {
            let mut kept = 0;
            for i in r.hits() {
                let hit = hits[i];
                if let Some(row) = row_for[(hit >> 1) as usize] {
                    hits[r.hit_start + kept as usize] = ((row as u32) << 1) | (hit & 1);
                    kept += 1;
                }
            }
            r.hit_count = kept;
            kept != 0
        });
        let key = |r: &Observation| (r.molecule(umis, genes), &hits[r.hits()]);
        reads.sort_unstable_by(|a, b| key(a).cmp(&key(b)));
        reads.dedup_by(|a, b| key(a) == key(b));
    }

    // Store one hit per column entry. Boundaries start a cell/UMI (3),
    // a gene (2), another alignment (1), or continue that alignment (0).
    pub fn pack(self, chrom: &str) -> Result<PackedPatterns> {
        let n: usize = self.reads.iter().map(|r| r.hits().len()).sum();
        let mut tags = Vec::new();
        let mut start = Vec::with_capacity(n);
        let mut cells = Vec::with_capacity(n);
        let mut hits = Vec::with_capacity(n);
        let mut previous = None;
        for read in &self.reads {
            let key @ (cell, umi, gene) = read.molecule(&self.umis, &self.genes);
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
            start.resize(start.len() + read.hits().len() - 1, 0);
            cells.resize(start.len(), cell);
            hits.extend_from_slice(&self.hits[read.hits()]);
        }
        Ok(PackedPatterns {
            start,
            cells,
            hits,
            tags,
        })
    }
}

// Only the row offset depends on earlier chromosomes. Drop the alignment
// buffers as soon as this chromosome has been projected and deduplicated.
pub(super) struct PackedPatterns {
    start: Vec<u8>,
    cells: Vec<u32>,
    hits: Vec<u32>,
    tags: Vec<u8>,
}

impl PackedPatterns {
    pub fn emit(&self, out: &mut dyn Write, chrom: &str, offset: usize) -> Result<()> {
        writeln!(out, "{chrom}\t{}\t{}", self.hits.len(), self.tags.len())?;
        out.write_all(&self.start)?;
        for cell in &self.cells {
            out.write_all(&cell.to_le_bytes())?;
        }
        if !self.hits.is_empty() {
            let shift = u32::try_from(offset)?
                .checked_mul(2)
                .ok_or("too many variant rows")?;
            for hit in &self.hits {
                let global = hit.checked_add(shift).ok_or("too many variant rows")?;
                out.write_all(&global.to_le_bytes())?;
            }
        }
        out.write_all(&self.tags)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arm_local_gene_ids_do_not_change_sorting_or_deduplication() {
        let mut left = Patterns::default();
        let mut right = Patterns::default();
        // The arms encounter the same genes in opposite order. Once the
        // middle SNP is rejected, the two Z alignments are identical.
        left.add(7, "U", "Z", &[(0, 1), (1, 0), (2, 0)]).unwrap();
        left.add(7, "U", "A", &[(0, 0)]).unwrap();
        right.add(7, "U", "A", &[(2, 1)]).unwrap();
        right.add(7, "U", "Z", &[(0, 1), (2, 0)]).unwrap();
        right.add(8, "V", "", &[(1, 0)]).unwrap();
        left.append(right).unwrap();
        let rows = [0, 2].map(|site| Row {
            site,
            total: Default::default(),
            cells: Vec::new(),
        });
        left.project(&rows, 3);
        let packed = left.pack("chr1").unwrap();
        assert_eq!(packed.tags, b"U\tA\nU\tZ\n");
        assert_eq!(packed.start, [3, 1, 2, 0]);
        assert_eq!(packed.cells, [7; 4]);
        assert_eq!(packed.hits, [0, 3, 1, 2]);
    }

    #[test]
    fn global_row_offset_preserves_the_allele_bit_and_checks_overflow() {
        let mut patterns = Patterns::default();
        patterns.add(7, "A", "G", &[(0, 0), (1, 1)]).unwrap();
        let packed = patterns.pack("chr1").unwrap();
        let mut out = Vec::new();
        let last_row = (u32::MAX / 2) as usize;
        packed.emit(&mut out, "chr1", last_row - 1).unwrap();
        let mut expected = b"chr1\t2\t4\n".to_vec();
        expected.extend([3, 0]);
        for word in [7_u32, 7, u32::MAX - 3, u32::MAX] {
            expected.extend(word.to_le_bytes());
        }
        expected.extend(b"A\tG\n");
        assert_eq!(out, expected);
        assert!(packed.emit(&mut Vec::new(), "chr1", last_row).is_err());
        assert!(packed.emit(&mut Vec::new(), "chr1", last_row + 1).is_err());
    }
}
