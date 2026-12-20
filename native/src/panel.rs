//! SNP panel parsing for the native counter.
use crate::Result;
use rust_htslib::tbx::{self, Read};
use std::path::Path;

#[derive(Debug, Clone, Copy)]
pub struct Site {
    pub pos: u32, // zero based
    pub reference: u8,
    pub alt: u8,
}

fn parse_site(line: &[u8]) -> Result<Site> {
    let mut fields = line.split(|&b| b == b'\t');
    let pos = std::str::from_utf8(fields.nth(1).ok_or("missing position")?)?
        .parse::<u32>()?
        .checked_sub(1)
        .ok_or("VCF position must be positive")?;
    let (Some(&[reference]), Some(&[alt])) = (fields.nth(1), fields.next()) else {
        return Err("expected a single REF and ALT base".into());
    };
    if reference == alt || !b"ACGT".contains(&reference) || !b"ACGT".contains(&alt) {
        return Err("expected biallelic A/C/G/T SNPs".into());
    }
    Ok(Site {
        pos,
        reference,
        alt,
    })
}

pub fn panel(path: &Path, chrom: &str) -> Result<Vec<Site>> {
    let mut reader = tbx::Reader::from_path(path)?;
    reader.fetch(reader.tid(chrom)?, 0, i32::MAX as u64)?;
    let mut sites = Vec::<Site>::new();
    let mut line = Vec::new();
    while reader.read(&mut line)? {
        let site = parse_site(&line)?;
        if sites.last().is_some_and(|prev| prev.pos >= site.pos) {
            return Err(format!("duplicate or unordered SNP at {chrom}:{}", site.pos + 1).into());
        }
        sites.push(site);
    }
    Ok(sites)
}

#[cfg(test)]
mod tests {
    use super::parse_site;

    #[test]
    fn panel_is_zero_based_and_biallelic() {
        let site = parse_site(b"chr1\t1\t.\tG\tT\t.\t.\t.").unwrap();
        assert_eq!((site.pos, site.reference, site.alt), (0, b'G', b'T'));
        for line in [
            "chr1\t0\t.\tG\tT",
            "chr1\t1\t.\tG\tA,C",
            "chr1\t1\t.\tGT\tG",
            "chr1\t1\t.\tG\t.",
            "chr1\t1\t.\tG\tG",
        ] {
            assert!(parse_site(line.as_bytes()).is_err(), "{line}");
        }
    }
}
