//! Native allele counting and physical read patterns for BarcodeCNV.
mod count;
mod panel;

pub use count::run;

pub struct Options {
    pub cell_tag: [u8; 2],
    pub umi_tag: [u8; 2],
    pub min_mapq: u8,
    pub min_read_length: usize,
    pub min_site_umis: usize,
}

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
