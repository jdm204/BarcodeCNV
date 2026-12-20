use bcnv_allele_counter::{Options, Result, run};
use std::{env, path::Path};

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [
        bam,
        cells,
        panel,
        out,
        jobs,
        chroms,
        cell_tag,
        umi_tag,
        mapq,
        length,
        umis,
    ] = args.as_slice()
    else {
        return Err(concat!("invalid ", env!("CARGO_PKG_NAME"), " arguments").into());
    };
    let options = Options {
        cell_tag: cell_tag.as_bytes().try_into()?,
        umi_tag: umi_tag.as_bytes().try_into()?,
        min_mapq: mapq.parse()?,
        min_read_length: length.parse()?,
        min_site_umis: umis.parse()?,
    };
    run(
        Path::new(bam),
        Path::new(cells),
        Path::new(panel),
        Path::new(out),
        jobs.parse()?,
        chroms,
        &options,
    )
}
