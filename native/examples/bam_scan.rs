//! Measure the same indexed BAM span with and without decoding its records.
//! Also collect exact read-start quantiles for offline scheduling experiments.
use bcnv_allele_counter::Result;
use rust_htslib::{
    bam::{self, Read},
    htslib,
};
use serde_json::json;
use std::{
    env,
    fs::File,
    io::{Read as _, Seek, SeekFrom},
    time::Instant,
};

fn main() -> Result<()> {
    let args = env::args().collect::<Vec<_>>();
    let [_, path, chrom, cut, rounds] = args.as_slice() else {
        return Err("usage: bam_scan BAM CHROM CUT ROUNDS".into());
    };
    let cut = cut.parse::<i64>()?;
    let mut reader = bam::IndexedReader::from_path(path)?;
    reader.fetch(chrom.as_bytes())?;
    let mut rec = bam::Record::new();
    // Start just after the first record so the iterator has resolved the
    // virtual offset. Subsequent comparisons all omit that same record.
    reader.read(&mut rec).ok_or("empty chromosome")??;
    let start = reader.tell();
    let mut starts = vec![rec.pos() as u32];
    // SAFETY: bam_endpos only reads this live borrowed record.
    let crosses = |r: &bam::Record| r.pos() < cut && unsafe { htslib::bam_endpos(r.inner()) } > cut;
    let mut crossings = usize::from(crosses(&rec));
    let mut end = start;
    while let Some(r) = reader.read(&mut rec) {
        r?;
        starts.push(rec.pos() as u32);
        crossings += usize::from(crosses(&rec));
        end = reader.tell();
    }
    let n = starts.len();
    let cuts: Vec<_> = (2..=4)
        .map(|k| (1..k).map(|i| starts[n * i / k]).collect::<Vec<_>>())
        .collect();
    println!(
        "{}",
        json!({"chrom":chrom,"reads":n,"cuts":cuts,"left":starts.partition_point(|&p|i64::from(p)<cut),"crossings":crossings})
    );
    drop(starts);
    let mut bytes = 0;
    let mut buffer = vec![0_u8; 65536];
    for round in 0..rounds.parse::<usize>()? {
        let mut modes = ["records", "bgzf", "indexed", "raw"];
        if round % 2 == 1 {
            modes.reverse();
        }
        for mode in modes {
            let elapsed = match mode {
                "raw" => {
                    let mut f = File::open(path)?;
                    f.seek(SeekFrom::Start((start >> 16) as u64))?;
                    let mut left = ((end >> 16) - (start >> 16)) as usize;
                    let t = Instant::now();
                    while left > 0 {
                        let size = left.min(buffer.len());
                        f.read_exact(&mut buffer[..size])?;
                        left -= size;
                    }
                    t.elapsed()
                }
                "indexed" => {
                    reader.fetch(chrom.as_bytes())?;
                    reader.read(&mut rec).ok_or("empty chromosome")??;
                    assert_eq!(reader.tell(), start);
                    let t = Instant::now();
                    for _ in 1..n {
                        reader.read(&mut rec).ok_or("short fetch")??;
                    }
                    let elapsed = t.elapsed();
                    assert_eq!(reader.tell(), end);
                    elapsed
                }
                _ => {
                    let mut input = bam::Reader::from_path(path)?;
                    input.seek(start)?;
                    // SAFETY: the binary BAM reader owns this BGZF stream
                    // throughout. All reads are sequential, with exclusive
                    // access to the reusable record or bounded byte buffer.
                    let fp = unsafe { htslib::hts_get_bgzfp(input.htsfile()) };
                    if fp.is_null() {
                        return Err("expected BGZF BAM".into());
                    }
                    let t = Instant::now();
                    if mode == "records" {
                        let mut total = 0;
                        for _ in 1..n {
                            let len = unsafe { htslib::bam_read1(fp, rec.inner_mut()) };
                            if len < 0 {
                                return Err("short BAM read".into());
                            }
                            total += len as usize;
                        }
                        bytes = total;
                    } else {
                        let mut left = bytes;
                        while left > 0 {
                            let size = left.min(buffer.len());
                            let len =
                                unsafe { htslib::bgzf_read(fp, buffer.as_mut_ptr().cast(), size) };
                            if len != size as isize {
                                return Err("short BGZF read".into());
                            }
                            left -= size;
                        }
                    }
                    let elapsed = t.elapsed();
                    assert_eq!(input.tell(), end);
                    elapsed
                }
            };
            println!(
                "{}",
                json!({"round":round+1,"mode":mode,"seconds":elapsed.as_secs_f64(),"bytes":bytes,"records":n-1})
            );
        }
    }
    Ok(())
}
