use flate2::read::MultiGzDecoder;
use rust_htslib::{bam, bcf, bgzf};
use std::{
    fs::{self, File},
    io::{Read, Write},
    path::Path,
    process::Command,
};

fn direct(root: &Path, cells: &str, out: &str, jobs: &str, chroms: &str) -> bool {
    Command::new(env!("CARGO_BIN_EXE_bcnv-allele-counter"))
        .current_dir(root)
        .args([
            "in.bam",
            cells,
            "panel.vcf.gz",
            out,
            jobs,
            chroms,
            "CB",
            "UB",
            "20",
            "30",
            "2",
        ])
        .output()
        .unwrap()
        .status
        .success()
}

fn contents(path: &Path) -> Vec<u8> {
    if path.extension().is_some_and(|ext| ext == "gz") {
        let mut result = Vec::new();
        MultiGzDecoder::new(File::open(path).unwrap())
            .read_to_end(&mut result)
            .unwrap();
        result
    } else {
        fs::read(path).unwrap()
    }
}

fn split_header(data: &[u8]) -> (serde_json::Value, &[u8]) {
    let end = data.iter().position(|&v| v == b'\n').unwrap();
    (
        serde_json::from_slice(&data[..end]).unwrap(),
        &data[end + 1..],
    )
}

#[test]
fn shared_queue_preserves_boundaries_and_publishes_only_complete_batches()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    fs::write(root.join("cells"), "AAA\n")?;
    let panel = root.join("panel.vcf.gz");
    {
        let mut out = bgzf::Writer::from_path(&panel)?;
        writeln!(
            out,
            "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO"
        )?;
        for (chrom, pos) in [("chr19", 26150000), ("chr19", 26150101), ("chr13", 10)] {
            writeln!(out, "{chrom}\t{pos}\t.\tA\tG\t.\t.\t.")?;
        }
    }
    bcf::index::build(&panel, None, 1, bcf::index::Type::Tbx)?;
    let bam = root.join("in.bam");
    {
        let mut header = bam::Header::new();
        for (name, len) in [
            ("chr19", 58617616),
            ("13", 114364328),
            ("chrX", 156040895),
            ("chr1", 100),
        ] {
            header.push_record(
                bam::header::HeaderRecord::new(b"SQ")
                    .push_tag(b"SN", name)
                    .push_tag(b"LN", len),
            );
        }
        let mut out = bam::Writer::from_path(&bam, &header, bam::Format::Bam)?;
        // A splice crosses the cut. A later read from the same molecule
        // disagrees at the second SNP. Both patterns survive, first count wins.
        for (chrom, pos, cigar, umi, base) in [
            ("chr19", 26149986, "15M100N15M", "U", "G"),
            ("chr19", 26149986, "15M100N15M", "V", "A"),
            ("chr19", 26150101, "30M", "U", "A"),
            ("13", 1, "30M", "U", "G"),
            ("13", 1, "30M", "V", "A"),
        ] {
            let sam = format!(
                "r{umi}\t0\t{chrom}\t{pos}\t60\t{cigar}\t*\t0\t0\t{}\t{}\tCB:Z:AAA\tUB:Z:{umi}",
                base.repeat(30),
                "I".repeat(30)
            );
            let mut record = bam::Record::from_sam(out.header(), sam.as_bytes())?;
            if chrom == "13" {
                // Both UMIs count at position 10. Only V has a usable SNP
                // quality, even though its first base has missing quality.
                let mut qual = [40; 30];
                qual[0] = if umi == "V" { 255 } else { 40 };
                qual[9] = if umi == "U" { 255 } else { 20 };
                let cigar = record.cigar().take();
                record.set(
                    umi.as_bytes(),
                    Some(&cigar),
                    &record.seq().as_bytes(),
                    &qual,
                );
            }
            out.write(&record)?;
        }
    }
    bam::index::build(&bam, None, bam::index::Type::Bai, 1)?;
    let names = ["counts.bin.gz", "patterns.bin.gz", "sites.vcf.gz"];
    // chr13 precedes chr19 even when requested last or finished last.
    for jobs in ["1", "2", "12"] {
        assert!(direct(root, "cells", jobs, jobs, "chr19,chr13"));
        let out = root.join(jobs);
        assert_eq!(fs::read_dir(&out)?.count(), names.len());
        for name in names {
            assert_eq!(
                contents(&out.join(name)),
                contents(&root.join("1").join(name))
            );
        }
    }
    fs::remove_file(root.join("panel.vcf.gz.tbi"))?;
    assert!(direct(root, "cells", "unindexed", "2", "chr19,chr13"));
    assert!(!root.join("panel.vcf.gz.tbi").exists());
    for name in names {
        assert_eq!(
            contents(&root.join("unindexed").join(name)),
            contents(&root.join("1").join(name))
        );
    }
    let out = root.join("1");
    let vcf = String::from_utf8(contents(&out.join("sites.vcf.gz")))?;
    assert!(
        vcf.lines()
            .any(|line| line == "##source=bcnv-allele-counter")
    );
    let positions = vcf
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| line.split_once("\t.\t").unwrap().0)
        .collect::<Vec<_>>();
    assert_eq!(
        positions,
        ["chr13\t10", "chr19\t26150000", "chr19\t26150101"]
    );
    // The site, cell, REF, ALT, other columns share the same row order.
    let counts = contents(&out.join(names[0]));
    let (header, data) = split_header(&counts);
    assert_eq!(header["rows"], 3);
    assert_eq!(header["cells"][0], "AAA");
    let mut expected = Vec::new();
    for (n, values) in [
        (1, vec![1u32, 0, 1, 1, 0]),
        (2, vec![1, 1, 0, 0, 1, 1, 1, 1, 0, 0]),
    ] {
        writeln!(expected, "{n}\t{n}")?;
        for value in values {
            expected.extend(value.to_le_bytes());
        }
    }
    assert_eq!(data, expected);
    let patterns = contents(&out.join(names[1]));
    let (header, data) = split_header(&patterns);
    assert_eq!(header["chromosomes"], serde_json::json!(["chr13", "chr19"]));
    let mut expected = Vec::new();
    for (name, starts, hits, tags) in [
        ("chr13", vec![3], vec![0u32], "V\t\n"),
        (
            "chr19",
            vec![3, 0, 1, 3, 0],
            vec![3, 5, 4, 2, 4],
            "U\t\nV\t\n",
        ),
    ] {
        writeln!(expected, "{name}\t{}\t{}", starts.len(), tags.len())?;
        expected.extend(starts);
        expected.extend(vec![0u8; hits.len() * 4]);
        for value in hits {
            expected.extend(value.to_le_bytes());
        }
        expected.extend(tags.as_bytes());
    }
    assert_eq!(data, expected);
    fs::write(root.join("absent"), "BBB\n")?;
    assert!(direct(root, "absent", "empty", "1", "chr13,chr19"));
    let empty = contents(&root.join("empty").join(names[0]));
    assert_eq!(split_header(&empty).0["rows"], 0);
    assert_eq!(split_header(&empty).1, b"0\t0\n0\t0\n");
    let empty = contents(&root.join("empty").join(names[1]));
    assert_eq!(split_header(&empty).1, b"chr13\t0\t0\nchr19\t0\t0\n");
    for (jobs, chroms) in [
        ("0", "chr19"),
        ("2", "chr1"),
        ("1", "chr19,chrX"),
        ("2", "chr19,chr19"),
        ("2", "chrY"),
        ("2", "chr2"),
        ("1", ""),
    ] {
        assert!(!direct(root, "cells", "bad", jobs, chroms));
        assert!(!root.join("bad").exists());
    }
    assert!(!direct(root, "cells", "1", "2", "chr13"));
    assert_eq!(contents(&out.join(names[1])), patterns);
    Ok(())
}
