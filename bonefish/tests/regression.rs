//! End-to-end regression tests on a small synthetic ONT-like dataset (`tests/data`, made by
//! `scripts/make_regression_data.py`), synthetic spliced reads (`rna_*`, `cdna_*`:
//! `scripts/make_regression_rna_data.py`) and eight HG002 HiFi reads at three structural variants
//! (`hifi_*`: `scripts/make_regression_hifi_data.py`), there aligned with both the dna and the
//! hifi preset.
//!
//! * The output (SAM, PAF, and the --cs / --MD --eqx variants) is pinned to golden hashes in
//!   `tests/data/expected.tsv`, so speed-only changes can be checked for identical output.
//!   Accuracy-changing work is judged on the GIAB benchmarks instead (see the project README);
//!   after an intended output change, `BONEFISH_BLESS=1 cargo test --release --test regression`
//!   prints the new lines for `expected.tsv`.
//! * A raw (memory-mapped) index and BAM input must give the same output as FASTA/FASTQ.
//! * Input handling: dorado BAM tags and read groups with -y, wrapped FASTQ, malformed input
//!   failing with a non-zero exit, a closed output pipe ending the run, `-o x.bam` as --sort,
//!   options after the file arguments.
//!
//! Hashes are 64-bit FNV-1a over the output with `@PG` lines removed.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

fn data(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name)
}

fn tmp_dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("bonefish-regression-{}-{}", std::process::id(), name));
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Run bonefish and return stdout without `@PG` lines.
fn run(args: &[&str]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_bonefish")).args(args).output().expect("failed to run bonefish");
    assert!(out.status.success(), "bonefish {:?} failed:\n{}", args, String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8(out.stdout).expect("non-UTF-8 output");
    text.lines().filter(|l| !l.starts_with("@PG")).map(|l| format!("{}\n", l)).collect()
}

fn fnv1a(s: &str) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    format!("{:016x}", h)
}

/// expected.tsv rows: (case name, source, arguments, hash).
fn expected() -> Vec<(String, String, String, String)> {
    std::fs::read_to_string(data("expected.tsv")).unwrap().lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            (f[0].into(), f[1].into(), f[2].into(), f[3].into())
        })
        .collect()
}

/// Arguments for an expected.tsv case: its options (`{junc}` stands for the annotation BED), then
/// the reference and reads (`tx_*` runs the transcriptome preset on the DNA dataset, for its
/// seeding and secondary settings). Cases named `rna_*` / `cdna_*` use the spliced dataset (made by
/// `scripts/make_regression_rna_data.py`): direct-RNA-like or cDNA-like reads on a genome of
/// multi-exon genes.
fn map_args(name: &str, case_args: &str) -> Vec<String> {
    let junc = data("rna_junc.bed").to_str().unwrap().to_string();
    let mut a: Vec<String> = case_args.split_whitespace().map(|x| x.replace("{junc}", &junc)).collect();
    a.extend(["-t", "2"].map(String::from));
    let (r, q) = if name.starts_with("rna_") {
        ("rna_ref.fa.gz", "rna_reads.fq.gz")
    } else if name.starts_with("cdna_") {
        ("rna_ref.fa.gz", "cdna_reads.fq.gz")
    } else if name.starts_with("hifi_") {
        ("hifi_ref.fa.gz", "hifi_reads.fa.gz")
    } else {
        ("ref.fa.gz", "reads.fq.gz")
    };
    a.push(data(r).to_str().unwrap().into());
    a.push(data(q).to_str().unwrap().into());
    a
}

#[test]
fn outputs_match_expected() {
    let bless = std::env::var_os("BONEFISH_BLESS").is_some();
    let mut failures = Vec::new();
    for (name, source, args, hash) in expected() {
        let a = map_args(&name, &args);
        let out = run(&a.iter().map(String::as_str).collect::<Vec<_>>());
        let got = fnv1a(&out);
        if bless && source == "bonefish" {
            println!("{}\t{}\t{}\t{}", name, source, args, got);
            continue;
        }
        if got != hash {
            let path = tmp_dir("out").join(format!("{}.out", name));
            std::fs::write(&path, &out).unwrap();
            let msg = format!("{} ({}; expected from {}): hash {} != {}; output saved to {}", name, args, source, got, hash, path.display());
            failures.push(msg);
        }
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

#[test]
fn raw_index_gives_same_output() {
    let dir = tmp_dir("raw");
    let raw = dir.join("ref.raw");
    let raw_s = raw.to_str().unwrap();
    let reference = data("ref.fa.gz");
    let reads = data("reads.fq.gz");
    let (reference, reads) = (reference.to_str().unwrap(), reads.to_str().unwrap());
    run(&["-d", raw_s, "--idx-raw", reference]);
    let direct = run(&["-a", "-t", "2", reference, reads]);
    let mapped = run(&["-a", "-t", "2", raw_s, reads]);
    assert!(direct == mapped, "raw index output differs from FASTA-built index");
    // A loaded index supplies k for chaining as well as seeding. The preset's
    // default k (19) must not change mappings from this k=15 index.
    run(&["-k15", "-w10", "-d", raw_s, "--idx-raw", reference]);
    let direct = run(&["-a", "-t2", "-k15", "-w10", reference, reads]);
    let mapped = run(&["-a", "-t2", raw_s, reads]);
    assert_eq!(direct, mapped, "loaded index used the preset's chaining penalty");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn split_index_preserves_inputs_and_reference_headers() {
    let dir = tmp_dir("split");
    let reference = dir.join("ref.fa");
    let gz = dir.join("ref.fa.gz");
    let (q1, q2) = (dir.join("q1.fa"), dir.join("q2.fa"));
    let mut state = 372u64;
    let seq: String = (0..12000).map(|_| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        b"ACGT"[(state >> 32) as usize & 3] as char
    }).collect();
    let text = format!(">a\n{}\n>b\n{}\n", &seq[..6000], &seq[6000..]);
    std::fs::write(&reference, &text).unwrap();
    let mut encoder = flate2::write::GzEncoder::new(std::fs::File::create(&gz).unwrap(), flate2::Compression::fast());
    encoder.write_all(text.as_bytes()).unwrap();
    encoder.finish().unwrap();
    std::fs::write(&q1, format!(">read_a\n{}\n", &seq[1000..3000])).unwrap();
    std::fs::write(&q2, format!(">read_b\n{}\n", &seq[7000..9000])).unwrap();
    let (reference, q1, q2) = (reference.to_str().unwrap(), q1.to_str().unwrap(), q2.to_str().unwrap());
    let expected = run(&["-a", "-t2", reference, q1, q2]);
    let prefix = dir.join("split");
    let prefix = prefix.to_str().unwrap();
    // The single-part FASTA fast path must create the same split files as other paths.
    assert_eq!(run(&["-a", "-t2", "--split-prefix", prefix, reference, q1, q2]), expected);
    for target in [reference, gz.to_str().unwrap()] {
        assert_eq!(run(&["-a", "-t2", "-I5k", "--split-prefix", prefix, target, q1, q2]), expected);
        assert_eq!(run(&["-a", "-t2", "-I5k", target, q1, q2]), expected);
    }
    for (file, raw) in [("ref.idx", false), ("ref.raw", true)] {
        let index = dir.join(file);
        let mut args = vec!["-t2", "-I5k", "-d", index.to_str().unwrap()];
        if raw { args.push("--idx-raw"); }
        args.push(reference);
        run(&args);
        assert_eq!(run(&["-a", "-t2", index.to_str().unwrap(), q1, q2]), expected);
    }
    let bam = dir.join("out.bam");
    run(&["-t2", "-I5k", "-o", bam.to_str().unwrap(), reference, q1, q2]);
    let mut bytes = Vec::new();
    flate2::read::MultiGzDecoder::new(std::fs::File::open(bam).unwrap()).read_to_end(&mut bytes).unwrap();
    let header_len = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    assert_eq!(u32::from_le_bytes(bytes[8 + header_len..12 + header_len].try_into().unwrap()), 2);
    std::fs::remove_dir_all(&dir).ok();
}

/// A reference that fits in one -I batch is one part even when its last sequence fills the batch:
/// no split temp files and merge, and reads can come from stdin.
#[test]
fn single_sequence_over_batch_size_is_one_part() {
    let dir = tmp_dir("one-part");
    let reference = dir.join("ref.fa");
    let gz = dir.join("ref.fa.gz");
    let mut state = 911u64;
    let seq: String = (0..12000).map(|_| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        b"ACGT"[(state >> 32) as usize & 3] as char
    }).collect();
    std::fs::write(&reference, format!(">chr\n{seq}\n\n")).unwrap();
    let mut encoder = flate2::write::GzEncoder::new(std::fs::File::create(&gz).unwrap(), flate2::Compression::fast());
    encoder.write_all(format!(">chr\n{seq}\n").as_bytes()).unwrap();
    encoder.finish().unwrap();
    let reads = format!(">r1\n{}\n>r2\n{}\n", &seq[500..2500], &seq[8000..10000]);
    let expected = {
        let q = dir.join("q.fa");
        std::fs::write(&q, &reads).unwrap();
        run(&["-a", "-t2", reference.to_str().unwrap(), q.to_str().unwrap()])
    };
    for target in [&reference, &gz] {
        let mut child = Command::new(env!("CARGO_BIN_EXE_bonefish"))
            .args(["-a", "-t2", "-I5k"]).arg(target).arg("-")
            .stdin(std::process::Stdio::piped()).stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped())
            .spawn().unwrap();
        child.stdin.take().unwrap().write_all(reads.as_bytes()).unwrap();
        let out = child.wait_with_output().unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{}", stderr);
        assert!(!stderr.contains("Merging"), "one part was split and merged:\n{stderr}");
        let text: String = String::from_utf8(out.stdout).unwrap().lines().filter(|l| !l.starts_with("@PG")).map(|l| format!("{l}\n")).collect();
        assert_eq!(text, expected);
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// Ctrl-C (SIGINT) during a multi-part sorted-BAM run removes the split directory and the
/// sorter's runs, and exits with 130.
#[cfg(target_os = "linux")]
#[test]
fn interrupt_removes_temporary_files() {
    use std::time::{Duration, Instant};
    let dir = tmp_dir("interrupt");
    // Enough reads that the run is still going when its temporary files appear.
    let reads = dir.join("reads.fq");
    let mut text = String::new();
    flate2::read::MultiGzDecoder::new(std::fs::File::open(data("reads.fq.gz")).unwrap()).read_to_string(&mut text).unwrap();
    // Unoptimized builds need much longer to reach the first spill. Keep the
    // full release workload and exercise the same spill and SIGINT assertions in debug.
    let repetitions = if cfg!(debug_assertions) { 4 } else { 40 };
    std::fs::write(&reads, text.repeat(repetitions)).unwrap();
    let out = dir.join("out.bam");
    let mut child = Command::new(env!("CARGO_BIN_EXE_bonefish"))
        .args(["-a", "-t2", "-I100k", "--sort-mem", "64k", "-o"]).arg(&out)
        .arg(data("ref.fa.gz")).arg(&reads)
        .stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null())
        .spawn().unwrap();
    let temporary = |d: &Path| -> Vec<String> {
        std::fs::read_dir(d).unwrap().flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.starts_with("bonefish-split-") || n.ends_with(".run"))
            .collect()
    };
    let start = Instant::now();
    while !temporary(&dir).iter().any(|n| n.ends_with(".run")) {
        assert!(child.try_wait().unwrap().is_none(), "the run ended before it wrote a sorter run");
        if start.elapsed() >= Duration::from_secs(60) {
            let _ = child.kill();
            let _ = child.wait();
            panic!("no sorter run appeared");
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(temporary(&dir).iter().any(|n| n.starts_with("bonefish-split-")));
    Command::new("kill").args(["-INT", &child.id().to_string()]).status().unwrap();
    let status = child.wait().unwrap();
    assert_eq!(status.code(), Some(130));
    assert!(temporary(&dir).is_empty(), "left behind: {:?}", temporary(&dir));
    std::fs::remove_dir_all(&dir).ok();
}

#[cfg(target_os = "linux")]
#[test]
fn output_errors_fail_without_hanging() {
    use std::process::Stdio;
    use std::time::{Duration, Instant};
    let dir = tmp_dir("write-error");
    let reads = dir.join("reads.fa");
    for count in [1, 100] {
        std::fs::write(&reads, (0..count).map(|i| format!(">r{i}\n{}\n", "A".repeat(2000))).collect::<String>()).unwrap();
        let mut child = Command::new(env!("CARGO_BIN_EXE_bonefish"))
            .args(["-a", "-t2", "-K1k", "-o", "/dev/full"])
            .arg(data("ref.fa.gz")).arg(&reads)
            .stdout(Stdio::null()).stderr(Stdio::piped()).spawn().unwrap();
        let start = Instant::now();
        while child.try_wait().unwrap().is_none() {
            if start.elapsed() > Duration::from_secs(60) {
                child.kill().unwrap();
                child.wait().unwrap();
                panic!("output failure left the reader blocked ({count} reads)");
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let out = child.wait_with_output().unwrap();
        assert!(!out.status.success(), "output failure was reported as success");
        assert!(String::from_utf8_lossy(&out.stderr).contains("No space left on device"));
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// Write the reads as an unaligned BAM (as a basecaller would), to check BAM input.
fn write_ubam(fq_gz: &Path, out: &Path) {
    write_ubam_with(fq_gz, out, "", |_| Vec::new());
}

/// `write_ubam` with extra header lines and per-record binary aux data (record index -> bytes).
fn write_ubam_with(fq_gz: &Path, out: &Path, header_extra: &str, aux: impl Fn(usize) -> Vec<u8>) {
    let mut fq = String::new();
    flate2::read::GzDecoder::new(std::fs::File::open(fq_gz).unwrap()).read_to_string(&mut fq).unwrap();
    let mut raw: Vec<u8> = Vec::new();
    let header = format!("@HD\tVN:1.6\tSO:unknown\n{header_extra}");
    raw.extend_from_slice(b"BAM\x01");
    raw.extend_from_slice(&(header.len() as i32).to_le_bytes());
    raw.extend_from_slice(header.as_bytes());
    raw.extend_from_slice(&0i32.to_le_bytes()); // no reference sequences
    let lines: Vec<&str> = fq.lines().collect();
    for (i, rec) in lines.chunks(4).enumerate() {
        let (name, seq, qual) = (&rec[0][1..], rec[1].as_bytes(), rec[3].as_bytes());
        let mut r: Vec<u8> = Vec::new();
        r.extend_from_slice(&(-1i32).to_le_bytes()); // refID
        r.extend_from_slice(&(-1i32).to_le_bytes()); // pos
        r.push((name.len() + 1) as u8); // l_read_name
        r.push(0); // mapq
        r.extend_from_slice(&4680u16.to_le_bytes()); // bin
        r.extend_from_slice(&0u16.to_le_bytes()); // n_cigar_op
        r.extend_from_slice(&4u16.to_le_bytes()); // flag: unmapped
        r.extend_from_slice(&(seq.len() as i32).to_le_bytes());
        r.extend_from_slice(&(-1i32).to_le_bytes()); // next refID
        r.extend_from_slice(&(-1i32).to_le_bytes()); // next pos
        r.extend_from_slice(&0i32.to_le_bytes()); // tlen
        r.extend_from_slice(name.as_bytes());
        r.push(0);
        let code = |c: u8| -> u8 { match c { b'A' => 1, b'C' => 2, b'G' => 4, b'T' => 8, _ => 15 } };
        for pair in seq.chunks(2) {
            r.push(code(pair[0]) << 4 | pair.get(1).map_or(0, |&c| code(c)));
        }
        r.extend(qual.iter().map(|&q| q - 33));
        r.extend_from_slice(&aux(i));
        raw.extend_from_slice(&(r.len() as i32).to_le_bytes());
        raw.extend_from_slice(&r);
    }
    write_bgzf(&raw, out);
}

/// BGZF: deflate blocks of < 64 KiB, each with the BC extra field, then the EOF block.
fn write_bgzf(raw: &[u8], out: &Path) {
    let mut f = std::fs::File::create(out).unwrap();
    for chunk in raw.chunks(60_000) {
        let mut enc = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::fast());
        enc.write_all(chunk).unwrap();
        let cdata = enc.finish().unwrap();
        let mut crc = flate2::Crc::new();
        crc.update(chunk);
        let bsize = (cdata.len() + 25) as u16;
        f.write_all(&[31, 139, 8, 4, 0, 0, 0, 0, 0, 255, 6, 0, b'B', b'C', 2, 0]).unwrap();
        f.write_all(&bsize.to_le_bytes()).unwrap();
        f.write_all(&cdata).unwrap();
        f.write_all(&crc.sum().to_le_bytes()).unwrap();
        f.write_all(&(chunk.len() as u32).to_le_bytes()).unwrap();
    }
    f.write_all(&[31, 139, 8, 4, 0, 0, 0, 0, 0, 255, 6, 0, 66, 67, 2, 0, 27, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0]).unwrap();
}

#[test]
fn bam_input_gives_same_output() {
    let dir = tmp_dir("bam");
    let bam = dir.join("reads.bam");
    write_ubam(&data("reads.fq.gz"), &bam);
    let reference = data("ref.fa.gz");
    let reads = data("reads.fq.gz");
    let from_fq = run(&["-a", "-t", "2", reference.to_str().unwrap(), reads.to_str().unwrap()]);
    let from_bam = run(&["-a", "-t", "2", reference.to_str().unwrap(), bam.to_str().unwrap()]);
    assert!(from_fq == from_bam, "BAM input output differs from FASTQ input");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn bgzipped_fastq_gives_same_output() {
    let dir = tmp_dir("bgzf");
    let mut fq = String::new();
    flate2::read::GzDecoder::new(std::fs::File::open(data("reads.fq.gz")).unwrap()).read_to_string(&mut fq).unwrap();
    let bgz = dir.join("reads.fq.bgz.gz");
    write_bgzf(fq.as_bytes(), &bgz);
    let reference = data("ref.fa.gz");
    let reads = data("reads.fq.gz");
    let a = run(&["-a", "-t", "2", reference.to_str().unwrap(), reads.to_str().unwrap()]);
    let b = run(&["-a", "-t", "2", reference.to_str().unwrap(), bgz.to_str().unwrap()]);
    assert!(a == b, "bgzipped FASTQ output differs from gzipped");
    std::fs::remove_dir_all(&dir).ok();
}

/// `--sort -o x.bam`: same records as the SAM output, in samtools sort's coordinate order
/// (reference id with unmapped last, position, reverse strand after forward, ties in input
/// order), plus a BAI index.
#[test]
fn sorted_bam_output() {
    let dir = tmp_dir("sort");
    let bam = dir.join("out.bam");
    let reference = data("ref.fa.gz");
    let reads = data("reads.fq.gz");
    let (reference, reads) = (reference.to_str().unwrap(), reads.to_str().unwrap());
    {
        let sam = run(&["-a", "-t", "2", reference, reads]);
        let names: Vec<&str> = sam.lines().filter(|l| l.starts_with("@SQ")).map(|l| &l.split('\t').nth(1).unwrap()[3..]).collect();
        let tid = |n: &str| if n == "*" { u32::MAX } else { names.iter().position(|&x| x == n).unwrap() as u32 };
        let mut expect: Vec<(u64, String, u16)> = sam.lines().filter(|l| !l.starts_with('@')).map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            let flag: u16 = f[1].parse().unwrap();
            let pos: i64 = f[3].parse::<i64>().unwrap() - 1;
            ((tid(f[2]) as u64) << 32 | ((pos + 1) as u64) << 1 | ((flag >> 4) & 1) as u64, f[0].to_string(), flag)
        }).collect();
        expect.sort_by_key(|e| e.0);

        run(&["-a", "-t", "2", "--sort", "--sort-mem", "100K", "-o", bam.to_str().unwrap(), reference, reads]);
        let mut raw = Vec::new();
        flate2::read::MultiGzDecoder::new(std::fs::File::open(&bam).unwrap()).read_to_end(&mut raw).unwrap();
        assert_eq!(&raw[..4], b"BAM\x01");
        let l_text = i32::from_le_bytes(raw[4..8].try_into().unwrap()) as usize;
        let mut p = 8 + l_text;
        let n_ref = i32::from_le_bytes(raw[p..p + 4].try_into().unwrap()) as usize;
        p += 4;
        for _ in 0..n_ref { p += 4 + i32::from_le_bytes(raw[p..p + 4].try_into().unwrap()) as usize + 4; }
        let mut got: Vec<(u64, String, u16)> = Vec::new();
        while p < raw.len() {
            let n = u32::from_le_bytes(raw[p..p + 4].try_into().unwrap()) as usize;
            let r = &raw[p + 4..p + 4 + n];
            let tid = i32::from_le_bytes(r[0..4].try_into().unwrap()) as u32;
            let pos = i32::from_le_bytes(r[4..8].try_into().unwrap()) as i64;
            let flag = u16::from_le_bytes(r[14..16].try_into().unwrap());
            let name = String::from_utf8(r[32..32 + r[8] as usize - 1].to_vec()).unwrap();
            got.push(((tid as u64) << 32 | ((pos + 1) as u64) << 1 | ((flag >> 4) & 1) as u64, name, flag));
            p += 4 + n;
        }
        assert_eq!(got, expect, "sorted BAM records differ from the sorted SAM output");
        let bai = std::fs::read(dir.join("out.bam.bai")).unwrap();
        assert_eq!(&bai[..4], b"BAI\x01");
        check_bai_chunk_ends(&std::fs::read(&bam).unwrap(), &bai);
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// A chunk that ends where its block's data ends must say so as the next block's start, as
/// readers report it and `samtools index` writes it; otherwise the same bin's next chunk never
/// merges with it and region queries re-inflate blocks once per chunk (v0.1.5 and earlier).
fn check_bai_chunk_ends(bam: &[u8], bai: &[u8]) {
    let mut isize = std::collections::HashMap::new(); // block file offset -> uncompressed size
    let mut o = 0usize;
    while o < bam.len() {
        let bsize = u16::from_le_bytes(bam[o + 16..o + 18].try_into().unwrap()) as usize + 1;
        isize.insert(o as u64, u32::from_le_bytes(bam[o + bsize - 4..o + bsize].try_into().unwrap()));
        o += bsize;
    }
    assert!(isize.len() >= 4, "test BAM should span several BGZF blocks");
    let rd = |p: &mut usize, n: usize| { let v = &bai[*p..*p + n]; *p += n; v };
    let mut p = 4;
    let n_ref = i32::from_le_bytes(rd(&mut p, 4).try_into().unwrap());
    let mut ends = 0;
    for _ in 0..n_ref {
        let n_bin = i32::from_le_bytes(rd(&mut p, 4).try_into().unwrap());
        for _ in 0..n_bin {
            let bin = u32::from_le_bytes(rd(&mut p, 4).try_into().unwrap());
            let n_chunk = i32::from_le_bytes(rd(&mut p, 4).try_into().unwrap());
            for _ in 0..n_chunk {
                let _beg = u64::from_le_bytes(rd(&mut p, 8).try_into().unwrap());
                let end = u64::from_le_bytes(rd(&mut p, 8).try_into().unwrap());
                if bin == 37450 { continue; }
                let (c, u) = (end >> 16, (end & 0xffff) as u32);
                let size = *isize.get(&c).expect("chunk end outside any BGZF block");
                assert!(u == 0 || u < size, "chunk end {c}:{u} at the end of its block (size {size})");
                ends += 1;
            }
        }
        let n_intv = i32::from_le_bytes(rd(&mut p, 4).try_into().unwrap()) as usize;
        p += 8 * n_intv;
    }
    assert!(ends > 0);
}

/// Run bonefish expecting failure; returns stderr.
fn run_fails(args: &[&str]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_bonefish")).args(args).output().expect("failed to run bonefish");
    assert!(!out.status.success(), "bonefish {:?} should have failed", args);
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn reads_text() -> String {
    let mut fq = String::new();
    flate2::read::GzDecoder::new(std::fs::File::open(data("reads.fq.gz")).unwrap()).read_to_string(&mut fq).unwrap();
    fq
}

/// dorado BAM input with -y: the read tags (here RG, qs, MM/ML) and the @RG header line reach
/// the output; an old alignment tag (NM) is replaced, not duplicated; -R replaces the read group.
#[test]
fn bam_tags_and_read_groups_with_y() {
    let dir = tmp_dir("tags");
    let bam = dir.join("reads.bam");
    let rg = "@RG\tID:run1_dna_r10.4.1_e8.2_400bps_sup@v5.0.0\tPL:ONT\tDS:basecall_model=dna_r10.4.1_e8.2_400bps_sup@v5.0.0\n";
    write_ubam_with(&data("reads.fq.gz"), &bam, rg, |i| {
        let mut a = Vec::new();
        a.extend_from_slice(b"RGZrun1_dna_r10.4.1_e8.2_400bps_sup@v5.0.0\0");
        a.extend_from_slice(b"qsi"); a.extend_from_slice(&(10 + i as i32 % 20).to_le_bytes());
        a.extend_from_slice(b"MMZC+m?,0,1;\0");
        a.extend_from_slice(b"MLBC"); a.extend_from_slice(&2u32.to_le_bytes()); a.extend_from_slice(&[200, 13]);
        a.extend_from_slice(b"NMi"); a.extend_from_slice(&999i32.to_le_bytes());
        a
    });
    let reference = data("ref.fa.gz");
    let (reference, bam_s) = (reference.to_str().unwrap(), bam.to_str().unwrap());
    let sam = run(&["-a", "-y", "-t", "2", reference, bam_s]);
    assert!(sam.lines().any(|l| l == rg.trim_end()), "input @RG line missing from the header");
    let recs: Vec<&str> = sam.lines().filter(|l| !l.starts_with('@')).collect();
    assert!(!recs.is_empty());
    let mut partial = 0;
    for l in &recs {
        let f: Vec<&str> = l.split('\t').collect();
        let tags = &f[11..];
        assert!(tags.contains(&"RG:Z:run1_dna_r10.4.1_e8.2_400bps_sup@v5.0.0"), "RG missing: {l}");
        // MM/ML count bases of the whole read: kept where SEQ is the whole read, dropped from a
        // hard-clipped supplementary or a secondary without SEQ, where they would be invalid.
        let whole = f[9] != "*" && !f[5].contains('H');
        for t in ["MM:Z:C+m?,0,1;", "ML:B:C,200,13"] {
            assert_eq!(tags.contains(&t), whole, "tag {t} on a record with whole read {whole}: {l}");
        }
        partial += usize::from(!whole);
        assert!(tags.iter().any(|t| t.starts_with("qs:i:")), "qs missing: {l}");
        assert!(!tags.contains(&"NM:i:999"), "stale NM copied: {l}");
        let mut names: Vec<&str> = tags.iter().map(|t| &t[..2]).collect();
        let n = names.len();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), n, "duplicate tags: {l}");
    }
    assert!(partial > 0, "the reads give a hard-clipped supplementary or secondary to check");
    // With -Y supplementaries are soft-clipped: SEQ is the whole read and keeps the tags.
    let soft = run(&["-a", "-y", "-Y", "-t", "2", reference, bam_s]);
    for l in soft.lines().filter(|l| !l.starts_with('@')) {
        let f: Vec<&str> = l.split('\t').collect();
        if f[9] != "*" { assert!(l.contains("\tMM:Z:C+m?,0,1;"), "soft-clipped record lost MM: {l}"); }
    }
    let sam_r = run(&["-a", "-y", "-t", "2", "-R", "@RG\\tID:mine\\tSM:s1", reference, bam_s]);
    assert!(!sam_r.contains("run1_dna"), "-R must replace the input read group");
    assert!(sam_r.lines().filter(|l| !l.starts_with('@')).all(|l| l.contains("\tRG:Z:mine")));
    std::fs::remove_dir_all(&dir).ok();
}

/// Reads given on stdin or through a pipe (`<(zcat reads.fq.gz)`) give the same output as the
/// file, and a BAM streamed this way keeps its `@RG` header lines (they are read before mapping,
/// so the bytes consumed for that must be replayed).
#[cfg(unix)]
#[test]
fn stdin_and_pipe_input() {
    use std::process::Stdio;
    let dir = tmp_dir("pipe");
    let bam = dir.join("reads.bam");
    let rg = "@RG\tID:run1\tPL:ONT\n";
    write_ubam_with(&data("reads.fq.gz"), &bam, rg, |_| b"RGZrun1\0".to_vec());
    let reference = data("ref.fa.gz");
    let reference = reference.to_str().unwrap();
    let reads = data("reads.fq.gz");
    for (input, extra) in [(&reads, &[][..]), (&bam, &["-y"][..])] {
        assert!(extra.is_empty() || run(&["-a", "-y", "-t", "2", reference, bam.to_str().unwrap()]).contains(rg.trim_end()));
        let mut args = vec!["-a", "-t", "2"];
        args.extend_from_slice(extra);
        let expected = run(&[&args[..], &[reference, input.to_str().unwrap()]].concat());
        // stdin
        let out = Command::new(env!("CARGO_BIN_EXE_bonefish")).args(&args).args([reference, "-"])
            .stdin(Stdio::from(std::fs::File::open(input).unwrap())).output().unwrap();
        assert!(out.status.success(), "stdin run failed: {}", String::from_utf8_lossy(&out.stderr));
        let text: String = String::from_utf8(out.stdout).unwrap().lines()
            .filter(|l| !l.starts_with("@PG")).map(|l| format!("{}\n", l)).collect();
        assert!(text == expected, "stdin output differs for {}", input.display());
        // named pipe
        let fifo = dir.join("fifo");
        std::fs::remove_file(&fifo).ok();
        assert!(Command::new("mkfifo").arg(&fifo).status().unwrap().success());
        let (src, dst) = (input.clone(), fifo.clone());
        let writer = std::thread::spawn(move || {
            std::io::copy(&mut std::fs::File::open(src).unwrap(), &mut std::fs::File::create(dst).unwrap()).ok();
        });
        let out = run(&[&args[..], &[reference, fifo.to_str().unwrap()]].concat());
        writer.join().unwrap();
        assert!(out == expected, "pipe output differs for {}", input.display());
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// Wrapped (multi-line) FASTQ gives the same alignments as the four-line form.
#[test]
fn multiline_fastq_gives_same_output() {
    let dir = tmp_dir("wrap");
    let fq = reads_text();
    let mut wrapped = String::new();
    for rec in fq.lines().collect::<Vec<_>>().chunks(4) {
        wrapped.push_str(rec[0]); wrapped.push('\n');
        for c in rec[1].as_bytes().chunks(60) { wrapped.push_str(std::str::from_utf8(c).unwrap()); wrapped.push('\n'); }
        wrapped.push_str("+\n");
        for c in rec[3].as_bytes().chunks(60) { wrapped.push_str(std::str::from_utf8(c).unwrap()); wrapped.push('\n'); }
    }
    let p = dir.join("wrapped.fq");
    std::fs::write(&p, wrapped).unwrap();
    let reference = data("ref.fa.gz");
    let reads = data("reads.fq.gz");
    let a = run(&["-a", "-t", "2", reference.to_str().unwrap(), reads.to_str().unwrap()]);
    let b = run(&["-a", "-t", "2", reference.to_str().unwrap(), p.to_str().unwrap()]);
    assert!(a == b, "wrapped FASTQ output differs");
    std::fs::remove_dir_all(&dir).ok();
}

/// Malformed input fails (non-zero exit) instead of producing silently incomplete output.
#[test]
fn malformed_input_fails() {
    let dir = tmp_dir("bad");
    let reference = data("ref.fa.gz");
    let reference = reference.to_str().unwrap();
    let cases: [(&str, &str); 5] = [
        ("qual_mismatch.fq", "@r1\nACGTACGTAC\n+\nIIIII\n@r2\nACGT\n+\nIIII\n"),
        ("truncated.fq", "@r1\nACGTACGTAC\n+\nIIIIIIIIII\n@r2\nACGTACGT\n"),
        ("garbage.txt", "this is not a sequence file\n"),
        ("sam.txt", "@HD\tVN:1.6\n@SQ\tSN:x\tLN:10\n"),
        ("longname.fq", &format!("@{}\nACGT\n+\nIIII\n", "n".repeat(255))),
    ];
    for (name, text) in cases {
        let p = dir.join(name);
        std::fs::write(&p, text).unwrap();
        let err = run_fails(&["-a", "-t", "2", reference, p.to_str().unwrap()]);
        assert!(err.contains(name), "error should name the file: {err}");
    }
    let err = run_fails(&["-a", "-k", "40", reference, data("reads.fq.gz").to_str().unwrap()]);
    assert!(err.contains("-k"), "{err}");
    std::fs::remove_dir_all(&dir).ok();
}

/// A closed output pipe ends the run with an error instead of a hang. The reader must still have
/// input left when the write fails: a two-chunk read-ahead queue of 50 kb chunks, 10 Mb of reads.
#[test]
fn closed_output_pipe_exits() {
    use std::process::Stdio;
    let dir = tmp_dir("epipe");
    let reads = dir.join("reads.fq");
    std::fs::write(&reads, reads_text().repeat(10)).unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_bonefish"))
        .args(["-a", "-t", "2", "-K", "50k", data("ref.fa.gz").to_str().unwrap(), reads.to_str().unwrap()])
        .env("BONEFISH_LOOKAHEAD", "2")
        .stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    let mut stdout = child.stdout.take().unwrap();
    stdout.read_exact(&mut [0u8; 1000]).unwrap();
    drop(stdout);
    let start = std::time::Instant::now();
    let status = loop {
        if let Some(s) = child.try_wait().unwrap() { break s; }
        if start.elapsed() > std::time::Duration::from_secs(60) {
            child.kill().ok();
            panic!("bonefish still running 60 s after its output pipe closed");
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    };
    assert!(!status.success(), "a failed write should give a non-zero exit");
    std::fs::remove_dir_all(&dir).ok();
}

/// `-o x.bam` alone writes the sorted BAM (as --sort), options may follow the file arguments,
/// and a failing run (missing reference) leaves an existing output file untouched.
#[test]
fn bam_output_by_extension_and_option_order() {
    let dir = tmp_dir("ext");
    let reference = data("ref.fa.gz");
    let reads = data("reads.fq.gz");
    let (reference, reads) = (reference.to_str().unwrap(), reads.to_str().unwrap());
    let a = dir.join("a.bam");
    let b = dir.join("b.bam");
    run(&["-t", "2", "-o", a.to_str().unwrap(), reference, reads]);
    run(&["-a", "--sort", "-t", "2", "-o", b.to_str().unwrap(), reference, reads]);
    let records = |p: &Path| {
        let mut raw = Vec::new();
        flate2::read::MultiGzDecoder::new(std::fs::File::open(p).unwrap()).read_to_end(&mut raw).unwrap();
        let l_text = i32::from_le_bytes(raw[4..8].try_into().unwrap()) as usize;
        raw.split_off(8 + l_text) // references and records; the header text holds @PG CL
    };
    assert!(records(&a) == records(&b), "-o x.bam differs from --sort");
    assert!(dir.join("a.bam.bai").exists());
    let before = run(&["-a", "-t", "2", reference, reads]);
    let after = run(&[reference, reads, "-a", "-t", "2"]);
    assert!(before == after, "options after the file arguments changed the output");
    let keep = dir.join("keep.bam");
    std::fs::write(&keep, b"precious").unwrap();
    run_fails(&["-o", keep.to_str().unwrap(), "missing_reference.fa", reads]);
    assert_eq!(std::fs::read(&keep).unwrap(), b"precious");
    std::fs::remove_dir_all(&dir).ok();
}

/// Every SIMD path gives the same output: the kernels picked at run time (AVX-512 where the CPU
/// has it, e.g. on CI runners) against forced AVX2, SSE4.1 and scalar code, for SAM and PAF with
/// --cs. On arm64 only NEON exists, so this is x86_64-only.
#[cfg(target_arch = "x86_64")]
#[test]
fn simd_paths_give_same_output() {
    let reference = data("ref.fa.gz");
    let reads = data("reads.fq.gz");
    let (reference, reads) = (reference.to_str().unwrap(), reads.to_str().unwrap());
    let has_avx512 = std::arch::is_x86_feature_detected!("avx512bw");
    eprintln!("simd_paths_give_same_output: CPU has AVX-512BW: {has_avx512}");
    for args in [vec!["-a"], vec!["-c", "--cs"]] {
        let run_env = |env: Option<&str>| {
            let mut a: Vec<&str> = args.clone();
            a.extend(["-t", "2", reference, reads]);
            let mut c = Command::new(env!("CARGO_BIN_EXE_bonefish"));
            c.args(&a);
            if let Some(e) = env { c.env(e, "1"); }
            let out = c.output().expect("failed to run bonefish");
            assert!(out.status.success(), "{env:?} failed: {}", String::from_utf8_lossy(&out.stderr));
            String::from_utf8(out.stdout).unwrap().lines().filter(|l| !l.starts_with("@PG")).map(|l| format!("{l}\n")).collect::<String>()
        };
        let auto = run_env(None);
        for env in ["BONEFISH_FORCE_AVX2", "BONEFISH_FORCE_SSE", "BONEFISH_FORCE_SCALAR"] {
            assert!(run_env(Some(env)) == auto, "{env} output differs from the run-time kernels ({args:?}; AVX-512: {has_avx512})");
        }
    }
}

#[test]
fn progress_file_ends_done_and_output_is_unchanged() {
    // --progress writes one line, the fraction done and what is being done, without a terminal,
    // and changes neither the output nor what is logged.
    let dir = tmp_dir("progress");
    let progress = dir.join("progress.txt");
    let (reference, reads) = (data("ref.fa.gz"), data("reads.fq.gz"));
    let (reference, reads) = (reference.to_str().unwrap(), reads.to_str().unwrap());
    let plain = run(&["-a", "-t", "2", reference, reads]);
    let with = run(&["-a", "-t", "2", "--progress", progress.to_str().unwrap(), reference, reads]);
    assert_eq!(plain, with, "--progress changed the output");
    let line = std::fs::read_to_string(&progress).expect("the progress file");
    let (fraction, what) = line.trim_end().split_once('\t').expect("fraction and what, tab-separated");
    assert_eq!(fraction, "1.0000", "{line}");
    assert!(what.starts_with("done · "), "{line}");
    assert!(!dir.join("progress.tmp").exists(), "the file is renamed into place");
    // lrpipe names the file in the environment rather than with --progress.
    let from_env = dir.join("from-env.txt");
    let out = Command::new(env!("CARGO_BIN_EXE_bonefish"))
        .args(["-a", "-t", "2", reference, reads])
        .env("LRPIPE_PROGRESS", &from_env)
        .output()
        .expect("failed to run bonefish");
    assert!(out.status.success());
    assert!(std::fs::read_to_string(&from_env).expect("the file LRPIPE_PROGRESS names").starts_with("1.0000\tdone"));
    std::fs::remove_dir_all(&dir).ok();
}
