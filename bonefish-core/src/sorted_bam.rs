//! Coordinate-sorted, indexed BAM output (`bonefish --sort -o out.bam`), in place of
//! `bonefish -a | samtools sort --write-index`.
//!
//! The mapper's SAM text is parsed into BAM records as it is written (one writer thread; parsing
//! is cheap next to compression). Records collect in a memory batch. A full batch is sorted and
//! handed to a background thread that writes it as a temporary run, in chunks of a private format
//! ([`crate::run_codec`], much cheaper than the BGZF level 6 that samtools uses for its temporary
//! files), while the next batch fills. After the last read, the runs and the last
//! batch are merged and written as BGZF blocks compressed in parallel, and the BAI index is built
//! from the block offsets as they are written. One pool of threads reads and decompresses the runs,
//! further ahead in the runs the merge is taking records from: reads that arrive nearly in
//! coordinate order (an aligned file mapped again) give runs that are merged one after the other.
//!
//! Order is samtools sort's coordinate order: reference id (unmapped records last), position, then
//! reverse strand after forward, ties in input order. Records are encoded as htslib's `sam_parse1`
//! does (smallest integer type for `i` tags, CIGARs over 65535 operations in a `CG` tag), so
//! `samtools view` of the result equals that of `bonefish -a | samtools sort` record for record.

use std::collections::{BTreeMap, BinaryHeap, HashMap, VecDeque};
use std::cmp::Reverse;
use std::fs::File;
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use crate::run_codec::{Packer, Unpacker};

/// Uncompressed size limit of a BGZF block (htslib's BGZF_BLOCK_SIZE).
const BLOCK: usize = 0xff00;
/// Raw size of a compressed chunk in a temporary run.
const RUN_CHUNK: usize = 4 << 20;
/// BGZF blocks per compression job in the final merge.
const BLOCKS_PER_JOB: usize = 64;
/// Most chunks of one run read ahead of the merge.
const MAX_AHEAD: usize = 64;

pub struct SortConfig {
    /// Memory for record batches (two are alive at a time: one filling, one being spilled).
    pub mem: usize,
    /// Temporary run files are `<tmp_prefix>.NNNN.run`.
    pub tmp_prefix: String,
    /// Threads for compression.
    pub threads: usize,
    /// BGZF compression level of the output (htslib's default is 6).
    pub level: i32,
}

/// One batch of encoded records: `data` holds them back to back (each with its 4-byte
/// block_size), `ents` the sort key and offset of each, in input order.
#[derive(Default)]
struct Batch {
    data: Vec<u8>,
    ents: Vec<(u64, u64)>,
}

impl Batch {
    /// Stable sort by key (ties keep input order).
    fn sort(&mut self) {
        self.ents.sort_by_key(|e| e.0);
    }
    fn record(&self, off: u64) -> &[u8] {
        let o = off as usize;
        let n = u32::from_le_bytes(self.data[o..o + 4].try_into().unwrap()) as usize;
        &self.data[o..o + 4 + n]
    }
}

pub struct SortedBamWriter {
    cfg: SortConfig,
    out_path: String,
    partial: Vec<u8>,
    header: String,
    name2tid: HashMap<Vec<u8>, i32>,
    refs: Vec<(String, u32)>,
    header_done: bool,
    batch: Batch,
    spill_tx: Option<SyncSender<(Batch, PathBuf)>>,
    /// Batches back from the spill thread (to reuse their buffers), in spill order, with the
    /// chunks of the finished run; `None`: spill aborted.
    back_rx: Receiver<(Batch, Option<Vec<RunChunk>>)>,
    /// Set by `finish`: abandon a spill in progress, its batch is merged from memory instead.
    abort: Arc<std::sync::atomic::AtomicBool>,
    spill_thread: Option<JoinHandle<io::Result<()>>>,
    runs: Vec<PathBuf>,
    /// The chunks of each run that is back from the spill thread.
    run_chunks: Vec<Vec<RunChunk>>,
    spilled_records: u64,
    scratch: Vec<u32>,
}

/// Progress while writing a coordinate-sorted BAM and its index.
#[derive(Clone, Copy, Debug)]
pub enum BamProgress {
    /// Records written to the BAM and the total accepted by the sorter.
    Writing { done: u64, total: u64 },
    /// BAM output has been flushed and the BAI or CSI is being written.
    Indexing,
}

impl SortedBamWriter {
    pub fn new(out_path: &str, cfg: SortConfig) -> io::Result<Self> {
        if !(0..=12).contains(&cfg.level) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("BGZF compression level {} is not 0-12", cfg.level)));
        }
        // Fail early if the output can't be created.
        File::create(out_path)?;
        // Rendezvous: at most one batch filling and one being spilled.
        let (tx, rx) = mpsc::sync_channel::<(Batch, PathBuf)>(0);
        let (back_tx, back_rx) = mpsc::channel();
        let abort = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let spill_threads = (cfg.threads / 4).max(1);
        let ab = abort.clone();
        let spill_thread = std::thread::Builder::new().name("sort-spill".into()).spawn(move || -> io::Result<()> {
            while let Ok((batch, path)) = rx.recv() {
                let done = write_run(&batch, &path, spill_threads, &ab)?;
                if done.is_none() { let _ = std::fs::remove_file(&path); }
                if back_tx.send((batch, done)).is_err() { break; }
            }
            Ok(())
        })?;
        Ok(SortedBamWriter {
            cfg, out_path: out_path.to_string(), partial: Vec::new(), header: String::new(),
            name2tid: HashMap::new(), refs: Vec::new(), header_done: false, batch: Batch::default(),
            spill_tx: Some(tx), back_rx, abort, spill_thread: Some(spill_thread), runs: Vec::new(), run_chunks: Vec::new(), spilled_records: 0, scratch: Vec::new(),
        })
    }

    fn line(&mut self, line: &[u8]) -> io::Result<()> {
        if line.is_empty() { return Ok(()); }
        if line[0] == b'@' && !self.header_done {
            let text = std::str::from_utf8(line).map_err(|_| bad("non-UTF-8 header line"))?;
            if text.starts_with("@HD") {
                // As samtools sort: SO:coordinate; the query grouping no longer holds.
                let mut f: Vec<String> = text.split('\t').filter(|t| !t.starts_with("SO:") && !t.starts_with("GO:")).map(String::from).collect();
                f.insert(2.min(f.len()), "SO:coordinate".into());
                self.header.push_str(&f.join("\t"));
            } else {
                if text.starts_with("@SQ") {
                    let (mut sn, mut ln) = (None, None);
                    for t in text.split('\t') {
                        if let Some(v) = t.strip_prefix("SN:") { sn = Some(v.to_string()); }
                        if let Some(v) = t.strip_prefix("LN:") { ln = v.parse::<u32>().ok(); }
                    }
                    let (sn, ln) = (sn.ok_or_else(|| bad("@SQ without SN"))?, ln.ok_or_else(|| bad("@SQ without LN"))?);
                    self.name2tid.insert(sn.as_bytes().to_vec(), self.refs.len() as i32);
                    self.refs.push((sn, ln));
                }
                self.header.push_str(text);
            }
            self.header.push('\n');
            return Ok(());
        }
        self.header_done = true;
        let off = self.batch.data.len() as u64;
        let key = encode_record(line, &self.name2tid, &mut self.batch.data, &mut self.scratch)?;
        self.batch.ents.push((key, off));
        if self.batch.data.len() >= self.cfg.mem / 2 {
            self.spill()?;
        }
        Ok(())
    }

    fn spill(&mut self) -> io::Result<()> {
        // Next batch: reuse a spilled batch's buffers if one is back (no 2 GB regrowth).
        let next = match self.back_rx.try_recv() {
            Ok((mut b, chunks)) => { self.run_chunks.extend(chunks); b.data.clear(); b.ents.clear(); b }
            Err(_) => Batch { data: Vec::with_capacity(self.batch.data.capacity()), ents: Vec::with_capacity(self.batch.ents.capacity()) },
        };
        let mut b = std::mem::replace(&mut self.batch, next);
        b.sort();
        let path = PathBuf::from(format!("{}.{:04}.run", self.cfg.tmp_prefix, self.runs.len()));
        self.runs.push(path.clone());
        self.spilled_records += b.ents.len() as u64;
        if self.spill_tx.as_ref().unwrap().send((b, path)).is_err() {
            // The spill thread stopped: report its error.
            return Err(self.join_spill().err().unwrap_or_else(|| bad("spill thread stopped")));
        }
        Ok(())
    }

    fn join_spill(&mut self) -> io::Result<()> {
        self.spill_tx = None;
        match self.spill_thread.take() {
            Some(h) => h.join().map_err(|_| bad("spill thread panicked"))?,
            None => Ok(()),
        }
    }

    /// Merge everything into the sorted BAM and its index. Returns the number of records.
    pub fn finish(self) -> io::Result<u64> {
        self.finish_with_progress(|_| {})
    }

    /// Finish the BAM, reporting progress from the BAM writer thread.
    pub fn finish_with_progress(
        mut self,
        progress: impl Fn(BamProgress) + Send + 'static,
    ) -> io::Result<u64> {
        if !self.partial.is_empty() {
            let p = std::mem::take(&mut self.partial);
            self.line(&p)?;
        }
        let t0 = std::time::Instant::now();
        // A spill still being written is abandoned: its batch is still in memory.
        self.abort.store(true, std::sync::atomic::Ordering::Relaxed);
        self.join_spill()?;
        let mut mem_batches: Vec<Batch> = Vec::new();
        while let Ok((b, done)) = self.back_rx.try_recv() {
            match done {
                Some(chunks) => self.run_chunks.push(chunks),
                None => {
                    self.runs.pop(); // the abandoned run was the last one started
                    mem_batches.push(b);
                }
            }
        }
        let t1 = std::time::Instant::now();
        let mut last = std::mem::take(&mut self.batch);
        let total = self.spilled_records + last.ents.len() as u64;
        progress(BamProgress::Writing { done: 0, total });
        last.sort();
        mem_batches.push(last);
        let res = merge_and_write(&self.out_path, &self.header, &self.refs, (&self.runs, &self.run_chunks), mem_batches, &self.cfg, Progress { total, report: progress });
        if std::env::var_os("BONEFISH_SORT_TIMING").is_some() {
            eprintln!("[sort] wait for last spill {:.2}s, merge+write {:.2}s, {} runs", (t1 - t0).as_secs_f64(), t1.elapsed().as_secs_f64(), self.runs.len());
        }
        for r in &self.runs { let _ = std::fs::remove_file(r); }
        res
    }
}

impl Drop for SortedBamWriter {
    fn drop(&mut self) {
        self.abort.store(true, std::sync::atomic::Ordering::Relaxed);
        let _ = self.join_spill();
        for r in &self.runs { let _ = std::fs::remove_file(r); }
    }
}

impl Write for SortedBamWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let mut start = 0;
        while let Some(nl) = memchr::memchr(b'\n', &buf[start..]) {
            let end = start + nl;
            if self.partial.is_empty() {
                self.line(&buf[start..end])?;
            } else {
                let mut p = std::mem::take(&mut self.partial);
                p.extend_from_slice(&buf[start..end]);
                self.line(&p)?;
            }
            start = end + 1;
        }
        self.partial.extend_from_slice(&buf[start..]);
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> { Ok(()) }
}

/// `Write` handle that forwards to a shared writer, so the caller can `finish` it afterwards.
pub struct SharedSink(pub std::sync::Arc<std::sync::Mutex<Option<SortedBamWriter>>>);

impl Write for SharedSink {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.lock().unwrap().as_mut().ok_or_else(|| bad("sorted output already finished"))?.write(buf)
    }
    fn flush(&mut self) -> io::Result<()> { Ok(()) }
}

fn bad(msg: &str) -> io::Error { io::Error::new(io::ErrorKind::InvalidData, msg.to_string()) }

// ───────────────────────── SAM text → BAM record ─────────────────────────

const SEQ_NT16: [u8; 256] = {
    let mut t = [15u8; 256];
    let s = b"=ACMGRSVTWYHKDBN";
    let mut i = 0;
    while i < 16 {
        t[s[i] as usize] = i as u8;
        t[s[i].to_ascii_lowercase() as usize] = i as u8;
        i += 1;
    }
    t
};

fn cigar_code(c: u8) -> Option<u32> {
    Some(match c { b'M' => 0, b'I' => 1, b'D' => 2, b'N' => 3, b'S' => 4, b'H' => 5, b'P' => 6, b'=' => 7, b'X' => 8, _ => return None })
}

fn parse_i64(s: &[u8]) -> io::Result<i64> {
    std::str::from_utf8(s).ok().and_then(|t| t.parse::<i64>().ok()).ok_or_else(|| bad("bad integer field"))
}

/// htslib's hts_reg2bin(beg, end, 14, 5) for BAI.
#[allow(clippy::eq_op)] // level offsets spelled as in htslib, incl. ((1 << 3) - 1) / 7
pub fn reg2bin(beg: i64, end: i64) -> u32 {
    let end = end - 1;
    if beg >> 14 == end >> 14 { return (((1 << 15) - 1) / 7 + (beg >> 14)) as u32; }
    if beg >> 17 == end >> 17 { return (((1 << 12) - 1) / 7 + (beg >> 17)) as u32; }
    if beg >> 20 == end >> 20 { return (((1 << 9) - 1) / 7 + (beg >> 20)) as u32; }
    if beg >> 23 == end >> 23 { return (((1 << 6) - 1) / 7 + (beg >> 23)) as u32; }
    if beg >> 26 == end >> 26 { return (((1 << 3) - 1) / 7 + (beg >> 26)) as u32; }
    0
}

/// htslib's hts_reg2bin for any number of levels (BAI: `reg2bin`, 14 and 5 levels).
fn reg2bin_lvls(beg: i64, end: i64, min_shift: i32, n_lvls: i32) -> u32 {
    let end = end - 1;
    let (mut s, mut t, mut l) = (min_shift, ((1i64 << (3 * n_lvls)) - 1) / 7, n_lvls);
    while l > 0 {
        if beg >> s == end >> s { return (t + (beg >> s)) as u32; }
        l -= 1;
        s += 3;
        t -= 1i64 << (3 * l);
    }
    0
}

/// First 16 kb window covered by `bin` (htslib's hts_bin_bot).
fn bin_bot(bin: u32, n_lvls: i32) -> usize {
    let (mut l, mut b) = (0, bin);
    while b != 0 { l += 1; b = (b - 1) >> 3; }
    ((bin as i64 - ((1i64 << (3 * l)) - 1) / 7) << (3 * (n_lvls - l))) as usize
}

/// Index levels: 5 (BAI) when every reference fits in 2^29 bases, else as many as a CSI index
/// with 16 kb windows needs for the longest one (htslib's rule).
fn index_levels(refs: &[(String, u32)]) -> i32 {
    let max_len = refs.iter().map(|r| r.1 as i64).max().unwrap_or(0);
    if max_len <= 1 << 29 { return 5; }
    let (mut n_lvls, mut s) = (0, 1i64 << 14);
    while max_len + 256 > s { n_lvls += 1; s <<= 3; }
    n_lvls
}

/// Sort key in samtools' coordinate order (tid as unsigned, so unmapped -1 sorts last).
fn sort_key(tid: i32, pos: i32, flag: u16) -> u64 {
    ((tid as u32 as u64) << 32) | (((pos as i64 + 1) as u64 & 0x7fff_ffff) << 1) | ((flag >> 4) & 1) as u64
}

/// Tab-separated fields of a SAM line (as `line.split(|&b| b == b'\t')`).
struct TabFields<'a> { rest: Option<&'a [u8]> }

impl<'a> Iterator for TabFields<'a> {
    type Item = &'a [u8];
    #[inline]
    fn next(&mut self) -> Option<&'a [u8]> {
        let r = self.rest?;
        match memchr::memchr(b'\t', r) {
            Some(i) => { self.rest = Some(&r[i + 1..]); Some(&r[..i]) }
            None => { self.rest = None; Some(r) }
        }
    }
}

/// Append one SAM line as a BAM record (with block_size) to `out`; returns its sort key.
fn encode_record(line: &[u8], name2tid: &HashMap<Vec<u8>, i32>, out: &mut Vec<u8>, cig: &mut Vec<u32>) -> io::Result<u64> {
    // Fields split with memchr (SIMD) rather than a per-byte closure over the long SEQ/QUAL.
    let mut f = TabFields { rest: Some(line) };
    let mut next = || f.next().ok_or_else(|| bad("SAM line with fewer than 11 fields"));
    let qname = next()?;
    if qname.is_empty() || qname.len() > 254 {
        return Err(bad("read name empty or longer than 254 characters (the SAM/BAM limit)"));
    }
    let flag = parse_i64(next()?)? as u16;
    let rname = next()?;
    let pos = parse_i64(next()?)? - 1;
    let mapq = parse_i64(next()?)? as u8;
    let cigar = next()?;
    let rnext = next()?;
    let pnext = parse_i64(next()?)? - 1;
    let tlen = parse_i64(next()?)? as i32;
    let seq = next()?;
    let qual = next()?;
    let tid = |n: &[u8]| -> io::Result<i32> {
        if n == b"*" { Ok(-1) } else { name2tid.get(n).copied().ok_or_else(|| bad("reference not in header")) }
    };
    let ref_id = tid(rname)?;
    let mate_id = if rnext == b"=" { ref_id } else { tid(rnext)? };

    cig.clear();
    let mut rlen: i64 = 0;
    if cigar != b"*" {
        let mut n: u32 = 0;
        for &c in cigar {
            if c.is_ascii_digit() { n = n * 10 + (c - b'0') as u32; continue; }
            let op = cigar_code(c).ok_or_else(|| bad("bad CIGAR operation"))?;
            if matches!(op, 0 | 2 | 3 | 7 | 8) { rlen += n as i64; }
            cig.push(n << 4 | op);
            n = 0;
        }
    }
    let l_seq = if seq == b"*" { 0 } else { seq.len() };
    // htslib: bin from the alignment end (pos + 1 when unmapped or without reference span).
    let end = if flag & 4 == 0 && rlen > 0 { pos + rlen } else { pos + 1 };
    let bin = reg2bin(pos, end);
    let long_cigar = cig.len() > 0xffff;

    let start = out.len();
    out.extend_from_slice(&[0u8; 4]); // block_size, patched below
    out.extend_from_slice(&ref_id.to_le_bytes());
    out.extend_from_slice(&(pos as i32).to_le_bytes());
    out.push((qname.len() + 1) as u8);
    out.push(mapq);
    out.extend_from_slice(&(bin as u16).to_le_bytes());
    out.extend_from_slice(&(if long_cigar { 2 } else { cig.len() as u16 }).to_le_bytes());
    out.extend_from_slice(&flag.to_le_bytes());
    out.extend_from_slice(&(l_seq as i32).to_le_bytes());
    out.extend_from_slice(&mate_id.to_le_bytes());
    out.extend_from_slice(&(pnext as i32).to_le_bytes());
    out.extend_from_slice(&tlen.to_le_bytes());
    out.extend_from_slice(qname);
    out.push(0);
    if long_cigar {
        // As htslib's bam_write1: placeholder <l_seq>S<rlen>N, real CIGAR in a CG:B:I tag.
        out.extend_from_slice(&((l_seq as u32) << 4 | 4).to_le_bytes());
        out.extend_from_slice(&((rlen as u32) << 4 | 3).to_le_bytes());
    } else {
        for &c in cig.iter() { out.extend_from_slice(&c.to_le_bytes()); }
    }
    if l_seq > 0 {
        out.reserve(l_seq.div_ceil(2) + l_seq);
        let (pairs, odd) = seq.as_chunks::<2>();
        out.extend(pairs.iter().map(|&[a, b]| SEQ_NT16[a as usize] << 4 | SEQ_NT16[b as usize]));
        if let [b] = odd { out.push(SEQ_NT16[*b as usize] << 4); }
        if qual == b"*" {
            out.extend(std::iter::repeat_n(0xffu8, l_seq));
        } else {
            if qual.len() != l_seq { return Err(bad("SEQ and QUAL lengths differ")); }
            out.extend(qual.iter().map(|&q| q.wrapping_sub(33)));
        }
    }
    for tag in f {
        encode_aux(tag, out)?;
    }
    if long_cigar {
        out.extend_from_slice(b"CGBI");
        out.extend_from_slice(&(cig.len() as u32).to_le_bytes());
        for &c in cig.iter() { out.extend_from_slice(&c.to_le_bytes()); }
    }
    let block_size = (out.len() - start - 4) as u32;
    out[start..start + 4].copy_from_slice(&block_size.to_le_bytes());
    Ok(sort_key(ref_id, pos as i32, flag))
}

fn push_int(v: i64, out: &mut Vec<u8>) {
    // htslib sam_parse1: smallest type that holds the value.
    if v < 0 {
        if v >= i8::MIN as i64 { out.push(b'c'); out.push(v as i8 as u8); }
        else if v >= i16::MIN as i64 { out.push(b's'); out.extend_from_slice(&(v as i16).to_le_bytes()); }
        else { out.push(b'i'); out.extend_from_slice(&(v as i32).to_le_bytes()); }
    } else if v <= u8::MAX as i64 { out.push(b'C'); out.push(v as u8); }
    else if v <= u16::MAX as i64 { out.push(b'S'); out.extend_from_slice(&(v as u16).to_le_bytes()); }
    else { out.push(b'I'); out.extend_from_slice(&(v as u32).to_le_bytes()); }
}

fn parse_f32(s: &[u8]) -> io::Result<f32> {
    // htslib: (float)strtod(...), i.e. through double.
    std::str::from_utf8(s).ok().and_then(|t| t.parse::<f64>().ok()).map(|x| x as f32).ok_or_else(|| bad("bad float"))
}

fn encode_aux(tag: &[u8], out: &mut Vec<u8>) -> io::Result<()> {
    if tag.len() < 5 || tag[2] != b':' || tag[4] != b':' { return Err(bad("bad optional field")); }
    out.extend_from_slice(&tag[..2]);
    let val = &tag[5..];
    match tag[3] {
        b'A' => { out.push(b'A'); out.push(*val.first().ok_or_else(|| bad("empty A field"))?); }
        b'i' => push_int(parse_i64(val)?, out),
        b'f' => { out.push(b'f'); out.extend_from_slice(&parse_f32(val)?.to_le_bytes()); }
        b'Z' | b'H' => { out.push(tag[3]); out.extend_from_slice(val); out.push(0); }
        b'B' => {
            let sub = *val.first().ok_or_else(|| bad("empty B field"))?;
            out.push(b'B');
            out.push(sub);
            let cnt_at = out.len();
            out.extend_from_slice(&[0u8; 4]);
            let mut n = 0u32;
            if val.len() > 1 {
                for v in val[2..].split(|&b| b == b',') {
                    match sub {
                        b'c' => out.push(parse_i64(v)? as i8 as u8),
                        b'C' => out.push(parse_i64(v)? as u8),
                        b's' => out.extend_from_slice(&(parse_i64(v)? as i16).to_le_bytes()),
                        b'S' => out.extend_from_slice(&(parse_i64(v)? as u16).to_le_bytes()),
                        b'i' => out.extend_from_slice(&(parse_i64(v)? as i32).to_le_bytes()),
                        b'I' => out.extend_from_slice(&(parse_i64(v)? as u32).to_le_bytes()),
                        b'f' => out.extend_from_slice(&parse_f32(v)?.to_le_bytes()),
                        _ => return Err(bad("bad B array type")),
                    }
                    n += 1;
                }
            }
            out[cnt_at..cnt_at + 4].copy_from_slice(&n.to_le_bytes());
        }
        _ => return Err(bad("unknown optional field type")),
    }
    Ok(())
}

// ───────────────────────── temporary runs ─────────────────────────

/// One compressed chunk of a run, holding whole records.
struct RunChunk {
    /// Where the chunk starts in the run's file.
    off: u64,
    comp_len: usize,
    raw_len: usize,
}

/// Read-locked while a temporary run file is created; [`stop_new_runs`] write-locks it.
static NEW_RUNS: std::sync::RwLock<bool> = std::sync::RwLock::new(true);

/// Stops temporary runs from being created: once this returns, none is being created, and a
/// thread about to create one waits instead. For removing the runs before exiting on a signal.
pub fn stop_new_runs() {
    *NEW_RUNS.write().unwrap_or_else(|e| e.into_inner()) = false;
}

fn create_run(path: &PathBuf) -> io::Result<File> {
    let open = NEW_RUNS.read().unwrap_or_else(|e| e.into_inner());
    if !*open {
        drop(open);
        loop { std::thread::park(); }
    }
    File::create(path)
}

/// Write a sorted batch as a run of packed chunks and return where they are, or None
/// (file incomplete) if `abort` was set meanwhile.
fn write_run(b: &Batch, path: &PathBuf, threads: usize, abort: &std::sync::atomic::AtomicBool) -> io::Result<Option<Vec<RunChunk>>> {
    let mut w = BufWriter::with_capacity(1 << 20, create_run(path)?);
    let mut chunks: Vec<RunChunk> = Vec::new();
    let mut off = 0u64;
    let mut group: Vec<Vec<u8>> = Vec::new();
    let mut cur = Vec::with_capacity(RUN_CHUNK + 65536);
    let mut flush = |group: &mut Vec<Vec<u8>>, w: &mut BufWriter<File>| -> io::Result<bool> {
        if abort.load(std::sync::atomic::Ordering::Relaxed) { return Ok(false); }
        let comp = pack_all(group, threads)?;
        for (raw, c) in group.iter().zip(&comp) {
            w.write_all(c)?;
            chunks.push(RunChunk { off, comp_len: c.len(), raw_len: raw.len() });
            off += c.len() as u64;
        }
        group.clear();
        Ok(true)
    };
    for &(_, off) in &b.ents {
        cur.extend_from_slice(b.record(off));
        if cur.len() >= RUN_CHUNK {
            group.push(std::mem::replace(&mut cur, Vec::with_capacity(RUN_CHUNK + 65536)));
            if group.len() >= 4 * threads && !flush(&mut group, &mut w)? { return Ok(None); }
        }
    }
    if !cur.is_empty() { group.push(cur); }
    if !group.is_empty() && !flush(&mut group, &mut w)? { return Ok(None); }
    w.flush()?;
    Ok(Some(chunks))
}

/// A DEFLATE level 0-12 (`SortedBamWriter::new` checks the output level).
fn zlevel(lvl: i32) -> zflate::CompressionLevel {
    u8::try_from(lvl).ok().and_then(zflate::CompressionLevel::new).expect("DEFLATE level 0-12")
}

/// Pack the records of every buffer on up to `threads` threads, in order.
fn pack_all(bufs: &[Vec<u8>], threads: usize) -> io::Result<Vec<Vec<u8>>> {
    let mut out: Vec<Vec<u8>> = vec![Vec::new(); bufs.len()];
    let per = bufs.len().div_ceil(threads.max(1)).max(1);
    std::thread::scope(|s| {
        let packing: Vec<_> = bufs.chunks(per).zip(out.chunks_mut(per)).map(|(bs, os)| s.spawn(move || -> io::Result<()> {
            let mut packer = Packer::new();
            for (b, o) in bs.iter().zip(os) { *o = packer.pack(b)?; }
            Ok(())
        })).collect();
        packing.into_iter().try_for_each(|h| h.join().map_err(|_| bad("spill thread panicked"))?)
    })?;
    Ok(out)
}

static RUN_WAIT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static RUN_READ_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static RUN_DEC_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A chunk to read back: from `file`, `off` and `comp_len` as in [`RunChunk`].
struct ChunkJob { file: Arc<Mutex<File>>, off: u64, comp_len: usize, raw_len: usize, done: SyncSender<io::Result<Vec<u8>>> }

/// Threads that read and decompress the chunks of all runs, in the order they are asked for.
struct ChunkPool {
    jobs: mpsc::Sender<ChunkJob>,
    /// Buffers of used chunks, for the next ones.
    spare: Arc<Mutex<Vec<Vec<u8>>>>,
    /// Chunks asked for and not yet used up, over all runs, and the number above which runs stop
    /// reading further ahead.
    held: usize,
    max_held: usize,
}

impl ChunkPool {
    fn new(threads: usize, max_held: usize) -> io::Result<ChunkPool> {
        let (jobs, job_rx) = mpsc::channel::<ChunkJob>();
        let job_rx = Arc::new(Mutex::new(job_rx));
        let spare: Arc<Mutex<Vec<Vec<u8>>>> = Arc::default();
        for _ in 0..threads.max(1) {
            let (jobs, spare) = (Arc::clone(&job_rx), Arc::clone(&spare));
            std::thread::Builder::new().name("sort-dec".into()).spawn(move || {
                let mut d = Unpacker::new();
                let mut comp = Vec::new();
                loop {
                    let job = jobs.lock().unwrap().recv();
                    let Ok(job) = job else { break };
                    let mut raw = spare.lock().unwrap().pop().unwrap_or_default();
                    let _ = job.done.send(read_chunk(&job, &mut d, &mut comp, &mut raw).map(|()| raw));
                }
            })?;
        }
        Ok(ChunkPool { jobs, spare, held: 0, max_held })
    }
}

/// Read a chunk through `comp` and unpack it to `raw`.
fn read_chunk(job: &ChunkJob, d: &mut Unpacker, comp: &mut Vec<u8>, raw: &mut Vec<u8>) -> io::Result<()> {
    let t0 = std::time::Instant::now();
    comp.resize(job.comp_len, 0);
    {
        let mut f = job.file.lock().unwrap();
        f.seek(SeekFrom::Start(job.off))?;
        f.read_exact(comp)?;
    }
    let t1 = std::time::Instant::now();
    d.unpack(comp, job.raw_len, raw)?;
    RUN_READ_NS.fetch_add((t1 - t0).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    RUN_DEC_NS.fetch_add(t1.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    Ok(())
}

/// Reads a run back in order, its chunks prepared ahead by a [`ChunkPool`].
struct RunReader<'a> {
    file: Arc<Mutex<File>>,
    /// Chunks not yet asked for.
    chunks: std::slice::Iter<'a, RunChunk>,
    /// Chunks asked for, in order.
    ahead: VecDeque<Receiver<io::Result<Vec<u8>>>>,
    /// Chunks to have asked for: doubles with every chunk used, so the runs in use get most of
    /// the pool and its memory.
    depth: usize,
    buf: Vec<u8>,
    /// Current record: buf[cur.0..cur.1].
    cur: (usize, usize),
}

impl<'a> RunReader<'a> {
    fn open(path: &PathBuf, chunks: &'a [RunChunk], pool: &mut ChunkPool) -> io::Result<RunReader<'a>> {
        let mut r = RunReader { file: Arc::new(Mutex::new(File::open(path)?)), chunks: chunks.iter(), ahead: VecDeque::new(), depth: 1, buf: Vec::new(), cur: (0, 0) };
        r.ask(pool)?;
        Ok(r)
    }

    /// Ask for the next chunks: one at least, up to `depth` while the pool's limit allows it.
    fn ask(&mut self, pool: &mut ChunkPool) -> io::Result<()> {
        while self.ahead.is_empty() || (self.ahead.len() < self.depth && pool.held < pool.max_held) {
            let Some(c) = self.chunks.next() else { break };
            let (done, chunk) = mpsc::sync_channel(1);
            let job = ChunkJob { file: Arc::clone(&self.file), off: c.off, comp_len: c.comp_len, raw_len: c.raw_len, done };
            pool.jobs.send(job).map_err(|_| bad("run decoders stopped"))?;
            self.ahead.push_back(chunk);
            pool.held += 1;
        }
        Ok(())
    }

    /// Move to the next record; returns its sort key, or None at the end.
    fn advance(&mut self, pool: &mut ChunkPool) -> io::Result<Option<u64>> {
        if self.cur.1 >= self.buf.len() {
            if self.buf.capacity() > 0 {
                pool.spare.lock().unwrap().push(std::mem::take(&mut self.buf));
                pool.held -= 1;
            }
            let Some(chunk) = self.ahead.pop_front() else { return Ok(None) };
            self.depth = (2 * self.depth).min(MAX_AHEAD);
            self.ask(pool)?;
            let tw = std::time::Instant::now();
            self.buf = chunk.recv().map_err(|_| bad("run decoder stopped"))??;
            RUN_WAIT_NS.fetch_add(tw.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            self.cur = (0, 0);
        }
        let o = self.cur.1;
        let n = u32::from_le_bytes(self.buf[o..o + 4].try_into().unwrap()) as usize;
        self.cur = (o, o + 4 + n);
        Ok(Some(record_key(self.current())))
    }

    /// The current record (with block_size).
    fn current(&self) -> &[u8] {
        &self.buf[self.cur.0..self.cur.1]
    }
}

/// Sort key of an encoded record.
fn record_key(r: &[u8]) -> u64 {
    let tid = i32::from_le_bytes(r[4..8].try_into().unwrap());
    let pos = i32::from_le_bytes(r[8..12].try_into().unwrap());
    let flag = u16::from_le_bytes(r[18..20].try_into().unwrap());
    sort_key(tid, pos, flag)
}

// ───────────────────────── merge, BGZF output, BAI ─────────────────────────

/// Index fields of one record, with its position in the uncompressed stream:
/// (block number, offset in block) at its start and end.
struct RecMeta { tid: i32, beg: i64, end: i64, bin: u32, mapped: bool, sb: u64, so: u32, eb: u64, eo: u32 }

fn rec_meta(r: &[u8], sb: u64, so: u32, eb: u64, eo: u32) -> RecMeta {
    let tid = i32::from_le_bytes(r[4..8].try_into().unwrap());
    let pos = i32::from_le_bytes(r[8..12].try_into().unwrap()) as i64;
    let l_name = r[12] as usize;
    let n_cig = u16::from_le_bytes(r[16..18].try_into().unwrap()) as usize;
    let flag = u16::from_le_bytes(r[18..20].try_into().unwrap());
    let bin = u16::from_le_bytes(r[14..16].try_into().unwrap()) as u32;
    let mapped = flag & 4 == 0;
    let mut rlen: i64 = 0;
    let cig_at = 36 + l_name;
    // A long CIGAR is stored as <l_seq>S<rlen>N with the real one in CG: the N carries rlen.
    for op in r[cig_at..cig_at + 4 * n_cig].as_chunks::<4>().0 {
        let c = u32::from_le_bytes(*op);
        if matches!(c & 15, 0 | 2 | 3 | 7 | 8) { rlen += (c >> 4) as i64; }
    }
    let end = if mapped && rlen > 0 { pos + rlen } else { pos + 1 };
    RecMeta { tid, beg: pos, end, bin, mapped, sb, so, eb, eo }
}

/// Append one BGZF block made from raw data.
fn push_bgzf_block(raw: &[u8], deflated: &[u8], b: &mut Vec<u8>) {
    let total = 18 + deflated.len() + 8;
    b.reserve(total);
    b.extend_from_slice(&[0x1f, 0x8b, 8, 4, 0, 0, 0, 0, 0, 0xff, 6, 0, b'B', b'C', 2, 0]);
    b.extend_from_slice(&((total - 1) as u16).to_le_bytes());
    b.extend_from_slice(deflated);
    b.extend_from_slice(&zflate::crc32(0, raw).to_le_bytes());
    b.extend_from_slice(&(raw.len() as u32).to_le_bytes());
}

const BGZF_EOF: [u8; 28] = [0x1f, 0x8b, 8, 4, 0, 0, 0, 0, 0, 0xff, 6, 0, 0x42, 0x43, 2, 0, 0x1b, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// Per-reference BAI/CSI state, filled as records are written.
#[derive(Default)]
struct RefIndex {
    bins: HashMap<u32, Vec<(u64, u64)>>,
    linear: Vec<u64>,
    off_beg: u64,
    off_end: u64,
    n_mapped: u64,
    n_unmapped: u64,
    seen: bool,
}

/// A BAI index, or a CSI index (`n_lvls` > 5) when a reference is longer than BAI can address
/// (2^29 bases, e.g. many plant chromosomes).
struct Indexer { refs: Vec<RefIndex>, n_no_coor: u64, n_lvls: i32 }

impl Indexer {
    fn push(&mut self, m: &RecMeta, vbeg: u64, vend: u64) {
        if m.tid < 0 { self.n_no_coor += 1; return; }
        let r = &mut self.refs[m.tid as usize];
        if !r.seen { r.seen = true; r.off_beg = vbeg; }
        r.off_end = vend;
        if m.mapped { r.n_mapped += 1; } else { r.n_unmapped += 1; }
        // The record's 16-bit bin field is BAI's; CSI bins come from the coordinates.
        let bin = if self.n_lvls == 5 { m.bin } else { reg2bin_lvls(m.beg, m.end, 14, self.n_lvls) };
        let chunks = r.bins.entry(bin).or_default();
        match chunks.last_mut() {
            Some(c) if c.1 == vbeg => c.1 = vend,
            _ => chunks.push((vbeg, vend)),
        }
        if m.mapped {
            let (b, e) = (m.beg.max(0), m.end.max(1));
            let (w0, w1) = ((b >> 14) as usize, ((e - 1) >> 14) as usize);
            if r.linear.len() <= w1 { r.linear.resize(w1 + 1, u64::MAX); }
            for w in w0..=w1 {
                if r.linear[w] == u64::MAX { r.linear[w] = vbeg; }
            }
        }
    }

    /// htslib's `compress_binning` (hts_idx_finish): a bin whose chunks span less than 64 KB of
    /// compressed file moves into its parent bin (when that exists), deepest level first; then
    /// each bin's chunks that start in the BGZF block where the previous chunk ends are merged.
    /// Without it, a region query seeks to and inflates the same block once per tiny chunk
    /// (longphase phased 4.5x slower on such an index).
    fn compress_binning(bins: &mut HashMap<u32, Vec<(u64, u64)>>, n_lvls: i32) {
        const MIN_MARKER_DIST: u64 = 0x10000;
        let n_bins = (((1u64 << (3 * n_lvls + 3)) - 1) / 7) as u32;
        for l in (1..=n_lvls).rev() {
            let start = (((1u64 << (3 * l)) - 1) / 7) as u32;
            let keys: Vec<u32> = bins.keys().copied().filter(|&b| b >= start && b < n_bins).collect();
            for b in keys {
                let Some(p) = bins.get_mut(&b) else { continue };
                if l < n_lvls && p.len() > 1 { p.sort_unstable_by_key(|c| c.0); }
                let span = (p[p.len() - 1].1 >> 16).wrapping_sub(p[0].0 >> 16);
                let parent = (b - 1) >> 3;
                if span < MIN_MARKER_DIST && bins.contains_key(&parent) {
                    let moved = bins.remove(&b).unwrap();
                    bins.get_mut(&parent).unwrap().extend(moved);
                }
            }
        }
        if let Some(p) = bins.get_mut(&0) { p.sort_unstable_by_key(|c| c.0); }
        for (&b, p) in bins.iter_mut() {
            if b >= n_bins || p.is_empty() { continue; }
            let mut m = 0;
            for l in 1..p.len() {
                if p[m].1 >> 16 >= p[l].0 >> 16 {
                    if p[m].1 < p[l].1 { p[m].1 = p[l].1; }
                } else {
                    m += 1;
                    p[m] = p[l];
                }
            }
            p.truncate(m + 1);
        }
    }

    /// Writes `bam_path`.bai, or `bam_path`.csi for a CSI index (removing a stale index of the
    /// other kind, which readers could otherwise pick up).
    fn write(&mut self, bam_path: &str) -> io::Result<()> {
        for r in &mut self.refs { Self::compress_binning(&mut r.bins, self.n_lvls); }
        let (ext, stale) = if self.n_lvls == 5 { ("bai", "csi") } else { ("csi", "bai") };
        let _ = std::fs::remove_file(format!("{bam_path}.{stale}"));
        if self.n_lvls > 5 { return self.write_csi(&format!("{bam_path}.{ext}")); }
        let path = format!("{bam_path}.{ext}");
        let mut w = BufWriter::new(File::create(path)?);
        w.write_all(b"BAI\x01")?;
        w.write_all(&(self.refs.len() as i32).to_le_bytes())?;
        for r in &mut self.refs {
            if !r.seen {
                w.write_all(&0i32.to_le_bytes())?; // n_bin
                w.write_all(&0i32.to_le_bytes())?; // n_intv
                continue;
            }
            let mut bins: Vec<(&u32, &Vec<(u64, u64)>)> = r.bins.iter().collect();
            bins.sort_by_key(|b| *b.0);
            w.write_all(&((bins.len() + 1) as i32).to_le_bytes())?;
            for (bin, chunks) in bins {
                w.write_all(&bin.to_le_bytes())?;
                w.write_all(&(chunks.len() as i32).to_le_bytes())?;
                for &(a, b) in chunks { w.write_all(&a.to_le_bytes())?; w.write_all(&b.to_le_bytes())?; }
            }
            // Pseudo-bin 37450: offsets of the reference's records and its mapped/unmapped counts.
            w.write_all(&37450u32.to_le_bytes())?;
            w.write_all(&2i32.to_le_bytes())?;
            for v in [r.off_beg, r.off_end, r.n_mapped, r.n_unmapped] { w.write_all(&v.to_le_bytes())?; }
            fill_linear(&mut r.linear, r.off_beg);
            w.write_all(&(r.linear.len() as i32).to_le_bytes())?;
            for v in &r.linear { w.write_all(&v.to_le_bytes())?; }
        }
        w.write_all(&self.n_no_coor.to_le_bytes())?;
        w.flush()
    }

    /// CSI (htslib's layout for BAM: 16 kb windows, no aux data, BGZF-compressed). Each bin
    /// carries the offset of its first window in place of BAI's separate linear index.
    fn write_csi(&mut self, path: &str) -> io::Result<()> {
        let n_lvls = self.n_lvls;
        let meta_bin = (((1u64 << (3 * n_lvls + 3)) - 1) / 7 + 1) as u32;
        let mut raw: Vec<u8> = Vec::new();
        raw.extend_from_slice(b"CSI\x01");
        for v in [14i32, n_lvls, 0, self.refs.len() as i32] { raw.extend_from_slice(&v.to_le_bytes()); }
        for r in &mut self.refs {
            if !r.seen {
                raw.extend_from_slice(&0i32.to_le_bytes());
                continue;
            }
            fill_linear(&mut r.linear, r.off_beg);
            let mut bins: Vec<(&u32, &Vec<(u64, u64)>)> = r.bins.iter().collect();
            bins.sort_by_key(|b| *b.0);
            raw.extend_from_slice(&((bins.len() + 1) as i32).to_le_bytes());
            for (&bin, chunks) in bins {
                let bot = bin_bot(bin, n_lvls);
                let loff = if bot < r.linear.len() { r.linear[bot] } else { 0 };
                raw.extend_from_slice(&bin.to_le_bytes());
                raw.extend_from_slice(&loff.to_le_bytes());
                raw.extend_from_slice(&(chunks.len() as i32).to_le_bytes());
                for &(a, b) in chunks { raw.extend_from_slice(&a.to_le_bytes()); raw.extend_from_slice(&b.to_le_bytes()); }
            }
            raw.extend_from_slice(&meta_bin.to_le_bytes());
            raw.extend_from_slice(&0u64.to_le_bytes());
            raw.extend_from_slice(&2i32.to_le_bytes());
            for v in [r.off_beg, r.off_end, r.n_mapped, r.n_unmapped] { raw.extend_from_slice(&v.to_le_bytes()); }
        }
        raw.extend_from_slice(&self.n_no_coor.to_le_bytes());
        let mut w = BufWriter::new(File::create(path)?);
        let mut c = zflate::Compressor::new(zflate::CompressionLevel::DEFAULT);
        let (mut tmp, mut block) = (Vec::new(), Vec::new());
        for chunk in raw.chunks(0xff00) {
            tmp.resize(zflate::deflate_compress_bound(chunk.len()), 0);
            let n = c.deflate_compress(chunk, &mut tmp).map_err(|_| bad("deflate failed"))?;
            block.clear();
            push_bgzf_block(chunk, &tmp[..n], &mut block);
            w.write_all(&block)?;
        }
        w.write_all(&BGZF_EOF)?;
        w.flush()
    }
}

/// Linear index windows no record overlaps get the offset of the next window's first record, as
/// `samtools index` writes them (nothing before it can overlap them); any trailing ones the last.
fn fill_linear(linear: &mut [u64], off_beg: u64) {
    let mut next = u64::MAX;
    for v in linear.iter_mut().rev() { if *v == u64::MAX { *v = next; } else { next = *v; } }
    let mut prev = off_beg;
    for v in linear.iter_mut() { if *v == u64::MAX { *v = prev; } else { prev = *v; } }
}

/// Where `merge_and_write` reports progress, and the number of records it will write.
struct Progress<F> { total: u64, report: F }

/// A compression job: the raw data of consecutive BGZF blocks, where each block ends in it, and
/// the records they hold.
struct Job { seq: u64, raw: Vec<u8>, ends: Vec<usize>, metas: Vec<RecMeta> }

/// A compressed job: its BGZF blocks back to back, and each one's compressed and raw size.
struct Packed { seq: u64, data: Vec<u8>, sizes: Vec<(u32, u32)>, metas: Vec<RecMeta> }

/// The uncompressed BAM stream being cut into BGZF blocks and jobs.
struct BlockStream {
    raw: Vec<u8>,
    ends: Vec<usize>,
    metas: Vec<RecMeta>,
    /// Number of the block being filled, over the whole file.
    block_no: u64,
    seq: u64,
    jobs: SyncSender<Job>,
    /// Buffers of compressed jobs, for the next ones.
    spare: Receiver<Vec<u8>>,
    /// Time spent waiting for the compressors.
    blocked: std::time::Duration,
}

impl BlockStream {
    /// Bytes in the block being filled.
    fn filled(&self) -> usize { self.raw.len() - self.ends.last().copied().unwrap_or(0) }

    fn cut(&mut self) {
        self.ends.push(self.raw.len());
        self.block_no += 1;
    }

    /// Append `data`, cutting blocks as they fill up.
    fn push(&mut self, data: &[u8]) {
        let mut end = self.ends.last().copied().unwrap_or(0) + BLOCK;
        self.raw.extend_from_slice(data);
        while end <= self.raw.len() {
            self.ends.push(end);
            self.block_no += 1;
            end += BLOCK;
        }
    }

    fn push_record(&mut self, rec: &[u8]) -> io::Result<()> {
        // As htslib's bam_write1: start a new block if the record does not fit in this one.
        if self.filled() > 0 && self.filled() + rec.len() > BLOCK { self.cut(); }
        if self.ends.len() >= BLOCKS_PER_JOB { self.send()?; }
        let (sb, so) = (self.block_no, self.filled() as u32);
        self.push(rec);
        self.metas.push(rec_meta(rec, sb, so, self.block_no, self.filled() as u32));
        Ok(())
    }

    /// Hand over the finished blocks; the one being filled moves to the next job's buffer.
    fn send(&mut self) -> io::Result<()> {
        let mut next = self.spare.try_recv().unwrap_or_else(|_| Vec::with_capacity((BLOCKS_PER_JOB + 4) * BLOCK));
        next.clear();
        let end = self.ends.last().copied().unwrap_or(0);
        next.extend_from_slice(&self.raw[end..]);
        self.raw.truncate(end);
        let job = Job { seq: self.seq, raw: std::mem::replace(&mut self.raw, next), ends: std::mem::take(&mut self.ends), metas: std::mem::take(&mut self.metas) };
        self.seq += 1;
        let ts = std::time::Instant::now();
        let sent = self.jobs.send(job).map_err(|_| bad("compressor stopped"));
        self.blocked += ts.elapsed();
        sent
    }
}

fn merge_and_write(
    out_path: &str, header: &str, refs: &[(String, u32)], (runs, run_chunks): (&[PathBuf], &[Vec<RunChunk>]),
    mem: Vec<Batch>, cfg: &SortConfig, progress: Progress<impl Fn(BamProgress) + Send + 'static>,
) -> io::Result<u64> {
    let threads = cfg.threads.max(1);
    let level = cfg.level;
    let (job_tx, job_rx) = mpsc::sync_channel::<Job>(threads * 2);
    let job_rx = Arc::new(Mutex::new(job_rx));
    let (done_tx, done_rx) = mpsc::sync_channel::<Packed>(threads * 2);
    let (spare_tx, spare_rx) = mpsc::channel::<Vec<u8>>();

    // Compressors.
    let mut workers = Vec::new();
    for _ in 0..threads {
        let rx = job_rx.clone();
        let tx = done_tx.clone();
        let spare = spare_tx.clone();
        workers.push(std::thread::Builder::new().name("sort-bgzf".into()).spawn(move || {
            let mut c = zflate::Compressor::new(zlevel(level));
            let mut tmp = Vec::new();
            loop {
                let job = match rx.lock().unwrap().recv() { Ok(j) => j, Err(_) => break };
                let mut data = Vec::with_capacity(job.raw.len() / 2);
                let mut start = 0;
                let sizes = job.ends.iter().map(|&end| {
                    let raw = &job.raw[start..end];
                    start = end;
                    tmp.resize(zflate::deflate_compress_bound(raw.len()), 0);
                    let n = c.deflate_compress(raw, &mut tmp).expect("deflate");
                    let before = data.len();
                    push_bgzf_block(raw, &tmp[..n], &mut data);
                    ((data.len() - before) as u32, raw.len() as u32)
                }).collect();
                let _ = spare.send(job.raw);
                if tx.send(Packed { seq: job.seq, data, sizes, metas: job.metas }).is_err() { break; }
            }
        })?);
    }
    drop((done_tx, spare_tx));

    // Writer: blocks in order, block file offsets → virtual offsets → index.
    let out_path_w = out_path.to_string();
    let n_refs = refs.len();
    let n_lvls = index_levels(refs);
    let writer = std::thread::spawn(move || -> io::Result<()> {
        let mut w = BufWriter::with_capacity(4 << 20, File::create(&out_path_w)?);
        let mut idx = Indexer { refs: (0..n_refs).map(|_| RefIndex::default()).collect(), n_no_coor: 0, n_lvls };
        let mut pending: BTreeMap<u64, Packed> = BTreeMap::new();
        let mut next_seq = 0u64;
        let mut addr: Vec<u64> = Vec::new(); // file offset of each block written so far
        let mut raw_len: Vec<u32> = Vec::new(); // its uncompressed size (the BGZF ISIZE field)
        let mut file_off = 0u64;
        let mut written = 0u64;
        // Metas can point one block past the job's last (a record ending exactly at a block end).
        let mut held: Vec<RecMeta> = Vec::new();
        let voff = |addr: &Vec<u64>, file_off: u64, b: u64, o: u32| -> u64 {
            let a = if (b as usize) < addr.len() { addr[b as usize] } else { file_off };
            a << 16 | o as u64
        };
        // A record that ends where its block's data ends ends at the start of the next block, as
        // readers report it (htslib's hts_idx_amend_last): otherwise the next record of the same
        // bin never looks contiguous and the index gets a chunk per block boundary.
        let vend = |addr: &Vec<u64>, raw_len: &Vec<u32>, file_off: u64, b: u64, o: u32| -> u64 {
            if (b as usize) < raw_len.len() && o == raw_len[b as usize] { voff(addr, file_off, b + 1, 0) }
            else { voff(addr, file_off, b, o) }
        };
        while let Ok(packed) = done_rx.recv() {
            pending.insert(packed.seq, packed);
            while let Some(packed) = pending.remove(&next_seq) {
                w.write_all(&packed.data)?;
                for (size, raw) in packed.sizes {
                    addr.push(file_off);
                    raw_len.push(raw);
                    file_off += u64::from(size);
                }
                written += packed.metas.len() as u64;
                (progress.report)(BamProgress::Writing { done: written, total: progress.total });
                held.extend(packed.metas);
                let known = addr.len() as u64;
                let mut keep = Vec::new();
                for m in held.drain(..) {
                    if m.eb < known || (m.eb == known && m.eo == 0) {
                        let (vb, ve) = (voff(&addr, file_off, m.sb, m.so), vend(&addr, &raw_len, file_off, m.eb, m.eo));
                        idx.push(&m, vb, ve);
                    } else { keep.push(m); }
                }
                held = keep;
                next_seq += 1;
            }
        }
        for m in held.drain(..) {
            let (vb, ve) = (voff(&addr, file_off, m.sb, m.so), vend(&addr, &raw_len, file_off, m.eb, m.eo));
            idx.push(&m, vb, ve);
        }
        w.write_all(&BGZF_EOF)?;
        w.flush()?;
        (progress.report)(BamProgress::Indexing);
        idx.write(&out_path_w)
    });

    // Merge (this thread): header block(s), then records in order.
    let t_merge_start = std::time::Instant::now();
    let mut out = BlockStream { raw: Vec::new(), ends: Vec::new(), metas: Vec::new(), block_no: 0, seq: 0, jobs: job_tx, spare: spare_rx, blocked: std::time::Duration::ZERO };
    // Header: htslib writes it in its own block(s).
    let mut h = Vec::new();
    h.extend_from_slice(b"BAM\x01");
    h.extend_from_slice(&(header.len() as i32).to_le_bytes());
    h.extend_from_slice(header.as_bytes());
    h.extend_from_slice(&(refs.len() as i32).to_le_bytes());
    for (name, len) in refs {
        h.extend_from_slice(&((name.len() + 1) as i32).to_le_bytes());
        h.extend_from_slice(name.as_bytes());
        h.push(0);
        h.extend_from_slice(&len.to_le_bytes());
    }
    out.push(&h);
    if out.filled() > 0 { out.cut(); }

    // Sources in input order: runs (creation order), then the in-memory batches; ties go to the
    // earliest source, so equal keys keep input order.
    // Chunks are read ahead up to the sort memory budget (mapping memory is free by now), or as
    // far as it takes for one run to be read at full speed.
    let decoders = threads.div_ceil(4);
    let mut pool = ChunkPool::new(decoders, (cfg.mem / RUN_CHUNK).max(runs.len() + MAX_AHEAD))?;
    let mut readers: Vec<RunReader> = runs.iter().zip(run_chunks).map(|(p, c)| RunReader::open(p, c, &mut pool)).collect::<io::Result<_>>()?;
    let n_runs = readers.len();
    let mut mem_i = vec![0usize; mem.len()];
    let mut heap: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::new();
    for (s, r) in readers.iter_mut().enumerate() {
        if let Some(k) = r.advance(&mut pool)? { heap.push(Reverse((k, s))); }
    }
    for (m, b) in mem.iter().enumerate() {
        if let Some(&(k, _)) = b.ents.first() { heap.push(Reverse((k, n_runs + m))); }
    }
    let mut n_rec = 0u64;
    while let Some(Reverse((_, s))) = heap.pop() {
        // Write source s's record and refill the heap from it.
        if s >= n_runs {
            let m = s - n_runs;
            mem_i[m] += 1;
            out.push_record(mem[m].record(mem[m].ents[mem_i[m] - 1].1))?;
            if let Some(&(k, _)) = mem[m].ents.get(mem_i[m]) { heap.push(Reverse((k, s))); }
        } else {
            out.push_record(readers[s].current())?;
            if let Some(k) = readers[s].advance(&mut pool)? { heap.push(Reverse((k, s))); }
        }
        n_rec += 1;
    }
    if out.filled() > 0 { out.cut(); }
    if !out.ends.is_empty() || !out.metas.is_empty() { out.send()?; }
    let t_merge_end = std::time::Instant::now();
    let merge_busy = (t_merge_end - t_merge_start).saturating_sub(out.blocked);
    drop((out, pool));
    for h in workers { h.join().map_err(|_| bad("compressor panicked"))?; }
    writer.join().map_err(|_| bad("writer panicked"))??;
    if std::env::var_os("BONEFISH_SORT_TIMING").is_some() {
        eprintln!("[sort] {} runs, {} decoders", runs.len(), decoders);
        eprintln!("[sort] merge loop done {:.2}s before compressors+writer finished; merge thread busy {:.2}s (of which waiting for runs {:.2}s); run readers: file reads {:.2}s, decompression {:.2}s", t_merge_end.elapsed().as_secs_f64(), merge_busy.as_secs_f64(), RUN_WAIT_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e9, RUN_READ_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e9, RUN_DEC_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e9);
    }
    Ok(n_rec)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reg2bin_matches_htslib() {
        assert_eq!(reg2bin(-1, 0), 4680);
        assert_eq!(reg2bin(0, 1), 4681);
        assert_eq!(reg2bin(0, 16385), 585);
        assert_eq!(reg2bin(0, 1 << 29), 0);
        let mut x = 12345u64;
        for _ in 0..100_000 {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            let beg = (x % (1 << 29)) as i64;
            let end = (beg + 1 + (x >> 40) as i64 % 200_000).min(1 << 29);
            assert_eq!(reg2bin_lvls(beg, end, 14, 5), reg2bin(beg, end));
        }
        // CSI with 6 levels (htslib values)
        assert_eq!(reg2bin_lvls(0, 1, 14, 6), 37449);
        assert_eq!(reg2bin_lvls(600_000_000, 600_000_100, 14, 6), 37449 + (600_000_000 >> 14));
        assert_eq!(reg2bin_lvls(0, 1 << 32, 14, 6), 0);
        assert_eq!(bin_bot(4681, 5), 0);
        assert_eq!(bin_bot(4681 + 7, 5), 7);
        assert_eq!(bin_bot(1, 5), 0);
        assert_eq!(bin_bot(2, 5), 1 << 12);
        assert_eq!(index_levels(&[("a".into(), 248_956_422)]), 5);
        assert_eq!(index_levels(&[("a".into(), 689_000_000)]), 6);
    }

    #[test]
    fn bam_progress_counts_records_across_spills() {
        let dir = std::env::temp_dir().join(format!("bonefish-sort-progress-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let bam = dir.join("out.bam");
        let mut sorter = SortedBamWriter::new(bam.to_str().unwrap(), SortConfig {
            mem: 256, tmp_prefix: dir.join("tmp").to_str().unwrap().to_owned(),
            threads: 2, level: 1,
        }).unwrap();
        writeln!(sorter, "@HD\tVN:1.6\tSO:unsorted\n@SQ\tSN:ref\tLN:1000").unwrap();
        for i in (1..=20).rev() {
            write!(sorter, "read{i}\t0\tref\t{i}\t60\t4M\t*\t0\t0\tACGT\tIIII").unwrap();
            if i != 1 { writeln!(sorter).unwrap(); }
        }
        let (tx, rx) = mpsc::channel();
        assert_eq!(sorter.finish_with_progress(move |progress| tx.send(progress).unwrap()).unwrap(), 20);
        let events: Vec<_> = rx.try_iter().collect();
        assert!(matches!(events.first(), Some(BamProgress::Writing { done: 0, total: 20 })));
        assert!(matches!(events.last(), Some(BamProgress::Indexing)));
        let mut done = 0;
        for event in events {
            if let BamProgress::Writing { done: next, total } = event {
                assert_eq!(total, 20);
                assert!((done..=total).contains(&next));
                done = next;
            }
        }
        assert_eq!(done, 20);
        assert!(bam.with_extension("bam.bai").exists());
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Runs of several chunks merge to the same file as one batch sorted in memory, for reads that
    /// come nearly in coordinate order (runs used one after the other) and in random order.
    #[test]
    fn runs_merge_as_in_memory() {
        let dir = std::env::temp_dir().join(format!("bonefish-sort-runs-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for ordered in [true, false] {
            let write = |mem: usize| -> (Vec<u8>, Vec<u8>) {
                let bam = dir.join("out.bam");
                let cfg = SortConfig { mem, tmp_prefix: dir.join("tmp").to_str().unwrap().to_owned(), threads: 3, level: 1 };
                let mut sorter = SortedBamWriter::new(bam.to_str().unwrap(), cfg).unwrap();
                writeln!(sorter, "@HD\tVN:1.6\tSO:unsorted\n@SQ\tSN:ref\tLN:100000000").unwrap();
                let mut x = 88172645463325252u64;
                let mut rnd = || { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x };
                for i in 0..6000 {
                    // A few records are longer than a BGZF block, and positions repeat.
                    let len = if i % 500 == 7 { 100_000 } else { 3000 + (rnd() % 3000) as usize };
                    let pos = if ordered { i / 3 * 1000 + rnd() % 5000 } else { rnd() % 2000 * 1000 } + 1;
                    let seq: String = (0..len).map(|_| b"ACGT"[(rnd() & 3) as usize] as char).collect();
                    writeln!(sorter, "read{i}\t0\tref\t{pos}\t60\t{len}M\t*\t0\t0\t{seq}\t{}", "I".repeat(len)).unwrap();
                }
                assert_eq!(sorter.runs.len() >= 3, mem < 1 << 30);
                assert_eq!(sorter.finish().unwrap(), 6000);
                (std::fs::read(&bam).unwrap(), std::fs::read(dir.join("out.bam.bai")).unwrap())
            };
            assert!(write(20 << 20) == write(1 << 30), "ordered: {ordered}");
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn int_tag_types() {
        let mut v = Vec::new();
        for (x, t) in [(0i64, b'C'), (255, b'C'), (256, b'S'), (65536, b'I'), (-1, b'c'), (-129, b's'), (-40000, b'i')] {
            v.clear();
            push_int(x, &mut v);
            assert_eq!(v[0], t, "{x}");
        }
    }
    #[test]
    fn test_compress_binning_as_htslib() {
        let v = |block: u64, off: u64| block << 16 | off;
        let mut bins: HashMap<u32, Vec<(u64, u64)>> = HashMap::new();
        // Level-5 bin 4681 spans under 64 KB of file: moves into its parent 585, which exists.
        bins.insert(4681, vec![(v(1000, 10), v(1000, 500)), (v(1000, 900), v(2000, 0))]);
        bins.insert(585, vec![(v(500, 0), v(500, 100))]);
        // Level-5 bin 4690 spans more: stays, but its chunks starting in the block where the
        // previous one ends merge.
        bins.insert(4690, vec![(v(10, 0), v(20, 5)), (v(20, 7), v(30, 0)), (v(200_000, 0), v(200_001, 0))]);
        // Its parent does not exist: a small bin without a parent stays put.
        bins.insert(4700, vec![(v(300, 0), v(300, 9))]);
        Indexer::compress_binning(&mut bins, 5);
        assert!(!bins.contains_key(&4681));
        assert_eq!(bins[&585], vec![(v(500, 0), v(500, 100)), (v(1000, 10), v(2000, 0))]);
        assert_eq!(bins[&4690], vec![(v(10, 0), v(30, 0)), (v(200_000, 0), v(200_001, 0))]);
        assert_eq!(bins[&4700], vec![(v(300, 0), v(300, 9))]);
    }

    #[test]
    fn test_fill_linear_uses_next_record() {
        let m = u64::MAX;
        let mut lin = vec![m, 5, m, m, 9, 12];
        fill_linear(&mut lin, 5);
        assert_eq!(lin, vec![5, 5, 9, 9, 9, 12]);
    }
}
