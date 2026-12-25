//! Chunk format of the sorter's temporary runs (see [`crate::sorted_bam`]).
//!
//! Bases and base qualities are nearly all of a BAM record, and DEFLATE is slow on them for what
//! it saves. A sequence of A, C, G and T is stored with 2 bits per base. Qualities with few
//! distinct values, most of them the same (binned qualities), are stored as one byte for a value
//! and the repeats of the most common value after it. Sequences and qualities that do not fit
//! this, and everything else in the records, are compressed with DEFLATE level 1.
//!
//! A chunk is `rest_len` and `packed_len` (u32), the table of 8 quality values, the deflated
//! `rest`, and `packed`. For every record, `rest` holds a byte of flags and the record without the
//! parts that are in `packed`.

use std::io;

/// The record's sequence is in `packed`, 2 bits per base.
const SEQ_PACKED: u8 = 1;
/// The record's qualities are in `packed`, as runs.
const QUAL_PACKED: u8 = 2;
/// Distinct quality values a chunk's table holds; the first one is the most common.
const QUALS: usize = 8;
/// Most repeats of the most common quality in one byte.
const MAX_RUN: usize = 31;
/// `rest_len`, `packed_len` and the quality table.
const HEAD: usize = 8 + QUALS;

/// Every 4-bit field 1.
const NIBBLES: u64 = 0x1111_1111_1111_1111;

fn corrupt() -> io::Error { io::Error::new(io::ErrorKind::InvalidData, "corrupt temporary run") }

fn u32_at(b: &[u8], at: usize) -> Option<usize> {
    Some(u32::from_le_bytes(*b.get(at..)?.first_chunk()?) as usize)
}

/// Where a record's sequence and qualities start, and its end; the record begins with its
/// 4-byte block_size. None if the lengths in it do not fit.
fn layout(r: &[u8]) -> Option<(usize, usize, usize)> {
    let end = 4 + u32_at(r, 0)?;
    let l_name = *r.get(12)? as usize;
    let n_cig = u16::from_le_bytes(*r.get(16..)?.first_chunk()?) as usize;
    let l_seq = u32_at(r, 20)?;
    let seq = 36 + l_name + 4 * n_cig;
    let qual = seq + l_seq.div_ceil(2);
    (qual + l_seq <= end).then_some((seq, qual, end))
}

/// 16 bases as 4-bit codes to 2 bits each, and whether all of them are A, C, G or T.
#[inline(always)]
fn pack16(x: u64) -> (u32, bool) {
    // A, C, G and T are 1, 2, 4 and 8: exactly one bit set in every field.
    let one_bit = (x | x >> 1 | x >> 2 | x >> 3) & NIBBLES == NIBBLES && x & x.wrapping_sub(NIBBLES) == 0;
    let mut c = ((x >> 1 | x >> 3) & NIBBLES) | ((x >> 2 | x >> 3) & NIBBLES) << 1;
    c = (c | c >> 2) & 0x0f0f_0f0f_0f0f_0f0f;
    c = (c | c >> 4) & 0x00ff_00ff_00ff_00ff;
    c = (c | c >> 8) & 0x0000_ffff_0000_ffff;
    ((c | c >> 16) as u32, one_bit)
}

/// Inverse of [`pack16`].
#[inline(always)]
fn unpack16(c: u32) -> u64 {
    let mut c = c as u64;
    c = (c | c << 16) & 0x0000_ffff_0000_ffff;
    c = (c | c << 8) & 0x00ff_00ff_00ff_00ff;
    c = (c | c << 4) & 0x0f0f_0f0f_0f0f_0f0f;
    c = (c | c << 2) & 0x3333_3333_3333_3333;
    let (lo, hi) = (c & NIBBLES, c >> 1 & NIBBLES);
    let (not_lo, not_hi) = (lo ^ NIBBLES, hi ^ NIBBLES);
    (not_lo & not_hi) | (lo & not_hi) << 1 | (not_lo & hi) << 2 | (lo & hi) << 3
}

/// Append a sequence of `l_seq` 4-bit bases with 2 bits each. Returns false, with `out` as
/// before, if there is another base than A, C, G and T.
fn pack_seq(seq: &[u8], l_seq: usize, out: &mut Vec<u8>) -> bool {
    let start = out.len();
    let (words, tail) = seq.as_chunks::<8>();
    let mut all = true;
    out.extend(words.iter().flat_map(|w| {
        let (c, ok) = pack16(u64::from_le_bytes(*w));
        all &= ok;
        c.to_le_bytes()
    }));
    if !tail.is_empty() {
        // Unused fields count as A.
        let mut w = [0x11u8; 8];
        w[..tail.len()].copy_from_slice(tail);
        if l_seq % 2 == 1 { w[tail.len() - 1] |= 1; }
        let (c, ok) = pack16(u64::from_le_bytes(w));
        all &= ok;
        out.extend_from_slice(&c.to_le_bytes());
    } else if l_seq % 2 == 1 {
        // The last word is full but for its last base: pack it again with that field as A.
        let mut w = words[words.len() - 1];
        w[7] |= 1;
        let mut others = true;
        out.truncate(start);
        out.extend(words[..words.len() - 1].iter().chain([&w]).flat_map(|w| {
            let (c, ok) = pack16(u64::from_le_bytes(*w));
            others &= ok;
            c.to_le_bytes()
        }));
        all = others;
    }
    if !all { out.truncate(start); }
    all
}

/// Bytes [`pack_seq`] makes of `l_seq` bases.
fn packed_seq_len(l_seq: usize) -> usize { l_seq.div_ceil(16) * 4 }

/// Append the sequence packed in `packed` to `out`.
fn unpack_seq(packed: &[u8], l_seq: usize, out: &mut Vec<u8>) {
    let start = out.len();
    out.extend(packed.as_chunks::<4>().0.iter().flat_map(|c| unpack16(u32::from_le_bytes(*c)).to_le_bytes()));
    out.truncate(start + l_seq.div_ceil(2));
    // BAM leaves the last 4 bits of an odd length 0.
    if l_seq % 2 == 1 && let Some(b) = out.last_mut() { *b &= 0xf0; }
}

/// The quality values of a chunk, in the order they were first seen but for the first.
struct QualTable { values: [u8; QUALS], n: usize, index: [u8; 256] }

impl QualTable {
    const NONE: u8 = u8::MAX;

    /// A table that starts with the most common value in `qual`.
    fn new(qual: &[u8]) -> QualTable {
        let mut counts = [0u32; 256];
        for &q in qual { counts[q as usize] += 1; }
        let top = (0..=u8::MAX).max_by_key(|&q| counts[q as usize]).unwrap_or(0);
        let mut t = QualTable { values: [0; QUALS], n: 0, index: [Self::NONE; 256] };
        t.find(top);
        t
    }

    /// The index of a value, added if it is new; None if the table is full.
    #[inline(always)]
    fn find(&mut self, q: u8) -> Option<u8> {
        let i = self.index[q as usize];
        if i != Self::NONE { return Some(i); }
        if self.n == QUALS { return None; }
        self.values[self.n] = q;
        self.index[q as usize] = self.n as u8;
        self.n += 1;
        Some(self.n as u8 - 1)
    }
}

/// Leading bytes of `b` equal to `v`, at most `MAX_RUN`.
#[inline(always)]
fn run_of(b: &[u8], v: u8) -> usize {
    let same = u64::from_le_bytes([v; 8]);
    let mut n = 0;
    while let Some(w) = b.get(n..).and_then(|b| b.first_chunk::<8>()) {
        let differ = u64::from_le_bytes(*w) ^ same;
        if differ != 0 { return (n + differ.trailing_zeros() as usize / 8).min(MAX_RUN); }
        n += 8;
        if n > MAX_RUN { return MAX_RUN; }
    }
    n += b[n..].iter().take_while(|&&q| q == v).count();
    n.min(MAX_RUN)
}

/// Append qualities as runs. Returns false, with `out` as before, if they have too many distinct
/// values or come out longer than half their length.
fn pack_qual(qual: &[u8], table: &mut QualTable, out: &mut Vec<u8>) -> bool {
    let start = out.len();
    let limit = start + qual.len() / 2;
    let top = table.values[0];
    let mut at = 0;
    while at < qual.len() {
        let Some(i) = table.find(qual[at]).filter(|_| out.len() < limit) else {
            out.truncate(start);
            return false;
        };
        let run = run_of(&qual[at + 1..], top);
        out.push(i << 5 | run as u8);
        at += 1 + run;
    }
    true
}

/// Append `l_seq` qualities from the runs at the start of `packed`; returns the bytes read.
fn unpack_qual(packed: &[u8], values: &[u8; QUALS], l_seq: usize, out: &mut Vec<u8>) -> Option<usize> {
    let start = out.len();
    out.resize(start + l_seq, values[0]);
    let qual = &mut out[start..];
    let (mut at, mut used) = (0, 0);
    while at < l_seq {
        let b = *packed.get(used)?;
        qual[at] = values[(b >> 5) as usize];
        at += 1 + (b & 31) as usize;
        used += 1;
    }
    (at == l_seq).then_some(used)
}

/// Packs chunks, keeping its buffers.
pub(crate) struct Packer { deflate: zflate::Compressor, rest: Vec<u8>, packed: Vec<u8> }

impl Packer {
    pub(crate) fn new() -> Packer {
        let level = zflate::CompressionLevel::new(1).expect("DEFLATE level 1");
        Packer { deflate: zflate::Compressor::new(level), rest: Vec::new(), packed: Vec::new() }
    }

    /// Pack whole records, each with its block_size, that lie back to back in `raw`.
    pub(crate) fn pack(&mut self, raw: &[u8]) -> io::Result<Vec<u8>> {
        self.rest.clear();
        self.packed.clear();
        let mut table: Option<QualTable> = None;
        let mut left = raw;
        while !left.is_empty() {
            let (seq, qual, end) = layout(left).ok_or_else(corrupt)?;
            let (r, after) = left.split_at_checked(end).ok_or_else(corrupt)?;
            left = after;
            let l_seq = u32_at(r, 20).ok_or_else(corrupt)?;
            let (bases, quals) = (&r[seq..qual], &r[qual..qual + l_seq]);
            let flags_at = self.rest.len();
            self.rest.push(0);
            self.rest.extend_from_slice(&r[..seq]);
            let mut flags = 0;
            if pack_seq(bases, l_seq, &mut self.packed) { flags |= SEQ_PACKED; } else { self.rest.extend_from_slice(bases); }
            if l_seq > 0 && pack_qual(quals, table.get_or_insert_with(|| QualTable::new(quals)), &mut self.packed) {
                flags |= QUAL_PACKED;
            } else {
                self.rest.extend_from_slice(quals);
            }
            self.rest.extend_from_slice(&r[qual + l_seq..]);
            self.rest[flags_at] = flags;
        }
        let mut out = vec![0u8; HEAD + zflate::deflate_compress_bound(self.rest.len())];
        out[..4].copy_from_slice(&(self.rest.len() as u32).to_le_bytes());
        out[4..8].copy_from_slice(&(self.packed.len() as u32).to_le_bytes());
        if let Some(t) = table { out[8..HEAD].copy_from_slice(&t.values); }
        let n = self.deflate.deflate_compress(&self.rest, &mut out[HEAD..]).map_err(|_| corrupt())?;
        out.truncate(HEAD + n);
        out.extend_from_slice(&self.packed);
        Ok(out)
    }
}

/// Unpacks chunks, keeping its buffer.
pub(crate) struct Unpacker { inflate: zflate::Decompressor, rest: Vec<u8> }

impl Unpacker {
    pub(crate) fn new() -> Unpacker { Unpacker { inflate: zflate::Decompressor::new(), rest: Vec::new() } }

    /// Replace the contents of `raw` with the `raw_len` bytes of records in `chunk`.
    pub(crate) fn unpack(&mut self, chunk: &[u8], raw_len: usize, raw: &mut Vec<u8>) -> io::Result<()> {
        raw.clear();
        raw.reserve(raw_len);
        self.unpack_records(chunk, raw).filter(|()| raw.len() == raw_len).ok_or_else(corrupt)
    }

    fn unpack_records(&mut self, chunk: &[u8], raw: &mut Vec<u8>) -> Option<()> {
        let (rest_len, packed_len) = (u32_at(chunk, 0)?, u32_at(chunk, 4)?);
        let values: [u8; QUALS] = *chunk.get(8..)?.first_chunk()?;
        let (deflated, mut packed) = chunk[HEAD..].split_at_checked(chunk.len().checked_sub(HEAD + packed_len)?)?;
        self.rest.resize(rest_len, 0);
        if self.inflate.deflate_decompress(deflated, &mut self.rest).ok()? != rest_len { return None; }
        let mut rest = &self.rest[..];
        while let Some((&flags, r)) = rest.split_first() {
            // As much of the record as `rest` has gives the lengths of its parts.
            let end = 4 + u32_at(r, 0)?;
            let l_seq = u32_at(r, 20)?;
            let seq = 36 + *r.get(12)? as usize + 4 * u16::from_le_bytes(*r.get(16..)?.first_chunk()?) as usize;
            let tags_len = end.checked_sub(seq + l_seq.div_ceil(2) + l_seq)?;
            let (head, mut r) = r.split_at_checked(seq)?;
            raw.extend_from_slice(head);
            if flags & SEQ_PACKED != 0 {
                let (bases, after) = packed.split_at_checked(packed_seq_len(l_seq))?;
                unpack_seq(bases, l_seq, raw);
                packed = after;
            } else {
                let (bases, after) = r.split_at_checked(l_seq.div_ceil(2))?;
                raw.extend_from_slice(bases);
                r = after;
            }
            if flags & QUAL_PACKED != 0 {
                packed = &packed[unpack_qual(packed, &values, l_seq, raw)?..];
            } else {
                let (quals, after) = r.split_at_checked(l_seq)?;
                raw.extend_from_slice(quals);
                r = after;
            }
            let (tags, after) = r.split_at_checked(tags_len)?;
            raw.extend_from_slice(tags);
            rest = after;
        }
        packed.is_empty().then_some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A record with the given 4-bit bases and qualities, and `tags` after them.
    fn record(name: &[u8], cigar: &[u32], bases: &[u8], quals: &[u8], tags: &[u8]) -> Vec<u8> {
        let mut r = vec![0u8; 36];
        r[12] = name.len() as u8;
        r[16..18].copy_from_slice(&(cigar.len() as u16).to_le_bytes());
        r[20..24].copy_from_slice(&(bases.len() as u32).to_le_bytes());
        r.extend_from_slice(name);
        r.extend(cigar.iter().flat_map(|c| c.to_le_bytes()));
        r.extend(bases.chunks(2).map(|b| b[0] << 4 | b.get(1).copied().unwrap_or(0)));
        r.extend_from_slice(quals);
        r.extend_from_slice(tags);
        let size = r.len() as u32 - 4;
        r[..4].copy_from_slice(&size.to_le_bytes());
        r
    }

    fn numbers() -> impl FnMut(usize) -> usize {
        let mut x = 0x2545_f491_4f6c_dd1du64;
        move |n| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 20) as usize % n
        }
    }

    fn round_trip(raw: &[u8]) -> usize {
        let chunk = Packer::new().pack(raw).unwrap();
        let mut back = vec![7u8; 3];
        Unpacker::new().unpack(&chunk, raw.len(), &mut back).unwrap();
        assert!(back == raw);
        chunk.len()
    }

    #[test]
    fn every_length_and_kind_of_record_comes_back() {
        let mut rnd = numbers();
        let mut all = Vec::new();
        for len in (0..150).chain([1000, 1001, 4095, 4096]) {
            for kind in 0..5 {
                let mut bases: Vec<u8> = (0..len).map(|_| 1 << rnd(4)).collect();
                // 0: binned qualities; 1: many values; 2: none (0xff); 3: one value;
                // 4: binned, and an N or = somewhere, the last base included.
                let quals: Vec<u8> = (0..len).map(|_| match kind {
                    0 | 4 if rnd(6) > 0 => 40,
                    0 | 4 => [3, 10, 17, 22, 27, 35][rnd(6)],
                    1 => rnd(94) as u8,
                    2 => 0xff,
                    _ => 93,
                }).collect();
                if kind == 4 && len > 0 {
                    let at = if len % 3 == 0 { len - 1 } else { rnd(len) };
                    bases[at] = [15, 0][len % 2];
                }
                let r = record(&b"read/1\0"[..1 + len % 7], &[160, 17, 7][..len % 4], &bases, &quals, &b"NMC\x01RGZa\0"[..len % 9]);
                round_trip(&r);
                all.extend(r);
            }
        }
        round_trip(&all);
        round_trip(&[]);
    }

    #[test]
    fn binned_records_get_smaller() {
        let mut rnd = numbers();
        let bases: Vec<u8> = (0..10_000).map(|_| 1 << rnd(4)).collect();
        let quals: Vec<u8> = (0..10_000).map(|_| if rnd(10) > 0 { 40 } else { 10 }).collect();
        let raw = record(b"r\0", &[], &bases, &quals, b"");
        assert!(round_trip(&raw) < raw.len() * 3 / 10);
    }

    #[test]
    fn damaged_chunks_are_errors() {
        let raw: Vec<u8> = (0..20).flat_map(|i| record(b"r\0", &[160], &[1, 2, 4, 8, 8], &[40, 40, 40, 3, 40], &[i; 3])).collect();
        let chunk = Packer::new().pack(&raw).unwrap();
        let mut out = Vec::new();
        for n in 0..chunk.len() {
            assert!(Unpacker::new().unpack(&chunk[..n], raw.len(), &mut out).is_err());
        }
        assert!(Unpacker::new().unpack(&chunk, raw.len() + 1, &mut out).is_err());
        assert!(Packer::new().pack(&raw[..raw.len() - 1]).is_err());
    }
}
