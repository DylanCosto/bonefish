//! Trimming of the read stretch that two pieces of a split alignment share (`--trim-overlaps`).
//!
//! At a breakpoint inside a repeat both pieces align the repeat in full, so the same read bases are
//! aligned twice and each piece ends on the far side of the repeat. Structural-variant callers read
//! the breakpoint off the ends of the pieces. As pbmm2 does, the primary alignment stays whole and
//! each supplementary one keeps only read bases that no earlier piece has aligned.

use crate::align::extend::{convert_cigar_to_eqx_pub, fmt_cigar, fmt_cs, fmt_ds, fmt_md, CigarOp};
use crate::align::index::Index;
use crate::align::pipeline::{encode_nt4, AlnResult, CigarStats, OutputConfig, ProcessedQuery};

/// A piece left with fewer read bases than this is dropped (pbmm2's `--min-length`).
const MIN_PIECE: usize = 50;

/// One CIGAR operation: length and letter.
type Op = (usize, u8);

/// Trims the supplementary alignments of a read so that no read base is aligned by two pieces.
///
/// Placement, mapping quality and the score tags (`AS`, `ms`) stay those of the untrimmed
/// alignment. Secondary alignments are left as they are.
pub(crate) fn trim_query_overlaps(pq: &mut ProcessedQuery, mi: &Index, qseq: &[u8], out: &OutputConfig) {
    let mut taken: Vec<(usize, usize)> = Vec::new();
    let mut keep = vec![true; pq.results.len()];
    for (r, keep) in pq.results.iter_mut().zip(&mut keep) {
        if r.is_secondary || r.cigar_str.is_empty() { continue; }
        let (start, end) = free_part(r.query_start, r.query_end, &taken);
        if (start, end) != (r.query_start, r.query_end) {
            *keep = end - start >= MIN_PIECE && trim_result(r, start, end, mi, qseq, out);
        }
        if *keep { taken.push((r.query_start, r.query_end)); }
    }
    if keep.contains(&false) { drop_results(pq, &keep); }
}

/// The longest part of `start..end` left at either side of the intervals already taken.
fn free_part(mut start: usize, mut end: usize, taken: &[(usize, usize)]) -> (usize, usize) {
    for &(s, e) in taken {
        if e <= start || end <= s { continue; }
        let (left, right) = (s.saturating_sub(start), end.saturating_sub(e));
        if left >= right { end = start + left; } else { start = end - right; }
    }
    (start, end)
}

/// Cuts an alignment back to the read bases `start..end` and recomputes everything that follows
/// from its CIGAR. Returns false, leaving `r` as it was, if too few aligned bases remain.
fn trim_result(r: &mut AlnResult, start: usize, end: usize, mi: &Index, qseq: &[u8], out: &OutputConfig) -> bool {
    let mut ops = parse_cigar(&r.cigar_str);
    // The CIGAR runs along the reference: its head is the end of a reverse-strand read.
    let (at_start, at_end) = (start - r.query_start, r.query_end - end);
    let (head, tail) = if r.is_reverse { (at_end, at_start) } else { (at_start, at_end) };
    let (head_q, head_t) = cut_head(&mut ops, head);
    ops.reverse();
    let (tail_q, tail_t) = cut_head(&mut ops, tail);
    ops.reverse();
    let (from_start, from_end) = if r.is_reverse { (tail_q, head_q) } else { (head_q, tail_q) };
    let (qs, qe) = (r.query_start + from_start, r.query_end - from_end);
    if qe < qs + MIN_PIECE { return false; }
    let (rs, re) = (r.ref_start + head_t, r.ref_end - tail_t);

    let read = qseq[qs..qe].iter().map(|&b| encode_nt4(b));
    let q: Vec<u8> = if r.is_reverse { read.rev().map(|c| if c < 4 { 3 - c } else { c }).collect() } else { read.collect() };
    let t = mi.get_region_nt4(r.ref_id, rs, re);
    let raw: Vec<u32> = ops.iter().map(|&(len, op)| (len as u32) << 4 | match op { b'I' => 1, b'D' => 2, b'N' => 3, _ => 0 }).collect();
    let mut ops: Vec<CigarOp> = Vec::with_capacity(raw.len());
    for op in convert_cigar_to_eqx_pub(&raw, &q, &t, 0, 0) {
        match ops.last_mut() {
            Some(last) if last.op == op.op => last.len += op.len,
            _ => ops.push(op),
        }
    }

    let stats = CigarStats::from_cigar(&ops, &q, &t);
    (r.query_start, r.query_end, r.ref_start, r.ref_end) = (qs, qe, rs, re);
    (r.claim_qs, r.claim_qe) = (qs, qe);
    (r.matches, r.block_len, r.divergence) = (stats.matches, stats.block_len, stats.divergence);
    (r.edit_distance, r.num_ambiguous, r.is_spliced) = (stats.edit_distance, stats.num_ambiguous, stats.has_n_skip);
    r.cigar_str = fmt_cigar(&ops, out.eqx);
    if out.do_cs { r.cs_str = fmt_cs(&ops, &q, &t, 0, 0, out.cs_long); }
    if out.do_md { r.md_str = fmt_md(&ops, &t, 0); }
    if out.do_ds { r.ds_str = fmt_ds(&ops, &q, &t, 0, 0); }
    true
}

fn parse_cigar(cigar: &str) -> Vec<Op> {
    let mut ops = Vec::new();
    let mut len = 0;
    for c in cigar.bytes() {
        if c.is_ascii_digit() {
            len = len * 10 + (c - b'0') as usize;
        } else {
            ops.push((len, c));
            len = 0;
        }
    }
    ops
}

/// Removes the first `n` read bases of an alignment, and any gap that would then stand first.
/// Returns how many read and reference bases went.
fn cut_head(ops: &mut Vec<Op>, n: usize) -> (usize, usize) {
    if n == 0 { return (0, 0); }
    let (mut query, mut target, mut done) = (0, 0, 0);
    for (len, op) in ops.iter_mut() {
        match *op {
            b'D' | b'N' => target += *len,
            // An insertion at the cut goes whole: an alignment does not start with a gap.
            b'I' => query += *len,
            _ => {
                let cut = n.saturating_sub(query).min(*len);
                query += cut;
                target += cut;
                *len -= cut;
                if *len > 0 { break; }
            }
        }
        done += 1;
    }
    ops.drain(..done);
    (query, target)
}

/// Removes the results not marked in `keep`, with their places in the parallel lists.
fn drop_results(pq: &mut ProcessedQuery, keep: &[bool]) {
    let mut new_index = Vec::with_capacity(keep.len());
    let mut n = 0;
    for &k in keep {
        new_index.push(n);
        n += k as usize;
    }
    let parents = pq.parent_indices.iter().enumerate().filter(|&(i, _)| keep[i]);
    // A secondary whose parent went becomes its own parent.
    pq.parent_indices = parents.map(|(i, &p)| new_index[if keep[p] { p } else { i }]).collect();
    let mut kept = keep.iter();
    pq.results.retain(|_| kept.next() == Some(&true));
    let mut kept = keep.iter();
    pq.mapqs.retain(|_| kept.next() == Some(&true));
    let mut kept = keep.iter();
    pq.sam_pri.retain(|_| kept.next() == Some(&true));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cut(cigar: &str, n: usize) -> (String, usize, usize) {
        let mut ops = parse_cigar(cigar);
        let (q, t) = cut_head(&mut ops, n);
        (ops.iter().map(|&(len, op)| format!("{len}{}", op as char)).collect(), q, t)
    }

    #[test]
    fn cut_head_ends_on_an_aligned_base() {
        assert_eq!(cut("10M2I5M", 0), ("10M2I5M".into(), 0, 0));
        assert_eq!(cut("10M2I5M", 4), ("6M2I5M".into(), 4, 4));
        // At a gap, or inside an insertion, the gap goes too.
        assert_eq!(cut("10M2I5M", 10), ("5M".into(), 12, 10));
        assert_eq!(cut("10M2I5M", 11), ("5M".into(), 12, 10));
        assert_eq!(cut("10M3D5M", 10), ("5M".into(), 10, 13));
        assert_eq!(cut("10M3D5M", 12), ("3M".into(), 12, 15));
        assert_eq!(cut("10M", 10), (String::new(), 10, 10));
    }

    #[test]
    fn free_part_keeps_the_longer_side() {
        assert_eq!(free_part(100, 200, &[]), (100, 200));
        assert_eq!(free_part(100, 200, &[(0, 100), (200, 300)]), (100, 200));
        assert_eq!(free_part(100, 200, &[(0, 150)]), (150, 200));
        assert_eq!(free_part(100, 200, &[(180, 300)]), (100, 180));
        assert_eq!(free_part(100, 200, &[(120, 130)]), (130, 200));
        assert_eq!(free_part(100, 200, &[(0, 150), (170, 300)]), (150, 170));
        let (start, end) = free_part(100, 200, &[(50, 250)]);
        assert_eq!(start, end);
    }

    /// A fixed pseudo-random sequence.
    fn random_dna(len: usize, mut state: u64) -> Vec<u8> {
        let mut next = || {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            b"ACGT"[(state >> 33) as usize % 4]
        };
        (0..len).map(|_| next()).collect()
    }

    fn reverse_complement(seq: &[u8]) -> Vec<u8> {
        let complement = |&b: &u8| match b { b'A' => b'T', b'C' => b'G', b'G' => b'C', _ => b'A' };
        seq.iter().rev().map(complement).collect()
    }

    /// The edit distance of an alignment, from its CIGAR and the sequences; panics if the CIGAR
    /// does not span exactly the read and reference stretches the alignment states.
    fn edit_distance(m: &crate::api::Mapping, read: &[u8], genome: &[u8]) -> u32 {
        let mut q = read[m.query_start..m.query_end].to_vec();
        if m.strand == crate::api::Strand::Reverse { q = reverse_complement(&q); }
        let t = &genome[m.target_start..m.target_end];
        let (mut qi, mut ti, mut edits) = (0, 0, 0);
        let ops = parse_cigar(m.cigar.as_deref().expect("the test asks for CIGARs"));
        for end in [ops.first(), ops.last()] {
            assert!(matches!(end, Some((_, b'M'))), "starts and ends with aligned bases: {ops:?}");
        }
        for (len, op) in ops {
            match op {
                b'I' => { qi += len; edits += len; }
                b'D' => { ti += len; edits += len; }
                _ => {
                    edits += (0..len).filter(|i| q[qi + i] != t[ti + i]).count();
                    (qi, ti) = (qi + len, ti + len);
                }
            }
        }
        assert_eq!((qi, ti), (q.len(), t.len()), "the CIGAR spans the piece");
        edits as u32
    }

    /// An inversion between two mirrored copies of a 3 kb repeat, read across either repeat.
    #[test]
    fn pieces_of_a_read_across_an_inverted_repeat_do_not_overlap() {
        const REPEAT: usize = 3_000;
        let (left, repeat, middle, right) = (random_dna(12_000, 1), random_dna(REPEAT, 2), random_dna(10_000, 3), random_dna(12_000, 4));
        let mirrored = reverse_complement(&repeat);
        let genome = [&left[..], &repeat, &middle, &mirrored, &right].concat();
        let carrier = [&left[..], &repeat, &reverse_complement(&middle), &mirrored, &right].concat();
        let index = |trim: bool| {
            let mut aligner = crate::api::Aligner::from_seqs(vec![("sim".to_string(), genome.clone())], crate::api::Preset::Hifi);
            aligner.options_mut().filtering.trim_overlaps = trim;
            let out = aligner.output_config_mut();
            (out.do_cigar, out.do_md) = (true, true);
            aligner
        };
        let (whole, trimmed) = (index(false), index(true));
        // Windows with more unique sequence before, or after, the repeat; the first repeat and the second.
        for (start, end) in [(6_000, 18_500), (9_000, 21_000), (19_000, 31_000), (21_500, 34_000)] {
            let mut read = carrier[start..end].to_vec();
            // Sequencing errors, some of them inside the repeat: substitutions, a deletion and an insertion.
            for i in (500..read.len()).step_by(997) { read[i] = if read[i] == b'A' { b'C' } else { b'A' }; }
            read.drain(7_000..7_003);
            read.splice(4_600..4_600, *b"ACGTT");
            for read in [reverse_complement(&read), read] {
                let shared = |m: &crate::api::MapResult| {
                    let mut spans: Vec<_> = m.mappings.iter().map(|m| (m.query_start, m.query_end)).collect();
                    spans.sort_unstable();
                    spans.windows(2).map(|w| w[0].1.saturating_sub(w[1].0)).sum::<usize>()
                };
                let (before, after) = (whole.map_seq("read", &read), trimmed.map_seq("read", &read));
                assert_eq!((before.mappings.len(), after.mappings.len()), (2, 2), "{start}-{end}: two pieces");
                assert!(shared(&before) > REPEAT - 100, "{start}-{end}: both pieces align the repeat");
                assert_eq!(shared(&after), 0, "{start}-{end}: no read base is aligned twice");
                let (primary, kept) = (&before.mappings[0], &after.mappings[0]);
                assert_eq!((&primary.cigar, primary.target_start), (&kept.cigar, kept.target_start), "the primary stays whole");
                for (b, a) in before.mappings.iter().zip(&after.mappings) {
                    assert_eq!((b.mapq, b.strand, b.score), (a.mapq, a.strand, a.score), "placement does not change");
                    assert_eq!(a.edit_distance, edit_distance(a, &read, &genome), "{start}-{end}: edit distance");
                    let md_edits = a.md.as_deref().expect("the test asks for MD").bytes().filter(u8::is_ascii_uppercase).count();
                    let inserted: usize = parse_cigar(a.cigar.as_deref().expect("CIGAR")).iter().filter(|o| o.1 == b'I').map(|o| o.0).sum();
                    assert_eq!(md_edits + inserted, a.edit_distance as usize, "{start}-{end}: MD agrees");
                }
            }
        }
    }
}
