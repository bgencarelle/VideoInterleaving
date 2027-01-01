//! Experimental interleavers. The code, bit weights and set of occupied cells
//! stay fixed. Only which coded bit goes into which cell changes.
use crate::block::{Block, Rng, Work, Z};
use crate::grids::crc;
use crate::format::{NB, STRETCH};
use crate::layout::Layout;

// Cargo tracks option_env! and recompiles when the experiment changes.
// Choose once at build time so an open session cannot switch formats.
pub const MODE: &str = match option_env!("V8_PLACEMENT") {
    Some(name) => name,
    None => "",
};

pub fn arrange(mode: &str, code: &Block, slots: &mut [u16], layout: &Layout, seed: u64) {
    if !matches!(mode, "shuffle" | "low" | "high" | "spread") { return; }
    let mut rng = Rng::new(seed);
    if mode == "shuffle" {
        for i in (1..slots.len()).rev() { slots.swap(i, rng.below(i+1)); }
        return;
    }
    // A check sees bit (z + shift) mod Z of each of its columns.
    let mut checks = vec![vec![]; code.n];
    for (row, entries) in code.rows.iter().enumerate() {
        for &(col, shift) in entries {
            for z in 0..Z {
                checks[col*Z + (z+shift)%Z].push(row*Z+z);
            }
        }
    }
    let mut order: Vec<_> = (0..slots.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(checks[code.perm[i] as usize].len()));
    let cell = |slot: u16| layout.places[slot as usize] as usize / 2;
    if mode == "low" || mode == "high" {
        let mut tones = slots.to_vec();
        tones.sort_by_key(|&s| cell(s)%NB);
        if mode == "high" { tones.reverse(); }
        for (i,s) in order.into_iter().zip(tones) { slots[i]=s; }
        return;
    }
    assert_eq!(mode,"spread");
    // Distribute each check over the packet in both time and frequency.
    // Allocate the most constrained bits first. Sample without moving any
    // previously allocated bit, including near the end of the permutation.
    let mut assigned = vec![Vec::new(); code.rows.len()*Z];
    let mut available = slots.to_vec();
    for i in order {
        let rows = &checks[code.perm[i] as usize];
        let mut best = (usize::MAX,0);
        for _ in 0..24 {
            let at = rng.below(available.len());
            let c = cell(available[at]);
            let mut cost = 0;
            for &r in rows {
                for &other in &assigned[r] {
                    let dt = (c/NB).abs_diff(other/NB);
                    let df = (c%NB).abs_diff(other%NB);
                    cost += 12usize.saturating_sub(df) + 6*2usize.saturating_sub(dt);
                }
            }
            if cost < best.0 { best=(cost,at); }
            if cost == 0 { break; }
        }
        slots[i] = available.swap_remove(best.1);
        for &r in rows { assigned[r].push(cell(slots[i])); }
    }
}


/// Two shorter codes share the same tones as the original long code.
/// The front code has more parity per picture byte. A complete front code
/// is useful even if the second one fails, but never the other way round.
pub struct Split {
    pair: [Block; 2],
}

impl Split {
    pub fn new(mode: &str, j: usize, cols: usize) -> Option<Self> {
        let (bytes, front) = match (mode, j) {
            ("split" | "light-split", 4) => (51, 26),
            ("deep", 4) => (42, 27),
            ("stair", 3) => (37, 24),
            ("stair", 4) => (51, 26),
            ("stair", 5) => (30, 18),
            ("light-deep", 4) => (43, 26),
            ("light-stair", 4) => (64, 32),
            _ => return None,
        };
        let seed = 12000 + 2 * j as u64;
        Some(Self { pair: [
            Block::new(bytes+2, front, seed),
            Block::new(STRETCH[j]-bytes+2, cols-front, seed+1),
        ] })
    }

    pub fn encode(&self, mut data: &[u8], j: usize, mut bits: &mut [u8]) {
        for (k, code) in self.pair.iter().enumerate() {
            let (part, rest) = data.split_at(code.bytes-2);
            let mut bytes = part.to_vec();
            bytes.extend_from_slice(&crc(part, (32+2*j+k) as u8).to_be_bytes());
            let (out, tail) = bits.split_at_mut(code.n);
            code.encode(&bytes, out);
            data = rest;
            bits = tail;
        }
    }

    pub fn decode(&self, mut llr: &[f32], j: usize, work: &mut Work, last: bool,
                  data: &mut Vec<u8>, bits: &mut Vec<bool>) -> bool {
        for (k, code) in self.pair.iter().enumerate() {
            let (input, rest) = llr.split_at(code.n);
            if !code.decode(input, work, if last { 80 } else { 50 }, if last { usize::MAX } else { 12 }) {
                return false;
            }
            let mut bytes = vec![0u8; code.bytes];
            for i in 0..8*bytes.len() {
                bytes[i/8] = bytes[i/8]<<1 | (work.bit(i) as u8 ^ code.wh[i]);
            }
            let (part, check) = bytes.split_at(code.bytes-2);
            if crc(part, (32+2*j+k) as u8).to_be_bytes() != check { return false; }
            data.extend_from_slice(part);
            bits.extend(code.perm.iter().map(|&i| work.bit(i as usize)));
            llr = rest;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleavers_are_deterministic_permutations() {
        let layout = Layout::new(&crate::format::Format::new());
        let code = Block::new(94, 53, 3000);
        let original: Vec<u16> = (0..code.n as u16).collect();
        for mode in ["shuffle", "spread", "high", "low"] {
            let mut a = original.clone();
            let mut b = original.clone();
            arrange(mode, &code, &mut a, &layout, 9000);
            arrange(mode, &code, &mut b, &layout, 9000);
            assert_eq!(a, b);
            assert_ne!(a, original);
            a.sort_unstable();
            assert_eq!(a, original);
        }
    }

    #[test]
    fn partial_layer_never_includes_unchecked_bytes() {
        let split = Split::new("split", 4, 58).unwrap();
        let data: Vec<_> = (0..STRETCH[4]).map(|i| (i * 13 + 19) as u8).collect();
        let mut bits = vec![0; 58*Z];
        split.encode(&data, 4, &mut bits);
        let mut work = Work::new();
        let cut = split.pair[0].n;
        for (start, end, expected) in [(0, 0, data.len()), (cut, bits.len(), 51), (0, cut, 0)] {
            let mut input: Vec<_> = bits.iter().map(|&b| if b == 0 { 12.0 } else { -12.0 }).collect();
            input[start..end].fill(0.0);
            let mut out = vec![];
            let mut decoded = vec![];
            let full = split.decode(&input, 4, &mut work, true, &mut out, &mut decoded);
            assert_eq!(full, expected == data.len());
            assert_eq!(out, &data[..expected]);
            assert_eq!(decoded.len(), if full { bits.len() } else if expected == 0 { 0 } else { cut });
        }
    }
}
