//! AV1 frame headers without what the receiver knows anyway. A frame starts with its kind, then (in a later part) which
//! of the decoder's slots it starts from - we put the same picture in all of them - and gives the strength of its edge
//! filter four times, mostly the same. `short` leaves that out, `long` puts it back: 7 bytes less in a later part,
//! 4 in the base. What does not look like that is sent whole, behind a byte of ones.

/// (bytes at the front that are packed, bits that always are the same, how many bits after them say which slots, where the four strengths start)
struct Shape { cut: usize, start: u64, start_bits: usize, slots: usize, filter: usize }
const FIRST: Shape = Shape { cut: 7, start: 0x3210, start_bits: 16, slots: 0, filter: 30 };
const LATER: Shape = Shape { cut: 12, start: 0x3238, start_bits: 16, slots: 29, filter: 70 };
/// Slots 0 to 6, nothing kept.
const SLOTS: u128 = 0b00000000_000_001_010_011_100_101_110;
const ONE: usize = 6;

fn number(b: &[u8]) -> u128 { b.iter().fold(0, |n, &x| n << 8 | x as u128) }
fn part(n: u128, all: usize, from: usize, bits: usize) -> u128 { n >> (all - from - bits) & ((1 << bits) - 1) }
impl Shape {
    fn of(later: bool) -> &'static Shape { if later { &LATER } else { &FIRST } }
    /// bytes that are left of the front: a zero, what is before the strengths, one strength, what is behind them
    fn left(&self) -> usize { (1 + 8 * self.cut - self.start_bits - self.slots - 3 * ONE).div_ceil(8) }
}
pub fn short(f: &[u8], later: bool) -> Vec<u8> {
    let s = Shape::of(later); let all = 8 * s.cut;
    if f.len() > s.cut { let n = number(&f[..s.cut]); let one = part(n, all, s.filter, ONE);
        if part(n, all, 0, s.start_bits) == s.start as u128 && (1..4).all(|k| part(n, all, s.filter + k * ONE, ONE) == one) {
            let a = s.start_bits + s.slots; let (c, d) = (s.filter + 4 * ONE, all - s.filter - 4 * ONE);
            let m = (part(n, all, a, s.filter - a) << ONE | one) << d | part(n, all, c, d); let k = s.left(); let mut o: Vec<u8> = (0..k).rev().map(|i| (m >> (8 * i)) as u8).collect(); o.extend_from_slice(&f[s.cut..]); return o; } }
    let mut o = vec![255]; o.extend_from_slice(f); o
}
pub fn long(f: &[u8], later: bool) -> Vec<u8> {
    if f.first() == Some(&255) { return f[1..].to_vec(); } let s = Shape::of(later); let k = s.left(); if f.len() <= k { return vec![]; }
    let all = 8 * s.cut; let m = number(&f[..k]); let (d, before) = (all - s.filter - 4 * ONE, s.filter - s.start_bits - s.slots); let one = m >> d & 63; let four = (0..4).fold(0, |n, _| n << ONE | one);
    let mut n = s.start as u128; if s.slots > 0 { n = n << s.slots | SLOTS; } n = n << before | m >> (d + ONE) & ((1 << before) - 1); n = (n << (4 * ONE) | four) << d | m & ((1 << d) - 1);
    let mut o: Vec<u8> = (0..s.cut).rev().map(|i| (n >> (8 * i)) as u8).collect(); o.extend_from_slice(&f[k..]); o
}
