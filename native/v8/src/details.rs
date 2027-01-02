//! The packet's details as bits: checked, coded (rate 1/3, 64 states) and read back softly.
pub const STATES: usize = 64;
const TAPS: [u32; 3] = [0o133, 0o165, 0o171];
// A different seed rejects the other picture coder's metadata before restore.
#[cfg(all(feature = "weighted-320", not(feature = "fast-30")))]
const CRC_SEED: u16 = 0xe2f0;
#[cfg(feature = "fast-30")]
const CRC_SEED: u16 = 0x1d96;
#[cfg(feature = "weighted-480")]
const CRC_SEED: u16 = 0x4b87;
#[cfg(feature = "weighted-640")]
const CRC_SEED: u16 = 0xb43c;
#[cfg(not(any(feature = "weighted-320", feature = "weighted-480", feature = "weighted-640")))]
const CRC_SEED: u16 = 0x1d0f;
fn crc(b: &[u8]) -> u16 { let mut c = CRC_SEED; for &x in b { c ^= (x as u16) << 15; c = if c & 0x8000 != 0 { (c << 1) ^ 0x1021 } else { c << 1 }; } c }
fn out(reg: u32) -> [u8; 3] { TAPS.map(|t| ((reg & t).count_ones() & 1) as u8) }
/// data bits -> coded bits: 3 x (data + 16 check + 6 closing)
pub fn encode(data: &[u8]) -> Vec<u8> {
    let k = crc(data); let mut reg = 0u32; let mut o = vec![];
    for b in data.iter().copied().chain((0..16).rev().map(|i| (k >> i & 1) as u8)).chain([0; 6]) { reg = (reg << 1 | b as u32) & 127; o.extend(out(reg)); } o
}
/// `llr`: how sure each coded bit is; above 0 means 0. -> the data bits when the check passes
pub fn decode(llr: &[f32]) -> Option<Vec<u8>> {
    let n = llr.len() / 3; let mut m = [f32::MIN / 4.0; STATES]; m[0] = 0.0; let mut from = vec![[0u8; STATES]; n];
    for t in 0..n { let l = &llr[3 * t..3 * t + 3]; let mut z = [f32::MIN / 2.0; STATES];
        for (s, &have) in m.iter().enumerate() { for b in 0..2usize { let reg = s << 1 | b; let c = out(reg as u32); let v = have + (0..3).map(|i| if c[i] == 0 { l[i] } else { -l[i] }).sum::<f32>(); let to = reg & (STATES - 1); if v > z[to] { z[to] = v; from[t][to] = (s >> 5) as u8; } } }
        m = z; }
    let mut s = 0usize; let mut bits = vec![0u8; n]; for t in (0..n).rev() { bits[t] = (s & 1) as u8; s = s >> 1 | (from[t][s] as usize) << 5; }
    let d = n - 22; let k = crc(&bits[..d]); if (0..16).all(|i| bits[d + i] == (k >> (15 - i) & 1) as u8) { bits.truncate(d); Some(bits) } else { None }
}
