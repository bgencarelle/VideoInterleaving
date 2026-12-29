//! Bits in between the levels. A place's value is free in its last bit of size: the sender may move it to any of
//! 32 spots inside a step of 1.2, and the levels only see that as noise. The spots are 4 far apart and 8 close
//! around each of those. The details' places have only such 8, around the detail.
//!
//! Bits of all that are coded in four parts, surest first, each read with the help of those before it: which
//! of the 4, and then the 8, halved three times.
use crate::block::{Block, Work};
use crate::format::*;
use crate::levels::{ALL, PLACES};

/// the step of a place, and the spots in it
pub const STEP: f32 = 1.2;
const SPOTS: usize = 32;
/// width of the 8 spots around each of the 4
pub const WIDTH: f32 = 0.26;
/// columns of 31 bits of each part
const COLS: [usize; 4] = [120, 73, 73, 73];
const W: usize = 16;

/// where the middle of the first 8 spots is: the details' places count from there
pub const FIRST: f32 = -1.5 * STEP / 4.0;
pub struct Sharp { codes: Vec<Block>, work: Work }
fn crc(b: &[u8], tag: u8) -> u16 { let mut c: u16 = 0x1d0f; for &x in b.iter().chain(std::iter::once(&tag)) { c ^= (x as u16) << 8; for _ in 0..8 { c = if c & 0x8000 != 0 { (c << 1) ^ 0x1021 } else { c << 1 }; } } c }
/// Numbers written so that neighbours differ in one bit (Gray), back to plain ones.
fn ungray(g: usize) -> usize { let g = g ^ g >> 1; let g = g ^ g >> 2; g ^ g >> 4 }
/// Bits of the parts for one place: (part, number of the bit in it, weight in the place's gray number).
/// The details' places have none of the first part.
fn bits(place: usize) -> [(usize, usize, usize); 5] { let first = if place < PLACES { 0 } else { usize::MAX / 2 }; [(0, first + place, 16), (0, first + PLACES + place, 8), (1, place, 4), (2, place, 2), (3, place, 1)] }
/// Where a spot is, from the middle of its step.
fn at(gray: usize) -> f32 { (ungray(gray >> 3) as f32 - 1.5) * (STEP / 4.0) + (ungray(gray & 7) as f32 - 3.5) * (WIDTH / 8.0) }
/// What is known of a packet's places: the gray number's bits read so far, and how many of its lowest are not.
pub struct Known { pub parts: usize, pub data: Vec<u8>, gray: Vec<u8> }
impl Sharp {
    pub fn new() -> Sharp { Sharp { codes: (0..4).map(|j| Block::new(PARTS[j], COLS[j], 3000 + j as u64)).collect(), work: Work::new() } }
    /// Picture bytes of all parts, and the values by place -> the values moved to their spots; for the
    /// details' places how far to move them
    pub fn values(&self, data: &[u8], levels: &[f32]) -> Vec<f32> {
        let mut p = 0; let coded: Vec<Vec<u8>> = self.codes.iter().enumerate().map(|(j, c)| { let n = c.bytes - 2; let mut by = data[p..p + n].to_vec(); p += n; let k = crc(&by, j as u8).to_be_bytes(); by.extend_from_slice(&k); let mut o = vec![0u8; c.n]; c.encode(&by, &mut o); o }).collect();
        (0..ALL).map(|i| { let g = bits(i).iter().map(|b| if coded[b.0].get(b.1) == Some(&1) { b.2 } else { 0 }).sum(); let o = at(g); if i >= PLACES { return o - FIRST; } ((levels.get(i).copied().unwrap_or(0.0) - o) / STEP).round() * STEP + o }).collect()
    }
    /// How sure each bit of a part is.
    fn certainty(&self, part: usize, y: &[f32], v: &[f32], known: &[u8], out: &mut [f32]) {
        // the bits of this part and all finer ones are open
        let mine: Vec<usize> = (0..5).filter(|&b| bits(0)[b].0 == part).collect(); let open = 2 * bits(0)[mine[0]].2; let spot: [f32; SPOTS] = std::array::from_fn(at);
        let mut i = 0; while i < ALL { let m = (ALL - i).min(W); let mut e = [[0f32; W]; SPOTS]; let mut least = [f32::MAX; W]; let (mut yy, mut h) = ([0f32; W], [0f32; W]); for k in 0..m { yy[k] = y[i + k]; h[k] = 0.5 / v[i + k]; }
            for (g, e) in e[..open].iter_mut().enumerate() { let mut x = [0f32; W]; for k in 0..m { x[k] = spot[known[i + k] as usize + g]; }
                for k in 0..W { let d = yy[k] - x[k]; let d = d - STEP * (d / STEP).round_ties_even(); e[k] = d * d * h[k]; least[k] = least[k].min(e[k]); } }
            for e in e[..open].iter_mut() { for k in 0..W { e[k] = fexp(least[k] - e[k]); } }
            for &b in &mine { let bit = bits(i)[b].2; let (mut p, mut q) = ([1e-30f32; W], [1e-30f32; W]); for (g, e) in e[..open].iter().enumerate() { let s = if g & bit == 0 { &mut p } else { &mut q }; for k in 0..W { s[k] += e[k]; } }
                for k in 0..m { if let Some(o) = out.get_mut(bits(i + k)[b].1) { *o = (p[k] / q[k]).ln().clamp(-25.0, 25.0); } } }
            i += m; }
    }
    /// Read what can be read of the parts, from `known` on. Values by place, and their noise.
    pub fn read(&mut self, y: &[f32], v: &[f32], known: Option<Known>) -> Known {
        let mut o = known.unwrap_or_else(|| Known { parts: 0, data: vec![], gray: vec![0; ALL] });
        while o.parts < PARTS.len() { let j = o.parts; let mut llr = vec![0f32; self.codes[j].n]; self.certainty(j, y, v, &o.gray, &mut llr); let c = &self.codes[j];
            let mut sure = 0f32; for x in &llr { let a = x.abs(); let e = fexp(-a); sure += 1.0 - ((1.0 + e).ln() + a * e / (1.0 + e)) * std::f32::consts::LOG2_E; }
            if sure < 1.02 * 8.0 * c.bytes as f32 || !c.decode(&llr, &mut self.work, 40) { break; }
            let mut by = vec![0u8; c.bytes]; for i in 0..8 * c.bytes { by[i / 8] = by[i / 8] << 1 | (self.work.bit(i) as u8 ^ c.wh[i]); } let k = c.bytes - 2; if crc(&by[..k], j as u8).to_be_bytes() != by[k..] { break; } o.data.extend_from_slice(&by[..k]);
            for i in 0..ALL { for b in bits(i) { if b.0 == j && b.1 < c.n && self.work.bit(c.perm[b.1] as usize) { o.gray[i] |= b.2 as u8; } } } o.parts += 1; }
        o
    }
    /// The values a sender must have sent, as far as the parts read tell, and how far (squared) each may be off.
    pub fn sent(&self, known: &Known, y: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let parts = known.parts; if parts == 0 { return (vec![0.0; ALL], vec![1e3; ALL]); } let open = 16 >> parts; let wide = WIDTH / 8.0 * open as f32; let off = if open == 1 { 0.0 } else { wide * wide / 12.0 };
        (0..ALL).map(|i| { let g = known.gray[i] as usize; let (a, z) = (g..g + open).map(at).fold((f32::MAX, f32::MIN), |r, x| (r.0.min(x), r.1.max(x))); let mid = (a + z) / 2.0; (mid + STEP * ((y[i] - mid) / STEP).round(), off) }).unzip()
    }
}
#[inline(always)]
fn fexp(x: f32) -> f32 {             // e^x for x <= 0, good to about 1e-6 relative
    let x = x.max(-80.0) * std::f32::consts::LOG2_E; let k = x.floor(); let f = x - k;
    let p = 1.0 + f * (0.693_147_2 + f * (0.240_226_5 + f * (0.055_504_1 + f * (0.009_618_1 + f * (0.001_333_4 + f * 0.000_154_0))))); f32::from_bits((((k as i32) + 127) << 23) as u32) * p
}
