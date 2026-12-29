//! Picture bits as values. Every value is one of 32 levels, so it holds five bits; the first bits of all values
//! together are one coded grid, the second bits the next, and so on, surest first. Each is read with the help
//! of those before it. A second set of five divides each level
//! by 32 once more (the quiet side), for good tape and clean copies.
//!
//! In the details' places the first two bits are taken: there the detail says which eight levels are left.
use crate::block::{Block, Work, Z};
use crate::format::*;
use crate::layout::{ALL, FREE};

const LEVELS: usize = 32;
/// how loud the quiet side is next to the main side
pub const QUIET: f32 = 1.0 / 32.0;
const W: usize = 16;
/// the first two grids fill whole columns of the free places; from here on the first two bits are given
const PIN: usize = FREE / Z * Z;
const STEP: f32 = 0.108_314_85;      // 32 levels with a mean square of 1
const LOW: f32 = -15.5 * STEP;

pub struct Grids { codes: [Vec<Block>; 2], work: Work, llr: Vec<f32> }
/// What is known of a packet's values: grids read on each side, their bytes, and for each value the lowest of
/// the levels still possible.
pub struct Known { pub got: [usize; 2], pub data: Vec<u8>, at: [Vec<u8>; 2], pin: Vec<u8>, pub settled: bool }
fn crc(b: &[u8], tag: u8) -> u16 { let mut c: u16 = 0x1d0f; for &x in b.iter().chain(std::iter::once(&tag)) { c ^= (x as u16) << 8; for _ in 0..8 { c = if c & 0x8000 != 0 { (c << 1) ^ 0x1021 } else { c << 1 }; } } c }
/// neighbouring levels differ in one bit
fn gray(i: u8, j: usize) -> u8 { ((i ^ (i >> 1)) >> (MB - 1 - j)) & 1 }
fn ungray(g: u8) -> u8 { let g = g ^ g >> 1; let g = g ^ g >> 2; g ^ g >> 4 }
/// The lowest level of each value before any grid is read.
fn pins(details: &[u8]) -> Vec<u8> { (0..ALL).map(|i| if i < PIN { 0 } else if i < FREE { 8 * (i & 3) as u8 } else if details[i - FREE] == 0 { 21 } else { 3 }).collect() }
impl Grids {
    pub fn new() -> Grids {
        let side = |s: usize| (0..[MB, QUIETS][s]).map(|j| Block::new(GRID_BYTES[s][j], if s == 0 && j < 2 { PIN / Z } else { ALL / Z }, (1000 + 100 * s + j) as u64)).collect(); Grids { codes: [side(0), side(1)], work: Work::new(), llr: vec![0.0; ALL] }
    }
    /// Bytes of all grids, and the details' coded bits -> the values by place.
    pub fn values(&self, data: &[u8], details: &[u8]) -> Vec<f32> {
        let pin = pins(details); let mut o = vec![0f32; ALL]; let mut p = 0;
        for (s, codes) in self.codes.iter().enumerate() { let mut g = vec![0u8; ALL];
            for (j, c) in codes.iter().enumerate() { let n = c.bytes - 2; let mut by = data[p..p + n].to_vec(); p += n; let k = crc(&by, (j + 8 * s) as u8).to_be_bytes(); by.extend_from_slice(&k); let mut bits = vec![0u8; c.n]; c.encode(&by, &mut bits); for (i, g) in g.iter_mut().enumerate() { *g = *g << 1 | bits.get(i).unwrap_or(&0); } } for g in g.iter_mut() { *g <<= MB - codes.len(); }
            for i in 0..ALL { o[i] += (LOW + STEP * (ungray(g[i]) + if s == 0 { pin[i] } else { 0 }) as f32) * [1.0, QUIET][s]; } } o
    }
    pub fn start(&self, details: &[u8]) -> Known { let pin = pins(details); Known { got: [0, 0], data: vec![], at: [pin.clone(), vec![0; ALL]], pin, settled: false } }
    /// One grid: how sure each bit is, error correction, check.
    fn grid(&mut self, side: usize, y: &[f32], v: &[f32], known: &mut Known) -> bool {
        let j = known.got[side]; let c = &self.codes[side][j]; let half = (LEVELS >> j) / 2; let at = &known.at[side]; let mut sure = 0f32; let pin = |i: usize| if side == 0 { known.pin[i] } else { 0 };
        let mut i = 0; while i < c.n { let m = (c.n - i).min(W); let (mut b, mut h) = ([0f32; W], [0f32; W]); let (mut ea, mut eb) = ([[0f32; W]; LEVELS / 2], [[0f32; W]; LEVELS / 2]); let (mut ma, mut mb) = ([f32::MAX; W], [f32::MAX; W]);
            for k in 0..m { b[k] = y[i + k] - LOW - STEP * at[i + k] as f32; h[k] = 0.5 / v[i + k]; }
            for g in 0..half { let (x, z) = (STEP * g as f32, STEP * (g + half) as f32); for k in 0..W { let (p, q) = (b[k] - x, b[k] - z); ea[g][k] = p * p * h[k]; eb[g][k] = q * q * h[k]; ma[k] = ma[k].min(ea[g][k]); mb[k] = mb[k].min(eb[g][k]); } }
            let (mut p, mut q) = ([0f32; W], [0f32; W]); for g in 0..half { for k in 0..W { p[k] += fexp(ma[k] - ea[g][k]); q[k] += fexp(mb[k] - eb[g][k]); } }
            for k in 0..m { let x = (mb[k] - ma[k] + (p[k] / q[k]).ln()).clamp(-25.0, 25.0); self.llr[i + k] = if gray(at[i + k] - pin(i + k), j) == 0 { x } else { -x }; let a = x.abs(); let e = fexp(-a); sure += 1.0 - ((1.0 + e).ln() + a * e / (1.0 + e)) * std::f32::consts::LOG2_E; } i += m; }
        if sure < 1.02 * 8.0 * c.bytes as f32 || !c.decode(&self.llr[..c.n], &mut self.work, 40) { return false; }
        let mut by = vec![0u8; c.bytes]; for i in 0..8 * c.bytes { by[i / 8] = by[i / 8] << 1 | (self.work.bit(i) as u8 ^ c.wh[i]); } let n = c.bytes - 2; if crc(&by[..n], (j + 8 * side) as u8).to_be_bytes() != by[n..] { return false; } known.data.extend_from_slice(&by[..n]);
        for i in 0..c.n { let l = known.at[side][i]; if gray(l - if side == 0 { known.pin[i] } else { 0 }, j) != self.work.bit(c.perm[i] as usize) as u8 { known.at[side][i] += half as u8; } } known.got[side] += 1; true
    }
    /// Read as many grids as can be. Values by place, and their noise. The quiet side only once the main side
    /// is `settled`: known, and its values looked at once more with that.
    pub fn read(&mut self, y: &[f32], v: &[f32], known: &mut Known) {
        while known.got[0] < MB { if !self.grid(0, y, v, known) { return; } }
        if !known.settled { return; }
        let q = QUIET * QUIET; let sy: Vec<f32> = y.iter().zip(&known.at[0]).map(|(y, &l)| (y - LOW - STEP * l as f32) / QUIET).collect(); let sv: Vec<f32> = v.iter().map(|v| v.clamp(1e-4 * q, 1e3) / q).collect();
        while known.got[1] < QUIETS { if !self.grid(1, &sy, &sv, known) { return; } }
    }
    /// The best guess of every value, and how much of its noise that leaves (squared; negative: the guess has
    /// followed the noise by so much).
    pub fn guess(&self, y: &[f32], v: &[f32], known: &Known) -> (Vec<f32>, Vec<f32>) {
        let main: Vec<f32> = known.at[0].iter().map(|&l| LOW + STEP * l as f32).collect();
        if known.got[0] == MB && !known.settled { return (main, vec![QUIET * QUIET; ALL]); }
        let side = (known.got[0] == MB) as usize; let (mut x, mut e) = (vec![0f32; ALL], vec![0f32; ALL]); let all = LEVELS >> known.got[side]; let gain = [1.0, QUIET][side];
        for i in 0..ALL { let open = if side == 0 && i >= PIN { all.min(8) } else { all }; let base = if side == 0 { main[i] } else { main[i] + QUIET * (LOW + STEP * known.at[1][i] as f32) }; let s = STEP * gain; if open == 1 { x[i] = base; continue; }
            let d = y[i] - base; let h = 0.5 / v[i]; let near = (d / s).round().clamp(0.0, (open - 1) as f32) * s; let least = (d - near) * (d - near) * h; let (mut a, mut b, mut c) = (0f32, 0f32, 0f32);
            for g in 0..open { let k = g as f32; let z = fexp(least - (d - k * s) * (d - k * s) * h); a += z; b += z * k; c += z * k * k; } let m = b / a; x[i] = base + s * m; e[i] = -(s * s * (c / a - m * m)).max(0.0); }
        (x, e)
    }
}
#[inline(always)]
fn fexp(x: f32) -> f32 {             // e^x for x <= 0, good to about 1e-6 relative
    let x = x.max(-80.0) * std::f32::consts::LOG2_E; let k = x.floor(); let f = x - k;
    let p = 1.0 + f * (0.693_147_2 + f * (0.240_226_5 + f * (0.055_504_1 + f * (0.009_618_1 + f * (0.001_333_4 + f * 0.000_154_0))))); f32::from_bits((((k as i32) + 127) << 23) as u32) * p
}
