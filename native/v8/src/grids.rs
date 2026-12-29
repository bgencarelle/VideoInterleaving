//! The packet's values. Every one is a sum of parts and holds twelve bits, coarse to fine:
//!   2  one of four strong levels: the base picture, together with those of all other values one long code
//!   3  one of eight steps on top: a number of the map (detail.rs), its own and not coded, so it is as good as this
//!      value arrived and lost only with it
//!   2  one of four cells inside the step: a second, less important number of the map, just as open
//!   5  the place inside the cell: the finest detail, one long code again; it takes nearly clean sound
//! The steps reach over into the next strong level. That does no harm: the strong ones are read first and taken off.
//! In the details' places the strong level is one of two, and says a bit of the details.
use crate::block::{Block, Rng, Work, Z};
use crate::detail::{cell, uncell, Step, CELLS_IN, OFTEN, OFTEN_SECOND, STEPS};
use crate::format::*;
use crate::layout::{exposed, tones, ALL, FREE};

const BITS: usize = 12;
/// Places in a cell: what the finest bits say.
const INNER: usize = 32;
/// So many values carry a second number; in the others the whole step is one cell, and the finest bits lie further apart.
pub const SECONDS: usize = 1000;
/// Cells in a value's steps.
#[inline(always)]
fn cells(i: usize) -> usize { if second()[i] { CELLS_IN } else { 1 } }
/// The values with a second number: those in the middle of the band first.
pub fn second() -> &'static [bool] {
    static S: std::sync::OnceLock<Vec<bool>> = std::sync::OnceLock::new();
    S.get_or_init(|| { let mut p: Vec<usize> = (0..ALL).collect(); let mut r = Rng::new(5001); for i in (1..ALL).rev() { p.swap(i, r.below(i + 1)); } p.sort_by_key(|&i| exposed(tones()[i])); let mut o = vec![false; ALL]; for &i in &p[..SECONDS] { o[i] = true; } o })
}
/// The strong levels are this far apart, and the places this much: together a value's mean square is 1. More for the
/// steps gives finer detail, and a base that bears less noise.
const APART: f32 = 0.872;
const STEP: f32 = 0.1333828;
/// From one place to the next, with so many cells in a step.
#[inline(always)]
fn unit(cells: usize) -> f32 { STEP / (cells * INNER) as f32 }
/// Values whose step guards the base instead of carrying a number of the map: more coded bits for the same bytes, so that
/// it bears the loss of more than half of the tones. The map gives up its least important numbers for it.
pub const GUARDS: usize = 320;
pub fn guard() -> &'static [bool] {
    static G: std::sync::OnceLock<Vec<bool>> = std::sync::OnceLock::new();
    G.get_or_init(|| { let mut p: Vec<usize> = (0..FREE).collect(); let mut r = Rng::new(5000); for i in (1..FREE).rev() { p.swap(i, r.below(i + 1)); } p.sort_by_key(|&i| exposed(tones()[i])); let mut o = vec![false; ALL]; for &i in &p[..GUARDS] { o[i] = true; } o })
}
/// A last touch of typical size, next to the distance of two places. It is a little noise to the finest bits.
const TOUCH: f32 = 0.16;
/// What the finest bits look like while they are not known.
pub const QUIET: f32 = STEP / 2.0 * 0.288_675;

struct Grid { code: Block, slots: Vec<u32> }     // coded bit -> 16 x value + bit
pub struct Grids { grids: Vec<Grid>, work: Work, llr: Vec<f32> }
/// What is known of a packet's values: coded parts read, their bytes, each value's strong level, and its place on top.
/// `lean`: how sure the error correction is of the next part's bits where it could not finish. Worth a better look.
pub struct Known { pub got: usize, pub data: Vec<u8>, strong: Vec<f32>, at: Vec<u16>, pub settled: bool, lean: Vec<[f32; BITS]> }
impl Known {
    /// A guard's step, once the base is read.
    fn step(&self, i: usize) -> Option<usize> { (self.got > 0 && guard()[i]).then(|| self.at[i] as usize / (cells(i) * INNER)) }
}
fn crc(b: &[u8], tag: u8) -> u16 { let mut c: u16 = 0x1d0f; for &x in b.iter().chain(std::iter::once(&tag)) { c ^= (x as u16) << 8; for _ in 0..8 { c = if c & 0x8000 != 0 { (c << 1) ^ 0x1021 } else { c << 1 }; } } c }
/// neighbours differ in one bit
fn gray(i: usize) -> usize { i ^ i >> 1 }
fn ungray(g: usize) -> usize { let g = g ^ g >> 1; let g = g ^ g >> 2; g ^ g >> 4 }
fn strong(quarter: usize) -> f32 { APART * (quarter as f32 - 1.5) }
fn on_top(place: f32, cells: usize) -> f32 { unit(cells) * (place - 0.5 * (STEPS * cells * INNER - 1) as f32) }

/// Weights of what a value may be: `N` things in a row.
struct Near { from: usize, shift: usize, n: usize, w: [f32; NEAR] }
const NEAR: usize = 32;
/// Strong level x 8 + step, while neither is known.
#[inline(always)]
fn any(y: f32, v: f32, guard: bool) -> [f32; NEAR] {
    let h = 0.5 / (v + STEP * STEP / 12.0); let mut w = [0f32; NEAR]; let mut least = f32::MAX;
    for k in 0..NEAR { let x = y - APART * ((k / STEPS) as f32 - 1.5) - STEP * ((k % STEPS) as f32 - 3.5); w[k] = x * x * h; least = least.min(w[k]); }
    for k in 0..NEAR { w[k] = fexp(least - w[k]) * if guard { 0.125 } else { OFTEN[k % STEPS] }; } w
}
/// The places near `d`, counted from the first, no finer than the noise `v` (squared) can tell apart. `step`: when known.
#[inline(always)]
fn near(d: f32, v: f32, step: Option<usize>, cells: usize) -> Near {
    let (places, fine, top) = (cells * INNER, STEPS * cells * INNER, if cells == 1 { 3 } else { 5 });
    let mut shift = 0; while shift < top && (1u32 << (2 * shift + 2)) as f32 <= 0.5 * v { shift += 1; }
    let s = (1u32 << shift) as f32; let v = v + (s * s - 1.0) / 12.0; let sigma = v.sqrt(); let (first, last) = step.map_or((0, (fine >> shift) - 1), |s| (s * places >> shift, ((s + 1) * places >> shift) - 1));
    let c = (d - 0.5 * (s - 1.0)) / s; let reach = (4.6 * sigma / s).ceil().clamp(1.0, 14.0); let (a, b) = ((c - reach).ceil().clamp(first as f32, last as f32) as usize, (c + reach).floor().clamp(first as f32, last as f32) as usize);
    let (a, b) = if shift == top { (first, last) } else if a == b { (a.saturating_sub(1).max(first), (b + 1).min(last)) } else { (a, b) }; let b = b.min(a + NEAR - 1); let mut o = Near { from: a, shift, n: b - a + 1, w: [0.0; NEAR] }; let h = 0.5 * s * s / v; let close = c.clamp(a as f32, b as f32).round(); let least = (c - close) * (c - close) * h;
    for k in 0..NEAR { let x = c - (a + k) as f32; o.w[k] = if k < o.n { fexp(least - x * x * h) * often((a + k) << shift, cells) } else { 0.0 }; } o
}
/// How often a place comes: by its two numbers.
#[inline(always)]
fn often(place: usize, cells: usize) -> f32 { let c = place / INNER; if cells == 1 { OFTEN[c % STEPS] } else { let c = c % (STEPS * CELLS_IN); OFTEN[c / CELLS_IN] * OFTEN_SECOND[c % CELLS_IN] } }
impl Near { fn place(&self, k: usize) -> usize { (self.from + k) << self.shift } }
/// A value's ten bits, from its quarter and its place. The finest go round in a ring, step after step: next to a step's edge only one of them is in doubt.
fn bits(quarter: usize, place: usize) -> usize { gray(quarter) << (BITS - 2) | place & 0x3e0 | gray(place & 31) }
impl Grids {
    pub fn new() -> Grids {
        let grids = (0..GRIDS).map(|g| { let mut slots: Vec<u32> = (SPAN[g].0..SPAN[g].1).flat_map(|b| (0..if b < 2 { FREE } else { ALL }).map(move |i| (16 * i + b) as u32)).collect();
            if g == 0 { slots.extend((0..FREE).filter(|&i| guard()[i]).flat_map(|i| (2..5).map(move |b| (16 * i + b) as u32))); }
            let mut r = Rng::new((2000 + g) as u64); for i in (1..slots.len()).rev() { slots.swap(i, r.below(i + 1)); } let cols = slots.len() / Z; slots.truncate(cols * Z); Grid { code: Block::new(GRID_BYTES[g], cols, (3000 + g) as u64), slots } }).collect();
        Grids { grids, work: Work::new(), llr: vec![] }
    }
    /// Bytes of the coded parts, the map's step of every value, and the details' coded bits -> the values by place.
    pub fn values(&self, data: &[u8], steps: &[u8], touches: &[f32], details: &[u8]) -> Vec<f32> {
        let mut o = vec![0usize; ALL]; let mut p = 0;
        for (j, g) in self.grids.iter().enumerate() { let n = g.code.bytes - 2; let mut by = data[p..p + n].to_vec(); p += n; let k = crc(&by, j as u8).to_be_bytes(); by.extend_from_slice(&k);
            let mut bits = vec![0u8; g.code.n]; g.code.encode(&by, &mut bits); for (&s, &b) in g.slots.iter().zip(&bits) { o[s as usize / 16] |= (b as usize) << (BITS - 1 - s as usize % 16); } }
        o.iter().zip(steps).enumerate().map(|(i, (&g, &m))| if i < FREE { strong(ungray(g >> (BITS - 2))) } else { bit(details[i - FREE]) } + { let m = if guard()[i] { ungray(g >> 7 & 7) } else { m as usize }; let c = if second()[i] { cell(m, steps[ALL + i] as usize) } else { m }; on_top((c * INNER + ungray(g & 31)) as f32 + TOUCH * touches.get(i).copied().unwrap_or(0.0), cells(i)) }).collect()
    }
    pub fn start(&self, details: &[u8]) -> Known { Known { got: 0, data: vec![], strong: (0..ALL).map(|i| if i < FREE { 0.0 } else { bit(details[i - FREE]) }).collect(), at: vec![0; ALL], settled: false, lean: vec![] } }
    /// Where a value's place is, when its strong level is known.
    fn off(&self, y: f32, known: &Known, i: usize) -> f32 { let c = cells(i); (y - known.strong[i]) / unit(c) + 0.5 * (STEPS * c * INNER - 1) as f32 }
    /// One coded part: how sure each bit is, error correction, check.
    fn grid(&mut self, y: &[f32], v: &[f32], known: &mut Known) -> bool {
        let j = known.got; let g = &self.grids[j]; let (from, to) = SPAN[j]; let mut sure = [[0f32; BITS]; ALL]; let how = |one: f32, all: f32| { let p = one.min(all); ((all - p + 1e-12) / (p + 1e-12)).ln().clamp(-25.0, 25.0) };
        if j == 0 { for i in 0..FREE { let w = any(y[i], v[i], guard()[i]); let q: [f32; 4] = std::array::from_fn(|q| w[q * STEPS..(q + 1) * STEPS].iter().sum()); let all = q.iter().sum(); for b in 0..2 { sure[i][b] = how((0..4).map(|k| if gray(k) >> (1 - b) & 1 == 1 { q[k] } else { 0.0 }).sum(), all); }
            if guard()[i] { for b in 2..5 { sure[i][b] = how((0..NEAR).map(|k| if gray(k % STEPS) >> (4 - b) & 1 == 1 { w[k] } else { 0.0 }).sum(), all); } } } }
        else { for i in 0..ALL { let e = near(self.off(y[i], known, i), v[i] / unit(cells(i)).powi(2), known.step(i), cells(i)); let mut one = [0f32; BITS]; let mut all = 0f32; for k in 0..e.n { let g = bits(0, e.place(k)); all += e.w[k]; for b in from..to { one[b] += e.w[k] * (g >> (BITS - 1 - b) & 1) as f32; } }
            for b in from..to { if BITS - 1 - b < e.shift { break; } sure[i][b] = how(one[b], all); } } }
        self.llr.clear(); let mut worth = 0f32; for &s in &g.slots { let x = sure[s as usize / 16][s as usize % 16]; self.llr.push(x); let a = x.abs(); let e = fexp(-a); worth += 1.0 - ((1.0 + e).ln() + a * e / (1.0 + e)) * std::f32::consts::LOG2_E; }
        let c = &g.code; known.lean.clear(); let share = worth / (8.0 * c.bytes as f32); if share < 0.85 { return false; }
        if !c.decode(&self.llr, &mut self.work, if share < 1.02 { 12 } else { 50 }) { known.lean.resize(ALL, [0.0; BITS]); for (k, &s) in g.slots.iter().enumerate() { let p = c.perm[k] as usize; known.lean[s as usize / 16][s as usize % 16] = self.work.q[p / Z][p % Z].clamp(-12.0, 12.0); } return false; }
        let mut by = vec![0u8; c.bytes]; for i in 0..8 * c.bytes { by[i / 8] = by[i / 8] << 1 | (self.work.bit(i) as u8 ^ c.wh[i]); } let n = c.bytes - 2; if crc(&by[..n], j as u8).to_be_bytes() != by[n..] { return false; } known.data.extend_from_slice(&by[..n]);
        let mut o = vec![0usize; ALL]; for (k, &s) in g.slots.iter().enumerate() { o[s as usize / 16] |= (self.work.bit(c.perm[k] as usize) as usize) << (BITS - 1 - s as usize % 16); }
        if j == 0 { for i in 0..FREE { known.strong[i] = strong(ungray(o[i] >> (BITS - 2))); if guard()[i] { known.at[i] = (ungray(o[i] >> 7 & 7) * cells(i) * INNER) as u16; } } }
        // the finest bits also settle which step it was: the same bits come only once in each
        else { for i in 0..ALL { let f = ungray(o[i] & 31); let (a, b) = { let n = cells(i); known.step(i).map_or((0, STEPS * n - 1), |s| (s * n, (s + 1) * n - 1)) }; let m = ((self.off(y[i], known, i) - f as f32) / INNER as f32).round().clamp(a as f32, b as f32) as usize; known.at[i] = (m * INNER + f) as u16; } }
        known.got += 1; true
    }
    /// Read as many coded parts as can be. Until the base is known and the values have been looked at with that, the finest bits are noise.
    pub fn read(&mut self, y: &[f32], v: &[f32], known: &mut Known) { while known.got < GRIDS { if known.got == 1 && !known.settled { return; } if !self.grid(y, v, known) { return; } } }
    /// The last touches (detail.rs), once all coded parts are read: what is left of a value, as far as its noise lets it count.
    pub fn touches(&self, y: &[f32], v: &[f32], known: &Known) -> Vec<f32> {
        // How noisy each tone is shows best in what is left itself: more than touches would be. Neighbours help.
        let left: Vec<f32> = (0..ALL).map(|i| self.off(y[i], known, i) - known.at[i] as f32).collect(); let (mut e, mut w) = ([0f32; NB], [0f32; NB]);
        for (i, r) in left.iter().enumerate() { let t = tones()[i]; e[t] += (r * r).min(25.0) - TOUCH * TOUCH; w[t] += unit(cells(i)).powi(-2); }
        let noise: [f32; NB] = std::array::from_fn(|t| { let near = t.saturating_sub(3)..(t + 4).min(NB); (e[near.clone()].iter().sum::<f32>() / w[near].iter().sum::<f32>().max(1e-9)).max(0.0) });
        (0..ALL).map(|i| { let u = unit(cells(i)); left[i] * TOUCH / (TOUCH * TOUCH + v[i].max(noise[tones()[i]]) / (u * u)) }).collect()
    }
    /// What is known of the map's numbers: every value's step, then every value's cell inside the step.
    pub fn steps(&self, y: &[f32], v: &[f32], known: &Known) -> Vec<Step> {
        let mut o = vec![[0f32; STEPS]; 2 * ALL]; let mut add = |i: usize, c: usize, w: f32| { if !second()[i] { o[i][c] += w / OFTEN[c]; return; } let (m, s) = uncell(c); o[i][m] += w / OFTEN[m]; o[ALL + i][s] += w / OFTEN_SECOND[s]; };
        for i in 0..ALL { let d = self.off(y[i], known, i); let (n, u) = (cells(i), unit(cells(i)));
            // All parts read: the place inside the cell is certain, the cell itself only as far as this value arrived. One in
            // a hole may be any of them, and then counts as nothing instead of as a guess.
            if known.got == GRIDS { let d = d - (known.at[i] as usize % INNER) as f32; let h = 0.5 * u * u / v[i]; let (a, b) = known.step(i).map_or((0, STEPS * n), |s| (s * n, (s + 1) * n));
                let far = |c: usize| (d - (c * INNER) as f32).powi(2) * h; let least = (a..b).map(far).fold(f32::MAX, f32::min); for c in a..b { add(i, c, fexp(least - far(c)) * often(c * INNER, n)); } }
            else { let e = near(d, v[i] / (u * u), known.step(i), n); for k in 0..e.n { add(i, e.place(k) / INNER, e.w[k]); } } }
        for o in o.iter_mut() { let most = o.iter().cloned().fold(1e-30, f32::max); for o in o.iter_mut() { *o /= most; } } o
    }
    /// The best guess of every value, and how much of its noise that leaves (squared; negative: the guess has
    /// followed the noise by so much).
    pub fn guess(&self, y: &[f32], v: &[f32], known: &Known) -> (Vec<f32>, Vec<f32>) {
        let (mut x, mut e) = (vec![0f32; ALL], vec![0f32; ALL]); let cost = |q: &[f32; BITS], g: usize, from: usize, to: usize| -> f32 { (from..to).map(|b| if g >> (BITS - 1 - b) & 1 == 1 { q[b].max(0.0) } else { (-q[b]).max(0.0) }).sum() };
        for i in 0..ALL { let lean = known.lean.get(i);
            if known.got == GRIDS { x[i] = known.strong[i] + on_top(known.at[i] as f32, cells(i)); continue; }
            let (mut a, mut b, mut c) = (1e-30f32, 0f32, 0f32); let mut add = |w: f32, z: f32| { a += w; b += w * z; c += w * z * z; };
            if known.got == 0 && i < FREE { let mut w = any(y[i], v[i], guard()[i]); if let Some(q) = lean { for k in 0..4 { let f = fexp(-cost(q, gray(k) << (BITS - 2), 0, 2)); for (s, w) in w[k * STEPS..(k + 1) * STEPS].iter_mut().enumerate() { *w *= if guard()[i] { f * fexp(-cost(q, gray(s) << 7, 2, 5)) } else { f }; } } }
                for (k, &w) in w.iter().enumerate() { add(w, APART * ((k / STEPS) as f32 - 1.5) + STEP * ((k % STEPS) as f32 - 3.5)); } let m = b / a; x[i] = m; e[i] = -((c / a - m * m).max(0.0) + STEP * STEP / 12.0); continue; }
            let (c4, u) = (cells(i), unit(cells(i))); let places = (c4 * INNER) as f32; let noise = v[i] / (u * u); let d = self.off(y[i], known, i);
            // the step is plain to see, and what is on top of it is not looked at: a guess that does not follow the noise
            if known.got == 1 && !known.settled && v[i] < 0.088 * STEP * STEP { x[i] = known.strong[i] + on_top(known.step(i).map_or((d / places).floor().clamp(0.0, STEPS as f32 - 1.0), |s| s as f32) * places + 0.5 * (places - 1.0), c4); e[i] = STEP * STEP / 12.0; continue; }
            let n = near(d, noise, known.step(i), c4); let s = (1u32 << n.shift) as f32; for k in 0..n.n { let mut w = n.w[k]; if let (1, Some(q)) = (known.got, lean) { w *= fexp(-cost(q, bits(0, n.place(k)), SPAN[1].0, SPAN[1].1 - n.shift.min(5))); } add(w, k as f32); }
            let m = b / a; x[i] = known.strong[i] + on_top((n.from as f32 + m) * s + 0.5 * (s - 1.0), c4); e[i] = -u * u * (s * s * (c / a - m * m).max(0.0) + (s * s - 1.0) / 12.0); }
        (x, e)
    }
}
/// A detail's strong level.
fn bit(b: u8) -> f32 { if b == 0 { LEVEL } else { -LEVEL } }
const LEVEL: f32 = 1.0;
#[inline(always)]
fn fexp(x: f32) -> f32 {             // e^x for x <= 0, good to about 1e-6 relative
    let x = x.max(-80.0) * std::f32::consts::LOG2_E; let k = x.floor(); let f = x - k;
    let p = 1.0 + f * (0.693_147_2 + f * (0.240_226_5 + f * (0.055_504_1 + f * (0.009_618_1 + f * (0.001_333_4 + f * 0.000_154_0))))); f32::from_bits((((k as i32) + 127) << 23) as u32) * p
}
