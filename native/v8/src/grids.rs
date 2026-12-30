//! The packet's values. Every one is a sum of parts and holds twelve bits, coarse to fine:
//!   2  one of four strong levels: the base picture, together with those of all other values one long code
//!   3  one of eight steps on top: a number of the map (detail.rs), its own and not coded, so it is as good as this
//!      value arrived and lost only with it
//!   2  one of four cells inside the step: a second, less important number of the map, just as open
//!   5  the place inside the cell: the finest detail, one long code again; it takes nearly clean sound
//! The steps reach over into the next strong level. That does no harm: the strong ones are read first and taken off.
//! In the details' places the strong level is one of two, and says a bit of the details.
use crate::block::{Block, Rng, Work, Z};
use crate::detail::{cell, Step, CELLS_IN, OFTEN, OFTEN_SECOND, STEPS};
use crate::fast::{self, eight, sum, Eight, W};
use crate::format::*;
use crate::layout::{exposed, tones, ALL, FREE};

const BITS: usize = 12;
/// Places in a step. With four cells in it, a cell has eight of them, otherwise all: which one of those it is, the finest bits say.
const PLACES: usize = 32;
#[inline(always)]
fn inner(cells: usize) -> usize { PLACES / cells }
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
/// From one place to the next.
const UNIT: f32 = STEP / PLACES as f32;
/// Values whose step guards the base instead of carrying a number of the map: more coded bits for the same bytes, so that
/// it bears the loss of more than half of the tones. The map gives up its least important numbers for it.
pub const GUARDS: usize = 320;
pub fn guard() -> &'static [bool] {
    static G: std::sync::OnceLock<Vec<bool>> = std::sync::OnceLock::new();
    G.get_or_init(|| { let mut p: Vec<usize> = (0..FREE).collect(); let mut r = Rng::new(5000); for i in (1..FREE).rev() { p.swap(i, r.below(i + 1)); } p.sort_by_key(|&i| exposed(tones()[i])); let mut o = vec![false; ALL]; for &i in &p[..GUARDS] { o[i] = true; } o })
}
/// The deep bits: every place is parted again, into so many, and which one it is says four bits of one more code.
/// Only a clean line carries them (noise some 80 dB down). To everything above they are a little noise.
const PARTS: usize = 16;
/// Where a part is, in places.
#[inline(always)]
fn within(part: usize) -> f32 { (part as f32 + 0.5) / PARTS as f32 - 0.5 }
/// What the finest bits look like while they are not known.
pub const QUIET: f32 = STEP / 2.0 * 0.288_675;

struct Grid { codes: Vec<Block>, slots: Vec<u32> }     // one code for each of SIZES; coded bit -> 16 x value + bit
pub struct Grids { grids: Vec<Grid>, work: Work, llr: Vec<f32>, values: Vec<Value>, tables: Tables }
/// What does not change about a value: its cells, whether it is a guard.
#[derive(Clone, Copy)]
struct Value { cells: usize, guard: bool }
/// What is known of a packet's values: coded parts read, their bytes, each value's strong level, and its place on top.
/// `which`: the size of each part, once it is beyond doubt.
/// `lean`: how sure the error correction is of the next part's bits where it could not finish. Worth a better look.
pub struct Known { pub got: usize, pub data: [Vec<u8>; GRIDS], strong: Vec<f32>, at: Vec<u16>, part: Vec<u8>, pub settled: bool, lean: Vec<[f32; BITS]>, which: [Option<usize>; GRIDS] }
impl Known {
    /// A guard's step, once the base is read.
    fn step(&self, i: usize) -> Option<usize> { (self.got > 0 && guard()[i]).then(|| self.at[i] as usize / PLACES) }
}
fn crc(b: &[u8], tag: u8) -> u16 { let mut c: u16 = 0x1d0f; for &x in b.iter().chain(std::iter::once(&tag)) { c ^= (x as u16) << 8; for _ in 0..8 { c = if c & 0x8000 != 0 { (c << 1) ^ 0x1021 } else { c << 1 }; } } c }
/// A size whose checks agree so well (Block::agrees; a wrong one: about 0, plus or minus 1) is not looked for again.
const CERTAIN: f32 = 12.0;
/// neighbours differ in one bit
fn gray(i: usize) -> usize { i ^ i >> 1 }
fn ungray(g: usize) -> usize { let g = g ^ g >> 1; let g = g ^ g >> 2; g ^ g >> 4 }
fn strong(quarter: usize) -> f32 { APART * (quarter as f32 - 1.5) }
fn on_top(place: f32) -> f32 { UNIT * (place - 0.5 * (STEPS * PLACES - 1) as f32) }

/// At most so many things a value may be are looked at.
const NEAR: usize = 32;
/// For every number of cells and every shift, by place >> shift: how often a place comes, and each of its finest bits
/// (1 or 0). NEAR zeros follow.
struct Table { often: Vec<f32>, bit: [Vec<f32>; FINE] }
const FINE: usize = SPAN[1].1 - SPAN[1].0;
/// `at`, `often`: the sum a strong level and a step make, and how often it comes (without, with a guard); by strong level x 8 + step.
struct Tables { near: [Vec<Table>; 2], at: [f32; NEAR], often: [[f32; NEAR]; 2], count: [f32; 2 * NEAR] }
impl Tables {
    fn new() -> Tables {
        let near = [1, CELLS_IN].map(|cells| (0..=5).map(|shift| { let n = STEPS * PLACES >> shift; let row = |f: &dyn Fn(usize) -> f32| (0..n + NEAR).map(|k| if k < n { f(k << shift) } else { 0.0 }).collect::<Vec<f32>>();
            Table { often: row(&|p| often(p, cells)), bit: std::array::from_fn(|b| row(&|p| (gray(p % inner(cells)) >> (FINE - 1 - b) & 1) as f32)) } }).collect());
        Tables { near, at: std::array::from_fn(|k| APART * ((k / STEPS) as f32 - 1.5) + STEP * ((k % STEPS) as f32 - 3.5)), often: [std::array::from_fn(|k| OFTEN[k % STEPS]), [0.125; NEAR]], count: std::array::from_fn(|k| if k < NEAR { 1.0 } else { 0.0 }) }
    }
    /// Weights of strong level x 8 + step, while neither is known. `less`: taken from the exponents.
    #[inline(always)]
    fn any(&self, y: f32, v: f32, guard: bool, less: &[f32; NEAR]) -> [f32; NEAR] {
        let h = 0.5 / (v + STEP * STEP / 12.0); let mut w = [0f32; NEAR]; for k in 0..NEAR { let x = y - self.at[k]; w[k] = x * x * h; } let least = (0..W).map(|j| w[j].min(w[W + j]).min(w[2 * W + j]).min(w[3 * W + j])).fold(f32::MAX, f32::min);
        let often = &self.often[guard as usize]; for c in (0..NEAR).step_by(W) { let e = fast::exp(&std::array::from_fn(|j| least - w[c + j] - less[c + j])); for j in 0..W { w[c + j] = e[j] * often[c + j]; } } w
    }
    /// The places near `d`, counted from the first, no finer than the noise `v` (squared) can tell apart. `step`: when known.
    #[inline(always)]
    fn near(&self, d: f32, v: f32, step: Option<usize>, cells: usize) -> Near<'_> {
        let (places, fine, top) = (PLACES, STEPS * PLACES, 3);
        let mut shift = 0; while shift < top && (1u32 << (2 * shift + 2)) as f32 <= 0.5 * v { shift += 1; }
        let s = (1u32 << shift) as f32; let v = v + (s * s - 1.0) / 12.0; let sigma = v.sqrt(); let (first, last) = step.map_or((0, (fine >> shift) - 1), |s| (s * places >> shift, ((s + 1) * places >> shift) - 1));
        let c = (d - 0.5 * (s - 1.0)) / s; let reach = (4.6 * sigma / s).ceil().clamp(1.0, 14.0); let (a, b) = ((c - reach).ceil().clamp(first as f32, last as f32) as usize, (c + reach).floor().clamp(first as f32, last as f32) as usize);
        let (a, b) = if shift == top { (first, last) } else if a == b { (a.saturating_sub(1).max(first), (b + 1).min(last)) } else { (a, b) }; let b = b.min(a + NEAR - 1); let h = 0.5 * s * s / v; let close = c.clamp(a as f32, b as f32).round();
        Near { from: a, shift, n: b - a + 1, c: c - a as f32, h, least: (c - close) * (c - close) * h, count: &self.count, table: &self.near[(cells > 1) as usize][shift] }
    }
}
/// What a value may be: `n` things in a row, eight at a time.
struct Near<'a> { from: usize, shift: usize, n: usize, c: f32, h: f32, least: f32, count: &'a [f32; 2 * NEAR], table: &'a Table }
const COUNT: Eight = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
impl Near<'_> {
    fn place(&self, k: usize) -> usize { (self.from + k) << self.shift }
    /// Weights of those from `k` on. `less`: taken from the exponents.
    /// Things past the last count as 0, but may be nearer than any that counts: held down, or infinity x 0 comes of it.
    #[inline(always)]
    fn weights(&self, k: usize, less: &Eight) -> Eight {
        let mut x = [0f32; W]; for j in 0..W { let d = self.c - (k as f32 + COUNT[j]); x[j] = (self.least - d * d * self.h - less[j]).min(60.0); }
        let e = fast::exp(&x); let (often, keep) = (eight(&self.table.often, self.from + k), eight(self.count, NEAR - self.n + k)); std::array::from_fn(|j| e[j] * often[j] * keep[j])
    }
    #[inline(always)]
    fn bit(&self, b: usize, k: usize) -> &Eight { eight(&self.table.bit[b], self.from + k) }
}
/// How often a place comes: by its two numbers.
fn often(place: usize, cells: usize) -> f32 { let c = place / inner(cells); if cells == 1 { OFTEN[c % STEPS] } else { let c = c % (STEPS * CELLS_IN); OFTEN[c / CELLS_IN] * OFTEN_SECOND[c % CELLS_IN] } }
/// How sure bits are: of all weight, `one` says 1.
#[inline(always)]
fn how(one: &Eight, all: f32) -> Eight { let mut x = [0f32; W]; for j in 0..W { let p = one[j].min(all); x[j] = (all - p + 1e-12) / (p + 1e-12); } let l = fast::ln(&x); std::array::from_fn(|j| l[j].clamp(-25.0, 25.0)) }
impl Grids {
    pub fn new() -> Grids {
        let grids = (0..GRIDS).map(|g| { let mut slots: Vec<u32> = if g == DEEP { (0..4).flat_map(|b| (0..ALL).map(move |i| (16 * i + b) as u32)).collect() } else { (SPAN[g].0..SPAN[g].1).flat_map(|b| (0..if b < 2 { FREE } else { ALL }).filter(move |&i| b < 2 || b >= BITS - inner(cells(i)).ilog2() as usize).map(move |i| (16 * i + b) as u32)).collect() };
            if g == 0 { slots.extend((0..FREE).filter(|&i| guard()[i]).flat_map(|i| (2..5).map(move |b| (16 * i + b) as u32))); }
            let mut r = Rng::new((2000 + g) as u64); for i in (1..slots.len()).rev() { slots.swap(i, r.below(i + 1)); } let cols = slots.len() / Z; slots.truncate(cols * Z); Grid { codes: SIZES[g].iter().map(|n| Block::new(n + 2, cols, (3000 + g) as u64)).collect(), slots } }).collect();
        let values = (0..ALL).map(|i| Value { cells: cells(i), guard: guard()[i] }).collect(); Grids { grids, work: Work::new(), llr: vec![], values, tables: Tables::new() }
    }
    /// Bytes of the coded parts, the map's step of every value, and the details' coded bits -> the values by place.
    pub fn values(&self, data: [&[u8]; GRIDS], steps: &[u8], details: &[u8]) -> Vec<f32> {
        let mut o = vec![0usize; ALL]; let mut deep = vec![0usize; ALL];
        for (j, g) in self.grids.iter().enumerate() { let code = g.codes.iter().find(|c| c.bytes >= data[j].len() + 2).expect("a part is too long"); let mut by = data[j].to_vec(); by.resize(code.bytes - 2, 0); let k = crc(&by, j as u8).to_be_bytes(); by.extend_from_slice(&k);
            let mut bits = vec![0u8; code.n]; code.encode(&by, &mut bits); for (&s, &b) in g.slots.iter().zip(&bits) { let (i, k) = (s as usize / 16, s as usize % 16); if j == DEEP { deep[i] |= (b as usize) << k; } else { o[i] |= (b as usize) << (BITS - 1 - k); } } }
        o.iter().zip(steps).enumerate().map(|(i, (&g, &m))| if i < FREE { strong(ungray(g >> (BITS - 2))) } else { bit(details[i - FREE]) } + { let m = if guard()[i] { ungray(g >> 7 & 7) } else { m as usize }; let c = if second()[i] { cell(m, steps[ALL + i] as usize) } else { m }; let n = inner(cells(i)); on_top((c * n + ungray(g & (n - 1))) as f32 + within(ungray(deep[i]))) }).collect()
    }
    pub fn start(&self, details: &[u8]) -> Known { Known { got: 0, data: Default::default(), strong: (0..ALL).map(|i| if i < FREE { 0.0 } else { bit(details[i - FREE]) }).collect(), at: vec![0; ALL], part: vec![0; ALL], settled: false, lean: vec![], which: [None; GRIDS] } }
    /// Where a value's place is, when its strong level is known.
    fn off(&self, y: f32, known: &Known, i: usize) -> f32 { (y - known.strong[i]) * (1.0 / UNIT) + 0.5 * (STEPS * PLACES - 1) as f32 }
    /// One coded part: how sure each bit is, error correction, check.
    fn grid(&mut self, y: &[f32], v: &[f32], known: &mut Known) -> bool {
        let j = known.got; if j == DEEP { return self.deep(y, v, known); } let g = &self.grids[j]; let mut sure = [[0f32; BITS]; ALL];
        if j == 0 { for i in 0..FREE { let guard = self.values[i].guard; let w = self.tables.any(y[i], v[i], guard, &[0.0; NEAR]); let q: [f32; 4] = std::array::from_fn(|q| sum(eight(&w, q * STEPS))); let all = q.iter().sum();
            let mut one = [0f32; W]; one[0] = q[2] + q[3]; one[1] = q[1] + q[2]; if guard { let e: Eight = std::array::from_fn(|s| w[s] + w[STEPS + s] + w[2 * STEPS + s] + w[3 * STEPS + s]); one[2] = e[4] + e[5] + e[6] + e[7]; one[3] = e[2] + e[3] + e[4] + e[5]; one[4] = e[1] + e[2] + e[5] + e[6]; }
            sure[i][..5].copy_from_slice(&how(&one, all)[..5]); } }
        else { for i in 0..ALL { let x = &self.values[i]; let e = self.tables.near(self.off(y[i], known, i), v[i] * (1.0 / (UNIT * UNIT)) + 1.0 / 12.0, known.step(i), x.cells); let mut one = [[0f32; W]; FINE]; let mut all = [0f32; W];
            for k in (0..e.n).step_by(W) { let w = e.weights(k, &[0.0; W]); for j in 0..W { all[j] += w[j]; } for (b, one) in one.iter_mut().enumerate() { let bit = e.bit(b, k); for j in 0..W { one[j] += w[j] * bit[j]; } } }
            let l = how(&std::array::from_fn(|b| if b < FINE { sum(&one[b]) } else { 0.0 }), sum(&all)); for b in 0..FINE.min(BITS - e.shift - SPAN[1].0) { sure[i][SPAN[1].0 + b] = l[b]; } } }
        self.llr.clear(); self.llr.extend(g.slots.iter().map(|&s| sure[s as usize / 16][s as usize % 16])); let mut worth = [0f32; W];
        for x in self.llr.chunks_exact(W) { let a: Eight = std::array::from_fn(|j| x[j].abs()); let e = fast::exp(&a.map(|a| -a)); let l = fast::ln(&e.map(|e| 1.0 + e)); for j in 0..W { worth[j] += 1.0 - (l[j] + a[j] * e[j] / (1.0 + e[j])) * std::f32::consts::LOG2_E; } } let worth = sum(&worth);
        known.lean.clear(); if worth < 0.85 * 8.0 * g.codes[0].bytes as f32 { return false; }
        let which = known.which[j].unwrap_or_else(|| { let mut best = (f32::MIN, 0); for (k, c) in g.codes.iter().enumerate() { let a = c.agrees(&self.llr, &mut self.work); if a > best.0 { best = (a, k); } } if best.0 > CERTAIN { known.which[j] = Some(best.1); } best.1 });
        let c = &g.codes[which]; let share = worth / (8.0 * c.bytes as f32); if share < 0.85 { return false; }
        if !c.decode(&self.llr, &mut self.work, if share < 1.02 { 12 } else { 50 }) { known.lean.resize(ALL, [0.0; BITS]); for (k, &s) in g.slots.iter().enumerate() { let p = c.perm[k] as usize; known.lean[s as usize / 16][s as usize % 16] = self.work.sure(p).clamp(-12.0, 12.0); } return false; }
        let mut by = vec![0u8; c.bytes]; for i in 0..8 * c.bytes { by[i / 8] = by[i / 8] << 1 | (self.work.bit(i) as u8 ^ c.wh[i]); } let n = c.bytes - 2; if crc(&by[..n], j as u8).to_be_bytes() != by[n..] { return false; } by.truncate(by[..n].iter().rposition(|&b| b != 0).map_or(0, |i| i + 1)); known.data[j] = by;
        let mut o = vec![0usize; ALL]; for (k, &s) in g.slots.iter().enumerate() { o[s as usize / 16] |= (self.work.bit(c.perm[k] as usize) as usize) << (BITS - 1 - s as usize % 16); }
        if j == 0 { for i in 0..FREE { known.strong[i] = strong(ungray(o[i] >> (BITS - 2))); if guard()[i] { known.at[i] = (ungray(o[i] >> 7 & 7) * PLACES) as u16; } } }
        // the finest bits also settle which step it was: the same bits come only once in each
        else { for i in 0..ALL { let z = inner(cells(i)); let f = ungray(o[i] & (z - 1)); let (a, b) = { let n = cells(i); known.step(i).map_or((0, STEPS * n - 1), |s| (s * n, (s + 1) * n - 1)) }; let m = ((self.off(y[i], known, i) - f as f32) / z as f32).round().clamp(a as f32, b as f32) as usize; known.at[i] = (m * z + f) as u16; } }
        known.got += 1; true
    }
    /// Read as many coded parts as can be. Until the base is known and the values have been looked at with that, the finest bits are noise.
    pub fn read(&mut self, y: &[f32], v: &[f32], known: &mut Known) { while known.got < GRIDS { if known.got == 1 && !known.settled { return; } if !self.grid(y, v, known) { return; } } }
    /// The deep bits, once every place is known.
    fn deep(&mut self, y: &[f32], v: &[f32], known: &mut Known) -> bool {
        let g = &self.grids[DEEP]; let mut sure = [[0f32; 4]; ALL];
        for i in 0..ALL { let n = PARTS; let s = n as f32; let t = (self.off(y[i], known, i) - known.at[i] as f32 + 0.5) * s - 0.5; let h = 0.5 / (v[i] * (1.0 / (UNIT * UNIT)) * s * s).max(0.02);
            let close = t.clamp(0.0, s - 1.0).round(); let least = (t - close) * (t - close) * h; let (mut one, mut all) = ([0f32; W], 0f32);
            for k in (0..n).step_by(W) { let e = fast::exp(&std::array::from_fn(|j| { let d = t - (k + j) as f32; least - d * d * h })); for j in 0..W.min(n - k) { all += e[j]; let b = gray(k + j); for z in 0..4 { if b >> z & 1 == 1 { one[z] += e[j]; } } } }
            sure[i].copy_from_slice(&how(&one, all)[..4]); }
        self.llr.clear(); self.llr.extend(g.slots.iter().map(|&s| sure[s as usize / 16][s as usize % 16])); known.lean.clear();
        let worth: f32 = self.llr.iter().map(|x| { let a = x.abs(); let e = (-a).exp(); 1.0 - ((1.0 + e).ln() + a * e / (1.0 + e)) * std::f32::consts::LOG2_E }).sum();

        if worth < 8.0 * g.codes[0].bytes as f32 { return false; }
        let which = { let mut best = (f32::MIN, 0); for (k, c) in g.codes.iter().enumerate() { let a = c.agrees(&self.llr, &mut self.work); if a > best.0 { best = (a, k); } } best.1 }; let c = &g.codes[which];
        if !c.decode(&self.llr, &mut self.work, 50) { return false; }
        let mut by = vec![0u8; c.bytes]; for i in 0..8 * c.bytes { by[i / 8] = by[i / 8] << 1 | (self.work.bit(i) as u8 ^ c.wh[i]); } let n = c.bytes - 2; if crc(&by[..n], DEEP as u8).to_be_bytes() != by[n..] { return false; } by.truncate(by[..n].iter().rposition(|&b| b != 0).map_or(0, |i| i + 1)); known.data[DEEP] = by;
        let mut o = vec![0usize; ALL]; for (k, &s) in g.slots.iter().enumerate() { o[s as usize / 16] |= (self.work.bit(c.perm[k] as usize) as usize) << (s as usize % 16); } for (p, &o) in known.part.iter_mut().zip(&o) { *p = ungray(o) as u8; }
        known.got += 1; true
    }
    /// What is known of the map's numbers: every value's step, then every value's cell inside the step.
    pub fn steps(&self, y: &[f32], v: &[f32], known: &Known) -> Vec<Step> {
        let mut o = vec![[0f32; STEPS]; 2 * ALL]; let once: [f32; STEPS] = std::array::from_fn(|c| 1.0 / OFTEN[c]); let once_second: [f32; CELLS_IN] = std::array::from_fn(|c| 1.0 / OFTEN_SECOND[c]);
        for i in 0..ALL { let x = &self.values[i]; let n = x.cells; let z = inner(n); let d = self.off(y[i], known, i); let mut w = [0f32; STEPS * CELLS_IN];     // of every cell
            // All parts read: the place inside the cell is certain, the cell itself only as far as this value arrived. One in
            // a hole may be any of them, and then counts as nothing instead of as a guess.
            if known.got >= DEEP { let d = (d - (known.at[i] as usize % z) as f32) / z as f32; let h = 0.5 * (z * z) as f32 * UNIT * UNIT / v[i]; let (a, b) = known.step(i).map_or((0, STEPS * n), |s| (s * n, (s + 1) * n));
                let close = d.clamp(a as f32, (b - 1) as f32).round(); let least = (d - close) * (d - close) * h; let table = &self.tables.near[(n > 1) as usize][z.ilog2() as usize].often;
                for c in (a / W * W..b).step_by(W) { let e = fast::exp(&std::array::from_fn(|j| { let x = d - (c as f32 + COUNT[j]); least - x * x * h })); for j in 0..W { w[c + j] = e[j] * table[c + j]; } } w[..a].fill(0.0); w[b..].fill(0.0); }
            else { let e = self.tables.near(d, v[i] * (1.0 / (UNIT * UNIT)), known.step(i), n); for k in (0..e.n).step_by(W) { let q = e.weights(k, &[0.0; W]); for j in 0..W.min(e.n - k) { w[e.place(k + j) / z] += q[j]; } } }
            if n == 1 { for c in 0..STEPS { o[i][c] = w[c] * once[c]; } continue; }
            let mut second = [0f32; CELLS_IN]; for m in 0..STEPS { let q: [f32; CELLS_IN] = w[m * CELLS_IN..(m + 1) * CELLS_IN].try_into().unwrap(); o[i][m] = q.iter().sum::<f32>() * once[m]; for s in 0..CELLS_IN { second[s] += q[if m % 2 == 0 { s } else { CELLS_IN - 1 - s }]; } }
            for s in 0..CELLS_IN { o[ALL + i][s] = second[s] * once_second[s]; } }
        for o in o.iter_mut() { let most = o.iter().cloned().fold(1e-30, f32::max); for o in o.iter_mut() { *o /= most; } } o
    }
    /// The best guess of every value, and how much of its noise that leaves (squared; negative: the guess has
    /// followed the noise by so much).
    pub fn guess(&self, y: &[f32], v: &[f32], known: &Known) -> (Vec<f32>, Vec<f32>) {
        let (mut x, mut e) = (vec![0f32; ALL], vec![0f32; ALL]);
        for i in 0..ALL { let lean = known.lean.get(i); let one = &self.values[i];
            if known.got >= DEEP { let there = known.got > DEEP; x[i] = known.strong[i] + on_top(known.at[i] as f32 + if there { within(known.part[i] as usize) } else { 0.0 }); e[i] = if there { 0.0 } else { UNIT * UNIT / 12.0 }; continue; }
            let (mut a, mut b, mut c) = ([0f32; W], [0f32; W], [0f32; W]);
            if known.got == 0 && i < FREE { let mut less = [0f32; NEAR];
                // what the error correction leans to: it costs a level as much as its bits speak against it
                if let Some(q) = lean { let cost = |g: usize, from: usize, to: usize| -> f32 { (from..to).map(|b| if g >> (to - 1 - b) & 1 == 1 { q[b].max(0.0) } else { (-q[b]).max(0.0) }).sum() }; let step: Eight = if one.guard { std::array::from_fn(|s| cost(gray(s), 2, 5)) } else { [0.0; W] }; for k in 0..4 { let l = cost(gray(k), 0, 2); for s in 0..STEPS { less[k * STEPS + s] = l + step[s]; } } }
                let w = self.tables.any(y[i], v[i], one.guard, &less); for k in (0..NEAR).step_by(W) { for j in 0..W { let (w, z) = (w[k + j], self.tables.at[k + j]); a[j] += w; b[j] += w * z; c[j] += w * z * z; } }
                let a = sum(&a) + 1e-30; let m = sum(&b) / a; x[i] = m; e[i] = -((sum(&c) / a - m * m).max(0.0) + STEP * STEP / 12.0); continue; }
            let (c4, u) = (one.cells, UNIT); let places = PLACES as f32; let noise = v[i] * (1.0 / (UNIT * UNIT)); let d = self.off(y[i], known, i);
            // the step is plain to see, and what is on top of it is not looked at: a guess that does not follow the noise
            if known.got == 1 && !known.settled && v[i] < 0.088 * STEP * STEP { x[i] = known.strong[i] + on_top(known.step(i).map_or((d / places).floor().clamp(0.0, STEPS as f32 - 1.0), |s| s as f32) * places + 0.5 * (places - 1.0)); e[i] = STEP * STEP / 12.0; continue; }
            let n = self.tables.near(d, noise, known.step(i), c4); let s = (1u32 << n.shift) as f32; let lean = if known.got == 1 { lean } else { None };
            for k in (0..n.n).step_by(W) { let mut less = [0f32; W];
                if let Some(q) = lean { for b in 0..FINE - n.shift.min(FINE) { let q = q[SPAN[1].0 + b]; let bit = n.bit(b, k); let no = (-q).max(0.0); for j in 0..W { less[j] += no + bit[j] * q; } } }
                let w = n.weights(k, &less); for j in 0..W { let z = k as f32 + COUNT[j]; a[j] += w[j]; b[j] += w[j] * z; c[j] += w[j] * z * z; } }
            let a = sum(&a) + 1e-30; let m = sum(&b) / a; x[i] = known.strong[i] + on_top((n.from as f32 + m) * s + 0.5 * (s - 1.0)); e[i] = -u * u * (s * s * (sum(&c) / a - m * m).max(0.0) + (s * s - 1.0) / 12.0); }
        (x, e)
    }
}
/// A detail's strong level.
fn bit(b: u8) -> f32 { if b == 0 { LEVEL } else { -LEVEL } }
const LEVEL: f32 = 1.0;
