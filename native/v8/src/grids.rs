//! The packet's values. Every one says one bit of each coded part: the first part's bit is a large step up or down, the
//! second's a smaller one from there, and so on. A part is one long error-correcting code over all values, so it can
//! be read as soon as the noise is well below its step, whatever tone the noise sits on; what is finer is a little noise
//! to it. The first parts are the bytes that matter most (pictures.rs). In the details' places the coarsest parts give way to
//! one of two strong levels, which say a bit of the details.
use crate::block::{Block, Rng, Work, Z};
use crate::fast::{self, sum, Eight, W};
use crate::format::*;
use crate::layout::{Layout, ALL, FREE};

/// Rounds without progress after which error correction waits for the next look at the sound.
const STUCK: usize = 12;
/// What everything finer than a part looks like while it is not known (squared).
const fn finer(j: usize) -> f32 { below(j + 1) }
/// Do the parts after j halve from one to the next? Then all of them together are spread evenly over twice the next one's step.
const HALVES: [bool; GRIDS] = { let mut h = [true; GRIDS]; let mut j = GRIDS - 1; while j > 1 { j -= 1; h[j - 1] = h[j] && APART[j + 1] > 0.499 * APART[j] && APART[j + 1] < 0.501 * APART[j]; } h };
/// With more noise than this (squared) a part is out of reach: its step would have to tell more than it can.
pub const REACH: [f32; GRIDS] = { let mut r = [1e9; GRIDS]; let mut j = 1; while j < GRIDS { let full = 8.0 * (STRETCH[j] + 2) as f32 / ALL as f32; let w = APART[j] * APART[j];
    // 2^(1.7 full) by its series
    let x = 1.178 * full; let up = x * (1.0 + x / 2.0 * (1.0 + x / 3.0 * (1.0 + x / 4.0 * (1.0 + x / 5.0)))); let most = w / 4.0 / up - finer(j); r[j] = if most > 0.2 * w { most } else { 0.2 * w }; j += 1; } r };
/// Values in the lower tones whose bit of a fine part says once more a bit of the first part that sits in the upper ones.
/// Where the upper tones are missing, the rest is often clear enough to read it. Where all is noisy it says nothing and
/// changes nothing, but then nobody could have read that fine part either.
const GUARDS: usize = 500 * ALL / 2262;
/// in tones below this one (10.5 kHz)
const LOW: usize = 54;
/// of so many bits in the highest tones, some are said again
const REPEAT: usize = 900 * ALL / 2262;
/// the part they are taken from
const GUARDED: usize = 5;
fn guard() -> &'static [bool] {
    static G: std::sync::OnceLock<Vec<bool>> = std::sync::OnceLock::new();
    G.get_or_init(|| { let l = Layout::new(&Format::new()); let mut p: Vec<usize> = (0..FREE).filter(|&i| (l.places[i] / 2) as usize % NB < LOW).collect(); let mut r = Rng::new(5000); for i in (1..p.len()).rev() { p.swap(i, r.below(i + 1)); } let mut o = vec![false; ALL]; for &i in &p[..GUARDS] { o[i] = true; } o })
}
/// Does part j have a bit in value i?
fn has(j: usize, i: usize) -> bool { if j < UNDER { i < FREE } else { j != GUARDED || !guard()[i] } }

/// `slots`: the value every coded bit belongs to. `again`: coded bits, and the guards that repeat them.
struct Part {
    #[cfg(feature = "placement-study")]
    split: Option<crate::placement::Split>,
    code: Block, slots: Vec<u16>, again: Vec<(u16, u16)> }
pub struct Grids { parts: Vec<Part>, work: Work, llr: Vec<f32>, all_out: bool }
/// What is known of a packet's values: parts read, their bytes, and the middle of what each value can still be.
/// `lean`: how sure the error correction is of the next part's bits where it could not finish. Worth a better look.
pub struct Known { pub got: usize, pub data: Vec<u8>, pub settled: bool, mid: Vec<f32>, lean: Vec<f32>, guards: Vec<(u16, bool)> }

pub(crate) fn crc(b: &[u8], tag: u8) -> u16 { let mut c: u16 = 0x1d0f; for &x in b.iter().chain(std::iter::once(&tag)) { c ^= (x as u16) << 8; for _ in 0..8 { c = if c & 0x8000 != 0 { (c << 1) ^ 0x1021 } else { c << 1 }; } } c }
fn half(j: usize, bit: bool) -> f32 { if bit { 0.5 * APART[j] } else { -0.5 * APART[j] } }
/// How likely it is to hear a value `d` from the middle of a step `w` wide, with noise 1.702 / `q` (its root): what is finer
/// is spread evenly over the step, it does not thin out to its edges. (The logistic curve for the sum of a normal one.)
#[inline(always)]
fn inside(d: &Eight, q: &Eight, w: f32) -> Eight {
    let up = |s: f32| { let e = fast::exp(&std::array::from_fn(|k| (-(s * w - d[k].abs()) * q[k]).clamp(-60.0, 60.0))); e.map(|e| 1.0 / (1.0 + e)) };
    let (a, b) = (up(0.5), up(-0.5)); std::array::from_fn(|k| (a[k] - b[k]).max(1e-26))
}
/// The same from the middle of one half of part j, whatever the finer parts say.
#[inline(always)]
fn rest(j: usize, d: &Eight, q: &Eight) -> Eight {
    let n = APART[j + 1]; if HALVES[j] { return inside(d, q, 2.0 * n); }
    // the next one's halves each for themselves, and what is finer still as an even spread of its size
    let wide = if j + 2 < GRIDS { if HALVES[j + 1] { 2.0 * APART[j + 2] } else { EVEN[j + 1] } } else { 1e-6 };
    let (a, b) = (inside(&d.map(|d| d + 0.5 * n), q, wide), inside(&d.map(|d| d - 0.5 * n), q, wide)); std::array::from_fn(|k| a[k] + b[k])
}
/// An even spread as wide as this has the size of all that is finer than part j: the root of 12 times its square (by Newton's rule).
const EVEN: [f32; GRIDS] = { let mut e = [0.0; GRIDS]; let mut j = 0; while j < GRIDS { let s = 12.0 * finer(j); let mut x = 1.0; let mut i = 0; while i < 60 && s > 0.0 { x = 0.5 * (x + s / x); i += 1; } e[j] = if s > 0.0 { x } else { 0.0 }; j += 1; } e };
/// How sure bits are: positive for 0. `no`, `yes`: weights of 0 and 1
#[inline(always)]
fn how(no: &Eight, yes: &Eight) -> Eight { fast::ln(&std::array::from_fn(|k| (no[k] + 1e-12) / (yes[k] + 1e-12))).map(|x| x.clamp(-25.0, 25.0)) }

impl Grids {
    pub fn new() -> Grids {
        Grids { all_out: false, work: Work::new(), llr: vec![], parts: (0..GRIDS).map(|j| {
            let mut slots: Vec<u16> = (0..ALL).filter(|&i| has(j, i)).map(|i| i as u16).collect();
            let mut r = Rng::new((2000 + j) as u64); for i in (1..slots.len()).rev() { slots.swap(i, r.below(i + 1)); } let cols = slots.len() / Z; slots.truncate(cols * Z);
            let code = Block::new(STRETCH[j] + 2, cols, (3000 + j) as u64);
            #[cfg(feature = "placement-study")]
            if j < 6 {
                crate::placement::arrange(crate::placement::MODE, &code, &mut slots, &Layout::new(&Format::new()), 9000 + j as u64);
            }
            // the highest tones first
            let again = if j > 0 { vec![] } else { let l = Layout::new(&Format::new()); let mut high: Vec<u16> = (0..slots.len() as u16).collect(); high.sort_by_key(|&k| std::cmp::Reverse((l.places[slots[k as usize] as usize] / 2) as usize % NB)); high.truncate(REPEAT); for i in (1..high.len()).rev() { high.swap(i, r.below(i + 1)); } high.into_iter().zip((0..ALL).filter(|&i| guard()[i]).map(|i| i as u16)).collect() };
            Part {
                #[cfg(feature = "placement-study")]
                split: crate::placement::Split::new(crate::placement::MODE, j, cols),
                code, slots, again } }).collect() }
    }
    /// The picture's bytes and the details' coded bits -> the values by place.
    pub fn values(&self, data: &[u8], details: &[u8]) -> Vec<f32> {
        // bits past the last whole column are sent as 0
        let mut o: Vec<f32> = (0..ALL).map(|i| if i < FREE { 0.0 } else { strong(details[i - FREE]) } + (0..GRIDS).filter(|&j| i < FREE || j >= UNDER).map(|j| half(j, false)).sum::<f32>()).collect(); let mut left = data;
        for (j, p) in self.parts.iter().enumerate() { let (a, b) = left.split_at(STRETCH[j]); left = b; let mut by = a.to_vec(); by.extend_from_slice(&crc(a, j as u8).to_be_bytes());
            let mut bits = vec![0u8; p.code.n];
            {
                #[cfg(feature = "placement-study")]
                if let Some(split) = &p.split { split.encode(a, j, &mut bits); }
                else { p.code.encode(&by, &mut bits); }
                #[cfg(not(feature = "placement-study"))]
                p.code.encode(&by, &mut bits);
            }
            for (&s, &x) in p.slots.iter().zip(&bits) { if x == 1 { o[s as usize] += APART[j]; } } for &(k, i) in &p.again { if bits[k as usize] == 1 { o[i as usize] += APART[GUARDED]; } } }
        o
    }
    pub fn start(&self, details: &[u8]) -> Known { Known { got: 0, data: vec![], settled: false, mid: (0..ALL).map(|i| if i < FREE { 0.0 } else { strong(details[i - FREE]) }).collect(), lean: vec![], guards: vec![] } }
    /// The next part: how sure each bit is, error correction, check.
    fn part(&mut self, y: &[f32], v: &[f32], known: &mut Known) -> bool {
        const ROOM: usize = ALL.next_multiple_of(W); let j = known.got; let p = &self.parts[j]; let (mut sure, mut also) = ([0f32; ROOM], [0f32; ROOM]); let w = APART[j];
        // Only the repeated bits need the expensive sum over all coarser bits.
        // Pack their places together so every lane contributes, except in the tail.
        for group in p.again.chunks(W) {
            let place = |k: usize| group[k.min(group.len() - 1)].1 as usize;
            let d: Eight = std::array::from_fn(|k| y[place(k)] - known.mid[place(k)]);
            let q: Eight = std::array::from_fn(|k| 1.702 / v[place(k)].max(1e-9).sqrt());
            let (mut no, mut yes) = ([0f32; W], [0f32; W]);
            for n in 0..1usize << GUARDED {
                let mut o = 0.0;
                for j in 0..GUARDED { o += half(j, n >> j & 1 != 0); }
                for bit in [false, true] {
                    let x = rest(GUARDED, &d.map(|d| d - o - half(GUARDED, bit)), &q);
                    let to = if bit { &mut yes } else { &mut no };
                    for k in 0..W { to[k] += x[k]; }
                }
            }
            let weights = how(&std::array::from_fn(|k| no[k] + ASTRAY * (no[k] + yes[k])),
                              &std::array::from_fn(|k| yes[k] + ASTRAY * (no[k] + yes[k])));
            for (&(_, i), weight) in group.iter().zip(weights) { also[i as usize] = weight; }
        }
        for at in (0..ALL).step_by(W) { let get = |x: &[f32], or: f32| -> Eight { std::array::from_fn(|k| x.get(at + k).copied().unwrap_or(or)) };
            let (y, v, mid) = (get(y, 0.0), get(v, 1.0), get(&known.mid, 0.0)); let d: Eight = std::array::from_fn(|k| y[k] - mid[k]);
            let s: Eight = if j + 1 < GRIDS { let q = v.map(|v| 1.702 / v.max(1e-9).sqrt()); let (no, yes) = (rest(j, &d.map(|d| d + 0.5 * w), &q), rest(j, &d.map(|d| d - 0.5 * w), &q)); if HALVES[j] { how(&no, &yes) } else { let l = rest(j, &[0.5 * APART[j + 1]; W], &q).map(|x| x * ASTRAY); how(&std::array::from_fn(|k| no[k] + l[k]), &std::array::from_fn(|k| yes[k] + l[k])) } } else { std::array::from_fn(|k| (-d[k] * w / v[k]).clamp(-25.0, 25.0)) };
            sure[at..at + W].copy_from_slice(&s); }
        self.llr.clear(); self.llr.extend(p.slots.iter().map(|&s| sure[s as usize])); for &(k, i) in &p.again { let x = &mut self.llr[k as usize]; *x = (*x + also[i as usize]).clamp(-25.0, 25.0); } let mut worth = [0f32; W];
        #[cfg(feature = "placement-study")]
        if let Some(split) = &p.split {
            let mut data = Vec::new();
            let mut bits = Vec::new();
            let full = split.decode(&self.llr, j, &mut self.work, self.all_out, &mut data, &mut bits);
            // Keep the longest verified prefix across channel estimates.
            let start: usize = STRETCH[..j].iter().sum();
            if start + data.len() > known.data.len() {
                known.data.truncate(start);
                known.data.extend_from_slice(&data);
            }
            known.lean.clear();
            if !full {
                known.lean.resize(ALL, 0.0);
                for (&slot, bit) in p.slots.iter().zip(bits) {
                    known.lean[slot as usize] = if bit { -12.0 } else { 12.0 };
                }
                return false;
            }
            for i in 0..ALL { if has(j, i) { known.mid[i] += half(j, false); } }
            for (&slot, bit) in p.slots.iter().zip(bits) {
                if bit { known.mid[slot as usize] += w; }
            }
            return Self::advance(known);
        }
        for x in self.llr.chunks_exact(W) { let a: Eight = std::array::from_fn(|j| x[j].abs()); let e = fast::exp(&a.map(|a| -a)); let l = fast::ln(&e.map(|e| 1.0 + e)); for j in 0..W { worth[j] += 1.0 - (l[j] + a[j] * e[j] / (1.0 + e[j])) * std::f32::consts::LOG2_E; } }
        let share = sum(&worth) / (8.0 * p.code.bytes as f32); known.lean.clear(); if share < 0.85 { return false; }
        // Spend extra rounds on a marginal part only once the channel estimate is final.
        let rounds = if self.all_out { 80 } else if share < 1.02 { 12 } else { 50 };
        let patience = if self.all_out { usize::MAX } else { STUCK };
        if !p.code.decode(&self.llr, &mut self.work, rounds, patience) { known.lean.resize(ALL, 0.0); for (k, &s) in p.slots.iter().enumerate() { known.lean[s as usize] = self.work.sure(p.code.perm[k] as usize).clamp(-12.0, 12.0); } return false; }
        let mut by = vec![0u8; p.code.bytes]; for i in 0..8 * by.len() { by[i / 8] = by[i / 8] << 1 | (self.work.bit(i) as u8 ^ p.code.wh[i]); } let (a, b) = by.split_at(STRETCH[j]); if crc(a, j as u8).to_be_bytes() != b { return false; }
        known.data.extend_from_slice(a); for i in 0..ALL { if has(j, i) { known.mid[i] += half(j, false); } }
        for (k, &s) in p.slots.iter().enumerate() { if self.work.bit(p.code.perm[k] as usize) { known.mid[s as usize] += w; } } for &(k, i) in &p.again { known.guards.push((i, self.work.bit(p.code.perm[k as usize] as usize))); }
        Self::advance(known)
    }

    fn advance(known: &mut Known) -> bool {
        known.got += 1;
        if known.got == GUARDED {
            for i in 0..ALL { if guard()[i] { known.mid[i] += half(GUARDED, false); } }
            for &(i, bit) in &known.guards {
                if bit { known.mid[i as usize] += APART[GUARDED]; }
            }
        }
        true
    }
    /// Read as many parts as possible. Only an unfinished correction leaves
    /// soft bits in lean and could benefit from more rounds on the same input.
    pub fn read(&mut self, y: &[f32], v: &[f32], known: &mut Known) -> bool {
        while known.got < GRIDS {
            if !self.part(y, v, known) { return !known.lean.is_empty(); }
        }
        false
    }
    /// The same with all the error correction can do: for the last look, when no better one follows.
    pub fn last(&mut self, y: &[f32], v: &[f32], known: &mut Known) -> bool { let had = known.got; self.all_out = true; self.read(y, v, known); self.all_out = false; known.got > had }
    /// The best guess of every value, and how much of its noise that leaves (squared; negative: the guess has
    /// followed the noise by so much).
    pub fn guess(&self, y: &[f32], v: &[f32], known: &Known) -> (Vec<f32>, Vec<f32>) {
        let (mut x, mut e) = (known.mid.clone(), vec![0f32; ALL]);
        for i in 0..ALL { let lean = known.lean.get(i).copied().unwrap_or(0.0); let (y, v) = (y[i], v[i]);
            // nothing known: the first two bits together, and what the error correction leans to
            if known.got == 0 && i < FREE { let h = 0.5 / (v + finer(1)); let at = |k: usize| half(0, k & 2 != 0) + half(1, k & 1 != 0); let c: Eight = std::array::from_fn(|k| { let d = y - at(k & 3); d * d * h + if k & 2 == 0 { (-lean).max(0.0) } else { lean.max(0.0) } }); let least = c[0].min(c[1]).min(c[2].min(c[3]));
                let w = fast::exp(&c.map(|c| least - c)); let (mut a, mut b, mut c) = (1e-30f32, 0f32, 0f32); for k in 0..4 { let z = at(k); a += w[k]; b += w[k] * z; c += w[k] * z * z; } let m = b / a; (x[i], e[i]) = all(y, v, m, (c / a - m * m).max(0.0), finer(1)); continue; }
            let from = if i >= FREE { known.got.max(UNDER) } else if known.got == GUARDED && guard()[i] { GUARDED + 1 } else { known.got };
            // on a nearly clean line only what is certain counts: the pilots do the rest
            if known.got >= CLEAR { e[i] = finer(from - 1); continue; }
            for j in from..GRIDS { let w = APART[j]; let d = y - x[i];
                if HALVES[j] && APART[j + 1..].first().map_or(true, |&n| n < 0.501 * w) && v < 0.05 * w * w { x[i] += half(j, d > 0.0); e[i] = finer(j); if !known.settled { break; } continue; }      // plain to see
                let m = 0.5 * w * (0.5 * (d * w / (v + finer(j)) - if j == known.got { lean } else { 0.0 })).tanh(); (x[i], e[i]) = all(y, v, x[i] + m, 0.25 * w * w - m * m, finer(j)); break; } }
        (x, e)
    }
}
/// The guess `m` of a value's step leaves `open`; what is finer (`f`, squared) goes by the rest of the value.
/// -> the guess of all of it, and what is left open, negative: it was made from the value.
fn all(y: f32, v: f32, m: f32, open: f32, f: f32) -> (f32, f32) { let k = v / (v + f); (y + (m - y) * k, -(open * k * k + f * k)) }
/// A detail's level.
fn strong(b: u8) -> f32 { if b == 0 { 1.0 } else { -1.0 } }
/// The finer parts are taken for an even spread, which they are not quite: a few values in a thousand lie outside it. Without
/// room for those, a clean line makes them certain of the wrong bit.
const ASTRAY: f32 = 0.001;
