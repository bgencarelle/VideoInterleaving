//! The map: which number says what about the picture.
//!
//! Both ends have the base picture. Enlarged to the map's size and cut into squares of 8 x 8 (a cosine transform), it
//! tells them, square by square, how much each number that is still missing usually matters: more where the base is
//! busy, more for the coarse ones. The packet's values carry the most important ones, one each, as one of eight steps.
//! So every value has its place in the picture before anything of it arrives, and one that is lost costs only itself.
use crate::av1::Planes;
use crate::block::Rng;
use crate::grids::{guard, second};
use crate::layout::{exposed, tones, ALL};

pub const STEPS: usize = 8;
const CLASSES: usize = 8;
pub const KINDS: usize = 3 * CLASSES * 64;
/// Edges of the steps, in typical sizes of a number; and for each step its numbers' mean, their variance, and how often
/// it comes. Numbers of a kind spread like e^(-|x| sqrt 2).
const EDGES: [f32; STEPS - 1] = [-2.1, -1.2, -0.5, 0.0, 0.5, 1.2, 2.1];
const MEAN: [f32; STEPS] = [-2.80711, -1.55702, -0.79317, -0.22078, 0.22078, 0.79317, 1.55702, 2.80711];
const WITHIN: [f32; STEPS] = [0.5, 0.0602, 0.0376, 0.0202, 0.0202, 0.0376, 0.0602, 0.5];
pub const OFTEN: [f32; STEPS] = [0.02566, 0.06596, 0.15492, 0.25346, 0.25346, 0.15492, 0.06596, 0.02566];
/// The same for a value's second number, which has four steps: the cells inside a step of the first. Every other step
/// has them in the opposite order, so a second number that slips over the edge of a step is still right.
pub const CELLS_IN: usize = 4;
const EDGES_SECOND: [f32; CELLS_IN - 1] = [-1.127, 0.0, 1.127];
const MEAN_SECOND: [f32; STEPS] = [-1.834, -0.42, 0.42, 1.834, 0.0, 0.0, 0.0, 0.0];
const WITHIN_SECOND: [f32; STEPS] = [0.5, 0.0936, 0.0936, 0.5, 0.0, 0.0, 0.0, 0.0];
pub const OFTEN_SECOND: [f32; STEPS] = [0.1016, 0.3984, 0.3984, 0.1016, 0.0, 0.0, 0.0, 0.0];
pub fn cell(step: usize, second: usize) -> usize { CELLS_IN * step + if step % 2 == 0 { second } else { CELLS_IN - 1 - second } }
pub fn uncell(c: usize) -> (usize, usize) { let (m, s) = (c / CELLS_IN, c % CELLS_IN); (m, if m % 2 == 0 { s } else { CELLS_IN - 1 - s }) }
/// What is known of a value's step: how likely what arrived is for each, the best one 1.
pub type Step = [f32; STEPS];
/// How busy a square of the base is: its variance x 64 x 64, brightness at 10 bits and half range. Whole numbers, so
/// both ends get the same class.
const BUSY: [i64; CLASSES - 1] = [2_044, 14_950, 64_313, 227_950, 737_770, 2_277_530, 6_850_600];
/// For every plan: the kinds of number (plane, class, place in the square), most important first,
/// and their typical size. Made by learn_detail.py.
static TABLE: &[u8] = include_bytes!("detail.bin");
fn table(plan: usize) -> &'static [(u16, f32)] {
    static T: std::sync::OnceLock<Vec<(u16, f32)>> = std::sync::OnceLock::new();
    &T.get_or_init(|| TABLE.chunks_exact(6).map(|b| (u16::from_le_bytes([b[0], b[1]]), f32::from_le_bytes([b[2], b[3], b[4], b[5]]))).collect())[plan * KINDS..(plan + 1) * KINDS]
}
/// The n-th most important number -> its value; ALL more for a value's second number. The most important ones are in the
/// middle of the band, the others below and above it; inside each part they are scattered, so that no hole hits one kind most.
fn places() -> &'static [u16] {
    static P: std::sync::OnceLock<Vec<u16>> = std::sync::OnceLock::new();
    P.get_or_init(|| { let mut p: Vec<u16> = (0..ALL as u16).filter(|&i| !guard()[i as usize]).collect(); let mut r = Rng::new(4000); for i in (1..p.len()).rev() { p.swap(i, r.below(i + 1)); } p.sort_by_key(|&i| exposed(tones()[i as usize]));
        let mut q: Vec<u16> = (0..ALL as u16).filter(|&i| second()[i as usize]).collect(); let mut r = Rng::new(4001); for i in (1..q.len()).rev() { q.swap(i, r.below(i + 1)); } q.sort_by_key(|&i| exposed(tones()[i as usize])); p.extend(q.iter().map(|i| i + ALL as u16)); p })
}
fn waves() -> &'static [[f32; 8]; 8] {
    static W: std::sync::OnceLock<[[f32; 8]; 8]> = std::sync::OnceLock::new();
    W.get_or_init(|| std::array::from_fn(|u| std::array::from_fn(|x| ((if u == 0 { 0.125f64 } else { 0.25 }).sqrt() * ((2 * x + 1) as f64 * u as f64 * std::f64::consts::PI / 16.0).cos()) as f32)))
}
fn forward(a: &[f32; 64]) -> [f32; 64] { let w = waves(); let mut t = [0f32; 64]; let mut o = [0f32; 64];
    for y in 0..8 { for u in 0..8 { let mut s = 0f32; for x in 0..8 { s += w[u][x] * a[8 * y + x]; } t[8 * y + u] = s; } }
    for v in 0..8 { for y in 0..8 { let q = w[v][y]; for u in 0..8 { o[8 * v + u] += q * t[8 * y + u]; } } } o }
fn back(a: &[f32; 64]) -> [f32; 64] { let w = waves(); let mut t = [0f32; 64]; let mut o = [0f32; 64];
    for y in 0..8 { for v in 0..8 { let q = w[v][y]; for u in 0..8 { t[8 * y + u] += q * a[8 * v + u]; } } }
    for y in 0..8 { for u in 0..8 { let q = t[8 * y + u]; for x in 0..8 { o[8 * y + x] += q * w[u][x]; } } } o }

/// How busy every square of the brightness is.
fn busy_squares(base: &Planes) -> Vec<u8> {
    let (h, w) = (base.h / 8, base.w / 8); let p = base.plane(0); let mut o = Vec::with_capacity(h * w * 3 / 2);
    for y in 0..h { for x in 0..w { let (mut s, mut q) = (0i64, 0i64); for r in 0..8 { let i = (8 * y + r) * base.w + 8 * x; for &v in &p[i..i + 8] { s += v as i64; q += v as i64 * v as i64; } }
        let e = 64 * q - s * s; o.push(BUSY.iter().filter(|&&b| e >= b).count() as u8); } } o
}
/// Class of every square, the three planes one after the other. Colour goes by the busiest of its four squares of brightness.
fn classes(base: &Planes) -> Vec<u8> {
    let (h, w) = (base.h / 8, base.w / 8); let mut o = busy_squares(base);
    let c: Vec<u8> = (0..h * w / 4).map(|i| { let (y, x) = (2 * (i / (w / 2)), 2 * (i % (w / 2))); [0, 1, w, w + 1].iter().map(|d| o[y * w + x + d]).max().unwrap() }).collect();
    o.extend_from_slice(&c); o.extend_from_slice(&c); o
}
/// For every value: which number it carries, and that number's typical size. A number is 64 x its square + its place there.
struct Place { number: u32, size: f32 }
pub struct Map(Vec<Option<Place>>);
impl Map {
    /// `base`: enlarged to the map's size
    pub fn new(base: &Planes, plan: usize) -> Map {
        let k = classes(base); let n = base.h * base.w / 64; let mut of: Vec<Vec<u32>> = vec![vec![]; 3 * CLASSES];
        for (i, &c) in k.iter().enumerate() { of[(if i < n { 0 } else if i < n + n / 4 { 1 } else { 2 }) * CLASSES + c as usize].push(i as u32); }
        let mut m = Map((0..2 * ALL).map(|_| None).collect()); let mut free = places().iter();
        for &(kind, size) in table(plan) { let kind = kind as usize; for &q in &of[kind / 64] { let Some(&p) = free.next() else { return m }; m.0[p as usize] = Some(Place { number: 64 * q + (kind % 64) as u32, size }); } }
        m
    }
}
/// The last touches: on a clean line there is room below the finest bits, and what is there needs no code. Every value
/// has one more number, of what the finished picture still lacks in brightness, just as it is and not in steps. Which
/// ones, both ends tell from the finished picture, as for the map. Values that carry only one number of the map first.
pub struct Touches(Vec<Option<Place>>);
pub const KINDS_TOUCH: usize = CLASSES * 64;
const MOST: f32 = 2.5;
fn touch_table(plan: usize) -> &'static [(u16, f32)] {
    static T: std::sync::OnceLock<Vec<(u16, f32)>> = std::sync::OnceLock::new(); const FROM: usize = crate::format::PLANS.len() * KINDS * 6;
    &T.get_or_init(|| TABLE[FROM..].chunks_exact(6).map(|b| (u16::from_le_bytes([b[0], b[1]]), f32::from_le_bytes([b[2], b[3], b[4], b[5]]))).collect())[plan * KINDS_TOUCH..(plan + 1) * KINDS_TOUCH]
}
fn touch_places() -> &'static [u16] {
    static P: std::sync::OnceLock<Vec<u16>> = std::sync::OnceLock::new();
    P.get_or_init(|| { let mut p: Vec<u16> = (0..ALL as u16).collect(); let mut r = Rng::new(4002); for i in (1..p.len()).rev() { p.swap(i, r.below(i + 1)); } p.sort_by_key(|&i| second()[i as usize]); p })
}
impl Touches {
    pub fn new(done: &Planes, plan: usize) -> Touches {
        let mut of: Vec<Vec<u32>> = vec![vec![]; CLASSES]; for (i, &c) in busy_squares(done).iter().enumerate() { of[c as usize].push(i as u32); }
        let mut m = Touches((0..ALL).map(|_| None).collect()); let mut free = touch_places().iter();
        for &(kind, size) in touch_table(plan) { let kind = kind as usize; for &q in &of[kind / 64] { let Some(&p) = free.next() else { return m }; m.0[p as usize] = Some(Place { number: 64 * q + (kind % 64) as u32, size }); } } m
    }
    pub fn take(&self, src: &Planes, done: &Planes) -> Vec<f32> { let d = lacking(src, done); self.0.iter().map(|p| p.as_ref().map_or(0.0, |p| (d[p.number as usize] / p.size).clamp(-MOST, MOST))).collect() }
    pub fn put(&self, done: &mut Planes, x: &[f32]) {
        let (h, w) = (done.h, done.w); let n = h * w; let mut d = vec![0f32; n]; for (p, &x) in self.0.iter().zip(x) { if let Some(p) = p { d[p.number as usize] = p.size * x.clamp(-MOST, MOST); } }
        let mut o = vec![0f32; n]; for i in 0..n / 64 { let s = (i / (w / 8)) * 8 * w + i % (w / 8) * 8; let a = back(d[64 * i..64 * i + 64].try_into().unwrap()); for y in 0..8 { o[s + y * w..s + y * w + 8].copy_from_slice(&a[8 * y..8 * y + 8]); } }
        overlap_plane(&mut o, h, w, true); for (p, o) in done.data[..n].iter_mut().zip(&o) { *p = (*p as f32 + o + 0.5).clamp(0.0, 1023.0) as u16; }
    }
}
fn lacking(src: &Planes, done: &Planes) -> Vec<f32> {
    let (h, w) = (src.h, src.w); let n = h * w; let mut d: Vec<f32> = src.data[..n].iter().zip(&done.data[..n]).map(|(&a, &b)| a as f32 - b as f32).collect(); overlap_plane(&mut d, h, w, false); let mut o = Vec::with_capacity(n);
    for i in 0..n / 64 { let s = (i / (w / 8)) * 8 * w + i % (w / 8) * 8; let mut a = [0f32; 64]; for y in 0..8 { a[8 * y..8 * y + 8].copy_from_slice(&d[s + y * w..s + y * w + 8]); } o.extend_from_slice(&forward(&a)); } o
}
/// For learn_detail.py, as `count`.
pub fn count_touches(src: &Planes, done: &Planes, sums: &mut [f64], n: &mut [f64]) { let d = lacking(src, done); for (i, &c) in busy_squares(done).iter().enumerate() { let k = 64 * c as usize; for j in 0..64 { sums[k + j] += (d[64 * i + j] as f64).powi(2); n[k + j] += 1.0; } } }
fn square(a: &Planes, i: usize) -> (usize, usize) {     // square -> (its first pixel, pixels in a row of its plane)
    let n = a.h * a.w; let (start, w, i) = if i < n / 64 { (0, a.w, i) } else { let i = i - n / 64; let m = n / 256; (n + (i / m) * (n / 4), a.w / 2, i % m) };
    (start + (i / (w / 8)) * 8 * w + i % (w / 8) * 8, w)
}
/// Eight pixels across the edge between two squares are mixed before the transform, and unmixed after it, so the
/// squares overlap: a number that is noisy or lost shows as a soft ripple and never as the edge of a square. Turns and
/// mirrors only: nothing is added or lost by it.
fn mix() -> &'static [[f32; 8]; 8] {
    static M: std::sync::OnceLock<[[f32; 8]; 8]> = std::sync::OnceLock::new();
    M.get_or_init(|| { let pi = std::f64::consts::PI; let c2 = |k: usize, n: usize| (if k == 0 { 0.25f64 } else { 0.5 }).sqrt() * ((2 * n + 1) as f64 * k as f64 * pi / 8.0).cos(); let c4 = |k: usize, n: usize| 0.5f64.sqrt() * ((2 * n + 1) as f64 * (2 * k + 1) as f64 * pi / 16.0).cos();
        let turn = |i: usize, j: usize| (0..4).map(|k| c2(k, 3 - i) * c4(k, 3 - j)).sum::<f64>(); let fold = |i: usize, j: usize| -> f64 { (if i < 4 { (j == i) as i32 + (j == 7 - i) as i32 } else { (j == 7 - i) as i32 - (j == i) as i32 }) as f64 * 0.5f64.sqrt() };
        let inner = |i: usize, j: usize| if i < 4 || j < 4 { (i == j) as i32 as f64 } else { turn(i - 4, j - 4) };
        std::array::from_fn(|i| std::array::from_fn(|j| (0..8).flat_map(|a| (0..8).map(move |b| (a, b))).map(|(a, b)| fold(i, a) * inner(a, b) * fold(b, j)).sum::<f64>() as f32)) })
}
/// All planes, over all edges. `undo`: the other way.
fn overlap(d: &mut [f32], h: usize, w: usize, undo: bool) { let n = h * w; for (from, h, w) in [(0, h, w), (n, h / 2, w / 2), (n + n / 4, h / 2, w / 2)] { overlap_plane(&mut d[from..from + h * w], h, w, undo); } }
fn overlap_plane(p: &mut [f32], h: usize, w: usize, undo: bool) {
    let m = mix(); let at = |i: usize, j: usize| if undo { m[j][i] } else { m[i][j] }; let q: [[f32; 8]; 8] = std::array::from_fn(|i| std::array::from_fn(|j| at(i, j)));
        let across = |p: &mut [f32]| for row in p.chunks_exact_mut(w) { for g in row[4..w - 4].chunks_exact_mut(8) { let mut o = [0f32; 8]; for i in 0..8 { for j in 0..8 { o[i] += q[i][j] * g[j]; } } g.copy_from_slice(&o); } };
        let mut t = vec![0f32; 8 * w]; let mut down = |p: &mut [f32]| for rows in p[4 * w..(h - 4) * w].chunks_exact_mut(8 * w) { t.fill(0.0); for i in 0..8 { for j in 0..8 { let k = q[i][j]; for (o, x) in t[i * w..(i + 1) * w].iter_mut().zip(&rows[j * w..(j + 1) * w]) { *o += k * x; } } } rows.copy_from_slice(&t); };
        if undo { down(p); across(p); } else { across(p); down(p); }
}
/// Every number of what the base is missing.
fn missing(src: &Planes, base: &Planes) -> Vec<f32> {
    let n = src.data.len() / 64; let mut o = Vec::with_capacity(64 * n); let mut d: Vec<f32> = src.data.iter().zip(&base.data).map(|(&a, &b)| a as f32 - b as f32).collect(); overlap(&mut d, src.h, src.w, false);
    for i in 0..n { let (s, w) = square(src, i); let mut a = [0f32; 64]; for y in 0..8 { a[8 * y..8 * y + 8].copy_from_slice(&d[s + y * w..s + y * w + 8]); } o.extend_from_slice(&forward(&a)); } o
}
/// The step of every value.
pub fn steps(m: &Map, src: &Planes, base: &Planes) -> Vec<u8> {
    let d = missing(src, base); m.0.iter().enumerate().map(|(i, p)| p.as_ref().map_or(if i < ALL { 3 } else { 1 }, |p| { let x = d[p.number as usize] / p.size; (if i < ALL { &EDGES[..] } else { &EDGES_SECOND[..] }).iter().filter(|&&e| x >= e).count() as u8 })).collect()
}
pub fn sure(step: u8) -> Step { let mut o = [0.0; STEPS]; o[step as usize] = 1.0; o }
/// Base and values to a picture: every number as what it most likely is, after the noise.
/// Where nothing is known that is 0, the base alone. Also how much of the detail got through, 0..1.
pub fn picture(m: &Map, base: &Planes, x: &[Step]) -> (Planes, f32) {
    let mut o = base.clone(); let n = base.data.len() / 64;
    let mut d = vec![0f32; 64 * n]; let (mut all, mut open) = (1e-9f32, 0f32);
    for (i, (p, x)) in m.0.iter().zip(x).enumerate() { let Some(p) = p else { continue }; let (often, mean, within) = if i < ALL { (&OFTEN, &MEAN, &WITHIN) } else { (&OFTEN_SECOND, &MEAN_SECOND, &WITHIN_SECOND) }; let k = p.number as usize; let (mut a, mut b, mut c) = (1e-30f32, 0f32, 0f32);
        for i in 0..STEPS { let w = often[i] * x[i]; a += w; b += w * mean[i]; c += w * (mean[i] * mean[i] + within[i]); }
        let z = b / a; d[k] = p.size * z; all += p.size * p.size; open += p.size * p.size * (c / a - z * z).clamp(0.0, 1.0); }
    let mut more = vec![0f32; 64 * n]; for i in 0..n { let (s, w) = square(base, i); let a = back(d[64 * i..64 * i + 64].try_into().unwrap()); for y in 0..8 { more[s + y * w..s + y * w + 8].copy_from_slice(&a[8 * y..8 * y + 8]); } }
    overlap(&mut more, base.h, base.w, true); for (o, m) in o.data.iter_mut().zip(&more) { *o = (*o as f32 + m + 0.5).clamp(0.0, 1023.0) as u16; } (o, 1.0 - open / all)
}
/// For learn_detail.py: adds up, kind by kind, the squares of the numbers and how many there were.
pub fn count(src: &Planes, base: &Planes, sums: &mut [f64], n: &mut [f64]) {
    let d = missing(src, base); let b = base.h * base.w / 64;
    for (i, &c) in classes(base).iter().enumerate() { let k = 64 * ((if i < b { 0 } else if i < b + b / 4 { 1 } else { 2 }) * CLASSES + c as usize); for j in 0..64 { sums[k + j] += (d[64 * i + j] as f64).powi(2); n[k + j] += 1.0; } }
}
