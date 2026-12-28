//! The picture as plain levels, the way V7 does it: nothing is compressed into bits, so nothing can fall to
//! pieces. The whole picture is a sum of patterns, coarse to fine (a cosine transform), and the strength of a
//! pattern is the strength of a piece of a tone. Bad sound gives a noisier, softer picture.
//!
//! Which patterns are sent: one of twelve zones, the one that holds most of this picture. How strong they
//! are: ten small numbers, sent with the details, from which both ends work out the same order and gains.
//!
//! Values travel in groups of eight, mixed so that each is spread over eight places in time: a dropout then
//! weakens many a little and wipes out none. The strongest patterns have the safest tones. In the middle
//! hundred groups each place carries two values: one rounded to steps, and a weaker one inside the step. When
//! the sound is too noisy to read the step exactly the first is still there, only less exact.
use crate::details;
use crate::format::*;
use crate::picture::FULL;

pub const FOLDED: usize = 100;
const USER: usize = 8 * META;
const YBANDS: usize = 6;
const CBANDS: usize = 4;
/// the three planes' averages: far stronger than any pattern, so sent in steps of 1/32 of the range; what is
/// left of them travels like any other pattern
const MEAN: usize = 6;
const MEAN_STEP: f32 = FULL / 32.0;
const BITS: usize = USER + 4 + 5 * (YBANDS + CBANDS) + 3 * MEAN;
const CODED: usize = 3 * (BITS + 16 + 6);
pub const DETAIL_CELLS: usize = CODED / 2;
/// step of a rounded value, and how large the value inside it is, next to a mean strength of 1
pub const STEP: f32 = 0.5;
const INSIDE: f32 = 0.2 * STEP;
const MOST_INSIDE: f32 = 0.42 * STEP;
const HARD: f32 = 3.3;
/// limits of a rounded value and of a plain one
const LOUD: f32 = 7.0;
/// how much an equal error in colour counts next to one in brightness
const COLOUR: f64 = 0.5;
const SHAPES: usize = 12;
fn shape(k: usize) -> (f64, f64) { ([2.0, 1.3, 0.9, 0.65][k / 3], [0.75, 1.0, 4.0 / 3.0][k % 3]) }

pub struct Layout {
    pub details: Vec<u32>,           // cells of the details
    spread: Vec<usize>,              // coded bit -> place
    /// eight places (2 x cell, + 1 for the second half) for every group, safest tones first
    pub groups: Vec<[u32; 8]>,
}
impl Layout {
    pub fn new(f: &Format) -> Layout {
        // the details sit between 750 Hz and 5 kHz, where nothing usually goes missing
        let mut details: Vec<u32> = f.data.iter().copied().filter(|&k| { let (s, b) = (k as usize / NB, k as usize % NB + B0); (4..=27).contains(&b) && (7 * s + 5 * b) % 11 < 8 }).collect();
        assert!(details.len() >= DETAIL_CELLS); while details.len() > DETAIL_CELLS { let n = details.len(); details.remove((n * 5 / 7) % n); }
        let mut rest: Vec<u32> = f.data.iter().copied().filter(|k| details.binary_search(k).is_err()).collect();
        let cost = |k: u32| { let hz = 187.5 * ((k as usize % NB + B0) as f64); if hz < 1100.0 { 1500.0 + 4.0 * (1100.0 - hz) } else { hz } };
        rest.sort_by(|&a, &b| cost(a).total_cmp(&cost(b)).then(a.cmp(&b)));
        let places: Vec<u32> = rest.iter().flat_map(|&k| [2 * k, 2 * k + 1]).collect(); let n = places.len() / 8; let mut groups = vec![[0u32; 8]; n];
        for g0 in (0..n).step_by(13) { let m = 13.min(n - g0); for j in 0..8 * m { groups[g0 + j % m][j / m] = places[8 * g0 + j]; } }
        Layout { details, spread: (0..CODED).map(|k| k * 101 % CODED).collect(), groups }
    }
    fn kinds(&self) -> (usize, usize) { let pure = self.groups.len() - FOLDED; (pure / 2, pure / 2 + FOLDED) }
    fn counts(&self) -> (usize, usize) { let all = 8 * (self.groups.len() + FOLDED); let c = all * 12 / 100; (all - 2 * c, c) }
}
/// Patterns of a grid, coarse to fine, for one zone shape. Row and column of each.
fn order(h: usize, w: usize, k: usize, n: usize) -> Vec<(u16, u16)> {
    let (p, a) = shape(k); let m = h.min(w) as f64; let (fy, fx) = (m / h as f64 * a.sqrt(), m / w as f64 / a.sqrt());
    let mut v: Vec<(i64, u16, u16)> = (0..h).flat_map(|y| (0..w).map(move |x| (y, x))).map(|(y, x)| ((1e6 * ((y as f64 * fy).powf(p) + (x as f64 * fx).powf(p)).powf(1.0 / p)).round() as i64, y as u16, x as u16)).collect();
    v.sort_unstable(); v.truncate(n); v.into_iter().map(|(_, y, x)| (y, x)).collect()
}
pub struct Zones { pub size: (usize, usize), y: Vec<Vec<(u16, u16)>>, c: Vec<Vec<(u16, u16)>> }
impl Zones {
    pub fn new(aspect: usize, l: &Layout) -> Zones { let (h, w) = size(aspect); let (ny, nc) = l.counts(); Zones { size: (h, w), y: (0..SHAPES).map(|k| order(h, w, k, ny)).collect(), c: (0..SHAPES).map(|k| order(h / 2, w / 2, k, nc)).collect() } }
}
fn edges(n: usize, bands: usize) -> Vec<usize> { let mut e = vec![0]; for i in 0..bands { e.push((8.0 * (n as f64 / 8.0).powf(i as f64 / (bands - 1) as f64)).round() as usize); } e }
/// What both ends know once the details are read.
struct Plan { from: Vec<(u8, u16, u16)>, var: Vec<f32>, gain: Vec<f32> }
fn plan(l: &Layout, z: &Zones, zone: usize, bands: &[u8]) -> Plan {
    let mut v: Vec<(i64, u8, u32, f64)> = vec![];
    for k in 0..3usize { let list = if k == 0 { &z.y[zone] } else { &z.c[zone] }; let (n, b) = if k == 0 { (list.len(), &bands[..YBANDS]) } else { (list.len(), &bands[YBANDS..]) }; let e = edges(n, b.len());
        let ln = |i: usize| (i as f64 + 1.0).ln(); let mid: Vec<f64> = (0..b.len()).map(|j| (e[j]..e[j + 1]).map(ln).sum::<f64>() / (e[j + 1] - e[j]) as f64).collect(); let at: Vec<f64> = b.iter().map(|&x| x as f64 / 2.0 - 5.0).collect();
        for i in 0..n { let q = ln(i); let j = mid.iter().position(|&m| m > q); let s = match j { Some(0) => at[0], None => at[at.len() - 1], Some(j) => at[j - 1] + (at[j] - at[j - 1]) * (q - mid[j - 1]) / (mid[j] - mid[j - 1]) };
            v.push((-(4096.0 * (s + if k == 0 { 0.0 } else { COLOUR.log2() })).round() as i64, k as u8, i as u32, s)); } }
    v.sort_unstable_by_key(|x| (x.0, x.1, x.2)); let var: Vec<f32> = v.iter().map(|x| x.3.exp2() as f32).collect(); let wt = |k: u8| if k == 0 { 1f32 } else { COLOUR as f32 };
    let mut gain: Vec<f32> = v.iter().zip(&var).map(|(x, &s)| (s * wt(x.1)).powf(0.25) / s.sqrt()).collect();
    let (a, b) = l.kinds(); let n = 8 * l.groups.len(); let pure = |i: usize| i < 8 * a || (8 * b..n).contains(&i); let (mut p, mut c) = (0f64, 0f64); for i in 0..n { if pure(i) { p += (var[i] * gain[i] * gain[i]) as f64; c += 1.0; } }
    let p = (p / c).sqrt() as f32; for i in 0..gain.len() { gain[i] = if pure(i) { gain[i] / p } else { 1.0 / var[i].sqrt() }; }
    Plan { from: v.iter().map(|x| { let q = if x.1 == 0 { z.y[zone][x.2 as usize] } else { z.c[zone][x.2 as usize] }; (x.1, q.0, q.1) }).collect(), var, gain }
}
/// The mix of eight (Hadamard): its own inverse.
fn mix(x: &mut [f32; 8]) { for h in [1, 2, 4] { for i in 0..8 { if i & h == 0 { let (a, b) = (x[i], x[i + h]); x[i] = a + b; x[i + h] = a - b; } } } for v in x.iter_mut() { *v *= 0.353_553_4; } }
fn sign(i: usize, j: usize) -> f32 { if (i & j).count_ones() & 1 == 0 { 0.353_553_4 } else { -0.353_553_4 } }

/// Patterns' strengths (three grids) -> all the data values of a packet, by place.
pub fn write(l: &Layout, z: &Zones, c: &mut [Vec<f32>; 3], user: &[u8], out: &mut [f32]) -> usize {
    let means: [u8; 3] = std::array::from_fn(|k| { let q = (c[k][0] / MEAN_STEP).round().clamp(-32.0, 31.0); c[k][0] -= q * MEAN_STEP; (q + 32.0) as u8 }); let c = &*c; let w = z.size.1; let at = |k: usize, q: (u16, u16)| c[k][q.0 as usize * if k == 0 { w } else { w / 2 } + q.1 as usize]; let energy = |o: &Vec<(u16, u16)>| o[..o.len() * 4 / 5].iter().map(|&q| at(0, q) * at(0, q)).sum::<f32>();
    let zone = (0..SHAPES).max_by(|&a, &b| energy(&z.y[a]).total_cmp(&energy(&z.y[b]))).unwrap(); let mut bands = vec![];
    for (list, planes, n) in [(&z.y[zone], 0..1, YBANDS), (&z.c[zone], 1..3, CBANDS)] { let e = edges(list.len(), n);
        for j in 0..n { let mut s = 0f64; for k in planes.clone() { s += list[e[j]..e[j + 1]].iter().map(|&q| (at(k, q) as f64).powi(2)).sum::<f64>(); } let s = s / ((e[j + 1] - e[j]) * planes.len()) as f64; bands.push(((s + 1e-4).log2() * 2.0 + 10.0).round().clamp(0.0, 31.0) as u8); } }
    let mut bits: Vec<u8> = vec![]; for &u in user { for i in (0..8).rev() { bits.push(u >> i & 1); } } for i in (0..4).rev() { bits.push((zone >> i & 1) as u8); } for &b in &bands { for i in (0..5).rev() { bits.push(b >> i & 1); } } for m in means { for i in (0..MEAN).rev() { bits.push(m >> i & 1); } }
    for (b, &p) in details::encode(&bits).iter().zip(&l.spread) { out[2 * l.details[p / 2] as usize + p % 2] = 1.0 - 2.0 * *b as f32; }
    let p = plan(l, z, zone, &bands); let (a, b) = l.kinds(); let n = l.groups.len(); let value = |i: usize| { let q = p.from[i]; at(q.0 as usize, (q.1, q.2)) * p.gain[i] };
    for (g, places) in l.groups.iter().enumerate() { let mut x: [f32; 8] = std::array::from_fn(|j| value(8 * g + j)); mix(&mut x);
        if (a..b).contains(&g) { let mut y: [f32; 8] = std::array::from_fn(|j| value(8 * (n + g - a) + j)); mix(&mut y); for j in 0..8 { x[j] = (x[j].clamp(-HARD, HARD) / STEP).round() * STEP + (INSIDE * y[j]).clamp(-MOST_INSIDE, MOST_INSIDE); } }
        for j in 0..8 { out[places[j] as usize] = x[j].clamp(-LOUD, LOUD); } }
    zone
}

/// The details, from values by place and their noise. -> (the five bytes, zone, strengths and averages, coded bits)
pub fn read_details(l: &Layout, y: &[f32], v: &[f32]) -> Option<(Vec<u8>, usize, Vec<u8>, Vec<u8>)> {
    let llr: Vec<f32> = l.spread.iter().map(|&p| { let i = 2 * l.details[p / 2] as usize + p % 2; (y[i] / v[i].max(0.02)).clamp(-20.0, 20.0) }).collect(); let b = details::decode(&llr)?;
    let num = |from: usize, n: usize| b[from..from + n].iter().fold(0u8, |a, &x| a << 1 | x); let zone = num(USER, 4) as usize; if zone >= SHAPES { return None; }
    Some(((0..META).map(|i| num(8 * i, 8)).collect(), zone, (0..YBANDS + CBANDS).map(|i| num(USER + 4 + 5 * i, 5)).chain((0..3).map(|i| num(BITS - 3 * MEAN + MEAN * i, MEAN))).collect(), details::encode(&b)))
}
pub fn details_values(l: &Layout, coded: &[u8], out: &mut [f32]) { for (b, &p) in coded.iter().zip(&l.spread) { out[2 * l.details[p / 2] as usize + p % 2] = 1.0 - 2.0 * *b as f32; } }

/// Steps near a reading: (mean step, its variance, mean of what is inside, its variance), all as sent.
fn inside(y: f32, v: f32) -> (f32, f32, f32, f32) {
    // a step's own share of the sizes (1 on average) counts too: noise must not look like a strong value
    let vi = INSIDE * INSIDE; let s = 0.5 / (v + vi); let k0 = (y / STEP).round().clamp(-7.0, 7.0); let e = |q: f32| (y - q).powi(2) * s + 0.5 * q * q; let e0 = e(k0 * STEP / (1.0 + v)).min(e(k0 * STEP)); let (mut w0, mut a, mut aa, mut d_, mut dd) = (1e-30f32, 0f32, 0f32, 0f32, 0f32);
    for i in -7i32..=7 { let q = i as f32 * STEP; let d = y - q; let w = (e0 - e(q)).exp(); w0 += w; a += w * q; aa += w * q * q; d_ += w * d; dd += w * d * d; }
    let (m, i) = (a / w0, d_ / w0); (m, (aa / w0 - m * m).max(0.0), i, (dd / w0 - i * i).max(0.0) + v)
}
/// Eight mixed readings of unequal quality -> best estimate of the eight values (their expected sizes known),
/// and how far each may be off.
fn unmix(y: &[f32; 8], v: &[f32; 8], size: &[f32; 8]) -> ([f32; 8], [f32; 8]) {
    // C = H S H + V, solved by elimination; x = S H C^-1 y
    let mut m = [[0f32; 8]; 8]; for i in 0..8 { for j in 0..=i { let s = (0..8).map(|k| sign(i, k) * sign(j, k) * size[k]).sum::<f32>(); m[i][j] = s; m[j][i] = s; } m[i][i] += v[i].max(1e-7); }
    for j in 0..8 { let mut d = m[j][j]; for k in 0..j { d -= m[j][k] * m[j][k]; } let d = d.max(1e-9).sqrt(); m[j][j] = d; for i in j + 1..8 { let mut s = m[i][j]; for k in 0..j { s -= m[i][k] * m[j][k]; } m[i][j] = s / d; } }
    let mut t = *y; for i in 0..8 { for k in 0..i { t[i] -= m[i][k] * t[k]; } t[i] /= m[i][i]; } for i in (0..8).rev() { for k in i + 1..8 { t[i] -= m[k][i] * t[k]; } t[i] /= m[i][i]; } mix(&mut t);
    let mut x = [0f32; 8]; let mut e = [0f32; 8]; for k in 0..8 { x[k] = t[k] * size[k]; let mut u: [f32; 8] = std::array::from_fn(|i| sign(i, k)); let mut q = 0f32; for i in 0..8 { for j in 0..i { u[i] -= m[i][j] * u[j]; } u[i] /= m[i][i]; q += u[i] * u[i]; } e[k] = (size[k] - size[k] * size[k] * q).max(0.0); } (x, e)
}
pub struct Reading { pub c: [Vec<f32>; 3], /// how far each brightness pattern may be off; infinite where none was sent
    pub room: Vec<f32> }
/// Best guess of what was sent at each place, and how much to trust it as if known (0 or up to 1).
pub fn guess(l: &Layout, y: &[f32], v: &[f32], sent: &mut [f32], trust: &mut [f32]) {
    let (a, b) = l.kinds();
    for (g, places) in l.groups.iter().enumerate() { for &p in places { let p = p as usize; let v = v[p].max(1e-6);
        if (a..b).contains(&g) { let (m, e, i, _) = inside(y[p], v); let vi = INSIDE * INSIDE; sent[p] = m + i * vi / (vi + v); trust[p] = if e < 0.02 * STEP * STEP { v / (v + vi) } else { 0.0 }; if trust[p] > 0.0 { sent[p] = m; } } else { sent[p] = y[p] / (1.0 + v); trust[p] = 0.0; } } }
}
pub fn read(l: &Layout, z: &Zones, zone: usize, bands: &[u8], y: &[f32], v: &[f32]) -> Reading {
    let (bands, means) = bands.split_at(YBANDS + CBANDS); let p = plan(l, z, zone, bands); let (a, b) = l.kinds(); let n = l.groups.len(); let (h, w) = z.size; let mut r = Reading { c: [vec![0.0; h * w], vec![0.0; h * w / 4], vec![0.0; h * w / 4]], room: vec![f32::INFINITY; h * w] };
    let mut put = |i: usize, x: [f32; 8], e: [f32; 8]| for j in 0..8 { let (q, g) = (p.from[i + j], p.gain[i + j]); let k = q.1 as usize * if q.0 == 0 { w } else { w / 2 } + q.2 as usize; r.c[q.0 as usize][k] = x[j] / g; if q.0 == 0 { r.room[k] = e[j].sqrt() / g; } };
    for (g, places) in l.groups.iter().enumerate() { let yy: [f32; 8] = places.map(|p| y[p as usize]); let vv: [f32; 8] = places.map(|p| v[p as usize]); let size = |i: usize| -> [f32; 8] { std::array::from_fn(|j| p.var[i + j] * p.gain[i + j] * p.gain[i + j]) };
        if (a..b).contains(&g) { let mut o = [0f32; 8]; let mut ov = [0f32; 8]; let mut i = [0f32; 8]; let mut iv = [0f32; 8]; for j in 0..8 { let q = inside(yy[j], vv[j]); let f = 1.0 / (1.0 - q.1.min(0.98)); o[j] = q.0 * f; ov[j] = q.1 * f + STEP * STEP / 12.0; i[j] = q.2 / INSIDE; iv[j] = q.3 / (INSIDE * INSIDE); }
            let (x, e) = unmix(&o, &ov, &size(8 * g)); put(8 * g, x, e); let k = 8 * (n + g - a); let (x, e) = unmix(&i, &iv, &size(k)); put(k, x, e); }
        else { let (x, e) = unmix(&yy, &vv, &size(8 * g)); put(8 * g, x, e); } }
    for k in 0..3 { r.c[k][0] += (means[k] as f32 - 32.0) * MEAN_STEP; } r
}
