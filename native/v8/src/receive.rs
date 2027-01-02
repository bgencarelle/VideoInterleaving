//! Receiver for one packet: audio samples in, details and picture values out. Uses nothing but the packet.
//!
//! 1. `first`: timing, level and channel from the pilots alone.
//! 2. `again`: the same once more with all that is known or can be guessed by now serving as pilots, and now also
//!    following a channel that changes inside the packet: warble, chorus, level pumping.
use crate::bend::Bend;
use crate::fft::Blocks;
use crate::format::*;
use crate::layout::{self, Layout, ALL, ON_TOP};
use std::f32::consts::PI;
const EY: f32 = 8.0;

type Plane = [f32; CELLS];
pub struct Rx {
    pilot: Vec<Vec<usize>>,          // per block: pilot tones
    is_pilot: Vec<bool>,
    twr: Vec<f32>, twi: Vec<f32>,    // per cell: undo the reference turn and the early read
    pv: f32,
    // work space
    blocks: Blocks,
    co: Vec<f32>, near: Vec<f32>, x: Vec<f32>, zr: Box<Plane>, zi: Box<Plane>, origin: f64, passes: usize, bend: Bend, guessed: bool, followed: Vec<f32>, state: State, pub found: (f64, f64),
    pub exact: bool,        // read between samples as well as can be, and take the noise from the pilots alone
    gap: Vec<bool>, share: [f32; SY], patch: Vec<f32>,      // silent samples of the blocks, how much of each block that is, and what belongs there
}
/// How well the pilots fit a guess of a packet's timing (`track`): no need to look further; good enough not to
/// try other speeds; so poor that this may be the wrong copy of the packet.
const SURE: f32 = 0.85;
const ENOUGH: f32 = 0.75;
const DOUBTFUL: f32 = 0.7;
/// a block with more than this share of it missing is not mended
const MOSTLY: f32 = 0.7;
/// A cell with this much more noise than signal (power) did not arrive: raised from nothing, it says nothing about the
/// channel, and would spoil what its neighbours say.
const GONE: f32 = 2.0;
/// Fewer blocks than this that can be heard are not enough to go by.
const FEWEST: usize = if SY > 8 { 5 } else { 2 };
struct Guess { good: f32, start: f64, scale: f64, warp: [f32; SY], trust: [f32; SY], energy: [f32; SY] }
/// What is known of the channel: per tone, per block, and the timing curve.
#[derive(Clone)]
pub struct State { hr: [f32; NB], hi: [f32; NB], g: [f32; SY], warp: [f32; SY] }
/// A packet's values, two for every cell, evened out, and how noisy each is.
pub struct Values { pub y: Vec<f32>, pub v: Vec<f32> }
pub struct Packet { pub meta: Vec<u8>, pub values: Values }

fn median(v: &[f32]) -> f32 { let mut a = v.to_vec(); let n = a.len(); a.sort_unstable_by(|x, y| x.total_cmp(y)); if n % 2 == 1 { a[n / 2] } else { 0.5 * (a[n / 2] + a[n / 2 - 1]) } }
/// Weights by distance, up to `far` in both directions.
fn around(far: usize, w: impl Fn(f32) -> f32) -> Vec<f32> { (0..=2 * far).map(|i| w(i as f32 - far as f32)).collect() }
/// What lies around every tone, summed with those weights.
fn gather(w: &[f32], x: &[f32; NB]) -> [f32; NB] {
    const FAR: usize = 16; let far = w.len() / 2; let mut wide = [0f32; NB + 2 * FAR]; wide[far..far + NB].copy_from_slice(x); let mut o = [0f32; NB]; for (k, &w) in w.iter().enumerate() { let x: &[f32; NB] = wide[k..k + NB].try_into().unwrap(); for t in 0..NB { o[t] += w * x[t]; } } o
}
/// Sum over the tones, eight at a time.
#[inline(always)]
fn total(x: impl Fn(usize) -> f32) -> f32 { let mut s = [0f32; 8]; for t in (0..NB / 8 * 8).step_by(8) { for j in 0..8 { s[j] += x(t + j); } } (NB / 8 * 8..NB).map(&x).sum::<f32>() + s.iter().sum::<f32>() }
/// e^(-2 pi i f d) for every tone
#[inline]
fn turn(d: f32, c: &mut [f32; NB], s: &mut [f32; NB]) {
    let w = -2.0 * std::f64::consts::PI * d as f64 / N as f64;
    let (st, ct) = w.sin_cos(); let (mut b, mut a) = (w * B0 as f64).sin_cos();
    for k in 0..NB { c[k] = a as f32; s[k] = b as f32; let t = a * ct - b * st; b = a * st + b * ct; a = t; }
}
fn fill(x: &mut [f32; SY], ok: &[bool; SY]) {   // straight lines across blocks that are not trusted
    let i: Vec<usize> = (0..SY).filter(|&s| ok[s]).collect(); if i.is_empty() { return; }
    for s in 0..SY { if ok[s] { continue; }
        if s < i[0] { x[s] = x[i[0]]; } else if s > *i.last().unwrap() { x[s] = x[*i.last().unwrap()]; }
        else { let k = i.iter().position(|&j| j > s).unwrap(); let (a, b) = (i[k - 1], i[k]); x[s] = x[a] + (x[b] - x[a]) * (s - a) as f32 / (b - a) as f32; } }
}
impl Packet {
    /// Values and their noise in the order of the layout's places.
    pub fn look(&self, l: &Layout) -> (Vec<f32>, Vec<f32>) { l.places.iter().map(|&k| (self.values.y[k as usize], self.values.v[k as usize])).unzip() }
}
/// Taps of the two filters below, and how many of them lie before the sample itself.
const TAPS: usize = 64;
const BEFORE: usize = 31;
/// From samples to the coefficients of a spline of the fifth order at twice the rate: one filter for those at a sample,
/// one for those half way to the next. The spline is exact enough only for tones far below half the rate, and where the
/// speed is not exactly the header's its error would be a noise that drowns the finest detail; so twice as many
/// samples first (a windowed sinc, flat to 18.4 kHz).
fn spline() -> &'static [[f32; TAPS]; 2] {
    static H: std::sync::OnceLock<[[f32; TAPS]; 2]> = std::sync::OnceLock::new();
    H.get_or_init(|| { let pi = std::f64::consts::PI; let bessel = |x: f64| { let (mut t, mut s) = (1.0, 1.0); for k in 1..40 { t *= (x / 2.0 / k as f64).powi(2); s += t; } s };
        let mut h: [f64; 16] = std::array::from_fn(|j| { let d = j as f64 + 0.5; (pi * d).sin() / (pi * d) * bessel(9.0 * (1.0 - (d / 16.0).powi(2)).sqrt()) / bessel(9.0) }); let s: f64 = 2.0 * h.iter().sum::<f64>(); for h in h.iter_mut() { *h /= s; }
        // one single sample at twice the rate, and what the spline makes of it
        const MID: usize = 512; let mut c = [0f64; 2 * MID]; c[MID] = 1.0; for (j, h) in h.iter().enumerate() { c[MID + 2 * j + 1] = *h; c[MID - 2 * j - 1] = *h; }
        for z in [-0.430_575_347_099_973_f64, -0.043_096_288_203_264_4] { let g = (1.0 - z) * (1.0 - 1.0 / z); for v in c.iter_mut() { *v *= g; } for i in 1..2 * MID { c[i] += z * c[i - 1]; } c[2 * MID - 1] *= z / (z * z - 1.0); for i in (0..2 * MID - 1).rev() { c[i] = z * (c[i + 1] - c[i]); } }
        std::array::from_fn(|odd| std::array::from_fn(|k| c[(MID + odd) as isize as usize + 2 * BEFORE - 2 * k] as f32)) })
}
/// Reading between samples exactly: a windowed sinc for every 1/512 of a sample, on straight lines in between. The spline is good to
/// 65 dB or so where the speed is not the header's; this to 90.
/// Short, so that little of the blocks before and after gets in; nothing is sent above 21 kHz.
const REACH: usize = 32;
const FINELY: usize = 512;
fn sinc() -> &'static [[f32; REACH]] {
    static H: std::sync::OnceLock<Vec<[f32; REACH]>> = std::sync::OnceLock::new();
    H.get_or_init(|| { let pi = std::f64::consts::PI; let bessel = |x: f64| { let (mut t, mut s) = (1.0, 1.0); for k in 1..60 { t *= (x / 2.0 / k as f64).powi(2); s += t; } s }; let half = REACH as f64 / 2.0;
        (0..=FINELY).map(|p| { let f = p as f64 / FINELY as f64; let h: [f64; REACH] = std::array::from_fn(|k| { let d = k as f64 - (half - 1.0) - f; let s = if d.abs() < 1e-12 { 1.0 } else { (pi * d).sin() / (pi * d) }; s * bessel(8.0 * (1.0 - (d / half).powi(2)).max(0.0).sqrt()) }); let n: f64 = h.iter().sum(); h.map(|h| (h / n) as f32) }).collect() })
}
/// The middle of a block, in samples from the packet's start.
fn centre(s: usize) -> f64 { (288 + s * 272 + 144) as f64 }
/// Is the timing curve a straight line, but for less than an eighth of a sample? Its height in the packet's middle, its slope.
fn line(w: &[f32; SY]) -> Option<(f64, f64)> {
    let mid = centre(SY / 2); let mean = w.iter().sum::<f32>() as f64 / SY as f64; let (mut n, mut d) = (0f64, 0f64); for s in 0..SY { let x = centre(s) - mid; n += x * w[s] as f64; d += x * x; }
    let slope = n / d; (0..SY).all(|s| (w[s] as f64 - mean - slope * (centre(s) - mid)).abs() <= 0.12).then_some((mean, slope))
}
/// Samples at both ends of a block and its gap in which its neighbour may already be heard (send::soften).
const EDGE: f32 = 4.0;
/// How much of a block's first samples counts, against the same ones at its end.
pub fn fade() -> &'static [f32; GAP] { static F: std::sync::OnceLock<[f32; GAP]> = std::sync::OnceLock::new(); F.get_or_init(|| std::array::from_fn(|j| 0.5 - 0.5 * (PI * ((j as f32 + 0.5 - EDGE) / (GAP as f32 - 2.0 * EDGE)).clamp(0.0, 1.0)).cos())) }
impl Rx {
    pub fn new(f: &Format) -> Rx {
        let (mut twr, mut twi) = (vec![0f32; CELLS], vec![0f32; CELLS]);
        for k in 0..CELLS { let (s, c) = (2.0 * PI * (k % NB + B0) as f32 / N as f32 * EY).sin_cos(); twr[k] = c * f.turn_re[k] + s * f.turn_im[k]; twi[k] = s * f.turn_re[k] - c * f.turn_im[k]; }
        Rx { pilot: (0..SY).map(|s| (0..NB).filter(|b| f.pilot[s * NB + b]).collect()).collect(), is_pilot: f.pilot.clone(), twr, twi, blocks: Blocks::new(),
            pv: PILOT, co: vec![], near: vec![], x: vec![0.0; SY * N], zr: Box::new([0.0; CELLS]), zi: Box::new([0.0; CELLS]), origin: 0.0, passes: 2, bend: Bend::new(f), guessed: false, followed: vec![0.0; CELLS],
            state: State { hr: [1.0; NB], hi: [0.0; NB], g: [1.0; SY], warp: [0.0; SY] }, found: (0.0, 1.0), exact: false,
            gap: vec![false; SY * N], share: [0.0; SY], patch: vec![0.0; SY * N] }
    }
    /// Spline coefficients of this packet's stretch of audio.
    fn load(&mut self, a: &[f64], p0: f64, sc: f64, up: f64) {
        let lo = (p0 + 200.0 * sc) as isize - 40; let hi = (p0 + 3900.0 * sc) as isize + 48; let n = (hi - lo) as usize;
        self.origin = lo as f64; let near = &mut self.near; near.clear(); near.extend((0..n + TAPS).map(|i| { let k = lo + i as isize - BEFORE as isize; if k >= 0 && (k as usize) < a.len() { (up * a[k as usize]) as f32 } else { 0.0 } }));
        let h = spline(); self.co.clear(); self.co.extend((0..n).flat_map(|i| { let x: &[f32; TAPS] = near[i..i + TAPS].try_into().unwrap(); let mut s = [[0f32; 8]; 2]; for k in (0..TAPS).step_by(8) { for j in 0..8 { s[0][j] += h[0][k + j] * x[k + j]; s[1][j] += h[1][k + j] * x[k + j]; } } s.map(|s| (s[0] + s[4] + (s[2] + s[6])) + (s[1] + s[5] + (s[3] + s[7]))) }));
    }
    /// Read all 13 blocks along the timing curve and take them to tones.
    fn read(&mut self, p0: f64, sc: f64, warp: &[f32; SY]) {
        // smooth curve through the block centres, zero at both ends of the packet
        const K: usize = SY + 2; let mut kx = [0f64; K]; let mut ky = [0f64; K]; kx[0] = 16.0; kx[K - 1] = MARK_AT;
        for s in 0..SY { kx[s + 1] = (288 + s * 272 + 16 + 128) as f64; ky[s + 1] = warp[s] as f64; }
        // a start or a speed that was a little off is a line, and goes on to the packet's ends
        if let Some((mean, slope)) = line(warp) { for i in [0, K - 1] { ky[i] = mean + slope * (kx[i] - centre(SY / 2)); } }
        let mut m = [0f64; K]; let mut u = [0f64; K];
        for i in 1..K - 1 { let sg = (kx[i] - kx[i - 1]) / (kx[i + 1] - kx[i - 1]); let p = sg * m[i - 1] + 2.0; m[i] = (sg - 1.0) / p;
            let d = (ky[i + 1] - ky[i]) / (kx[i + 1] - kx[i]) - (ky[i] - ky[i - 1]) / (kx[i] - kx[i - 1]); u[i] = (6.0 * d / (kx[i + 1] - kx[i - 1]) - sg * u[i - 1]) / p; }
        m[K - 1] = 0.0; for i in (0..K - 1).rev() { m[i] = m[i] * m[i + 1] + u[i]; }
        let n = self.co.len() as isize;
        const M: usize = N + GAP; for s in 0..SY { let first = (288 + s * 272) as f64; let cut = ((kx[s + 1] - first).ceil() as usize).min(M); let mut pos = [0f64; M];
            for (k, a, b) in [(s, 0, cut), (s + 1, cut, M)] { let h = kx[k + 1] - kx[k]; let hi = 1.0 / h; let (y0, y1, m0, m1, x1, h6) = (ky[k], ky[k + 1], m[k], m[k + 1], kx[k + 1], h * h / 6.0); let base = p0 - self.origin;
                for t in a..b { let g = first + t as f64; let a = (x1 - g) * hi; let b = 1.0 - a; pos[t] = base + (g + a * y0 + b * y1 + (a * (a * a - 1.0) * m0 + b * (b * b - 1.0) * m1) * h6) * sc; } } for p in pos.iter_mut() { *p *= 2.0; }
            if pos[0] < 3.0 || pos[M - 1] as isize + 4 > n { self.x[s * N..(s + 1) * N].fill(0.0); continue; }
            let mut w = [[0f32; M]; 6]; let mut ix = [0i32; M]; let mut f = [0f32; M]; for t in 0..M { ix[t] = pos[t] as i32; f[t] = (pos[t] - ix[t] as f64) as f32; }
            for t in 0..M { let f = f[t]; let e = 1.0 - f; let (f2, e2) = (f * f, e * e); w[0][t] = e2 * e2 * e * (1.0 / 120.0); w[5][t] = f2 * f2 * f * (1.0 / 120.0);
                w[2][t] = 0.55 + f2 * (-0.5 + f2 * (0.25 - f * (1.0 / 12.0))); w[3][t] = 0.55 + e2 * (-0.5 + e2 * (0.25 - e * (1.0 / 12.0)));
                let g = 1.0 + f; w[1][t] = 0.425 + g * (0.625 + g * (-1.75 + g * (1.25 + g * (-0.375 + g * (1.0 / 24.0))))); let g = 1.0 + e; w[4][t] = 0.425 + g * (0.625 + g * (-1.75 + g * (1.25 + g * (-0.375 + g * (1.0 / 24.0))))); }
            if ix.iter().any(|&i| i < 2 || i as usize + 4 > self.co.len()) { self.x[s * N..(s + 1) * N].fill(0.0); continue; }
            let co = &self.co[..]; let mut z = [0f32; M]; let x = &mut self.x[s * N..(s + 1) * N]; for t in 0..M { let c = &co[ix[t] as usize - 2..ix[t] as usize + 4]; z[t] = c[0] * w[0][t] + c[1] * w[1][t] + c[2] * w[2][t] + c[3] * w[3][t] + c[4] * w[4][t] + c[5] * w[5][t]; }
            if self.exact { let h = sinc(); for t in 0..M { let p = 0.5 * pos[t]; let i = p as usize; let f = (p - i as f64) * FINELY as f64; let q = f as usize; let g = (f - q as f64) as f32; let (a, b) = (&h[q], &h[q + 1]); let x: &[f32; REACH] = self.near[i + BEFORE + 1 - REACH / 2..][..REACH].try_into().unwrap();
                let mut s = [0f32; 8]; for k in (0..REACH).step_by(8) { for j in 0..8 { s[j] += (a[k + j] + g * (b[k + j] - a[k + j])) * x[k + j]; } } z[t] = (s[0] + s[4] + (s[2] + s[6])) + (s[1] + s[5] + (s[3] + s[7])); } }
            // Two times where a block may begin and end say the same twice: fade from one to the other. A sharp cut there would
            // spill what lies above and between the tones (reading between samples cannot follow it exactly) over all of them.
            let up = fade();
            for t in 0..N { x[t] = z[t + GAP / 2]; } for j in 0..GAP { let v = up[j] * z[j] + (1.0 - up[j]) * z[j + N]; x[(j + N - GAP / 2) % N] = v; } }
        for ((x, &g), &p) in self.x.iter_mut().zip(&self.gap).zip(&self.patch) { if g { *x = p; } }
        let Rx { blocks, x, zr, zi, twr, twi, .. } = self; blocks.tones(x, |k, r, i| { zr[k] = r * twr[k] - i * twi[k]; zi[k] = r * twi[k] + i * twr[k]; });
    }
    /// Where the sound is missing: a stretch far below the packet's level. Sound of this kind never is that quiet by itself.
    fn gaps(&mut self) {
        const WIDE: usize = 20; let e: Vec<f32> = (0..SY).map(|s| self.x[s * N..(s + 1) * N].iter().map(|x| x * x).sum::<f32>() / N as f32).collect(); let mut o = e; o.sort_unstable_by(|a, b| a.total_cmp(b)); let least = 0.03 * o[SY * 3 / 4] * WIDE as f32;
        for s in 0..SY { let x = &self.x[s * N..(s + 1) * N]; let gap = &mut self.gap[s * N..(s + 1) * N]; let mut sum: f32 = x[..WIDE].iter().map(|x| x * x).sum();
            for t in 0..=N - WIDE { if t > 0 { sum += x[t + WIDE - 1] * x[t + WIDE - 1] - x[t - 1] * x[t - 1]; } if sum < least { gap[t..t + WIDE].fill(true); } }
            // its edges are not sharp, and the timing may still move a little
            let g = gap.to_vec(); for t in 0..N { if g[t] { gap[t.saturating_sub(3)..(t + 4).min(N)].fill(true); } } self.share[s] = gap.iter().filter(|&&g| g).count() as f32 / N as f32; }
    }
    /// Work out the sound that belongs in the gaps from the best guess of every cell and the channel.
    fn mend(&mut self, a: &[f32], b: &[f32], st: &State, first: bool) {
        let share = self.share; let fits = |s: usize| share[s] > 0.0 && share[s] <= MOSTLY; let Rx { blocks, twr, twi, .. } = self; let mut x = [0f32; SY * N];
        blocks.sound(|k| { let (s, t) = (k / NB, k % NB); let g = st.g[s] * 2.0 / N as f32 * if first { 1.0 / (1.0 - share[s]) } else { 1.0 }; if !fits(s) { return (0.0, 0.0); }
            let (r, i) = (a[k] * st.hr[t] - b[k] * st.hi[t], a[k] * st.hi[t] + b[k] * st.hr[t]); (g * (r * twr[k] + i * twi[k]), g * (i * twr[k] - r * twi[k])) }, &mut x);
        for s in 0..SY { if fits(s) { self.patch[s * N..(s + 1) * N].copy_from_slice(&x[s * N..(s + 1) * N]); } }
    }
    /// The timing curve from the pilots, and how well they agree with it (1: perfectly).
    fn track(&mut self, p0: f64, sc: f64, mut warp: [f32; SY]) -> Option<(f32, [f32; SY], [f32; SY], [f32; SY])> {
        self.read(p0, sc, &warp);
        let mut en = [0f32; SY]; for s in 0..SY { for b in 0..NB { let k = s * NB + b; en[s] += self.zr[k] * self.zr[k] + self.zi[k] * self.zi[k]; } en[s] /= NB as f32; }
        let me = median(&en); let mut tr = [0f32; SY]; for s in 0..SY { tr[s] = if en[s] > 0.3 * me { 1.0 } else { 0.0 }; }
        if tr.iter().sum::<f32>() < FEWEST as f32 { return None; }
        let mut best = (f32::MIN, [0f32; SY]); let f = |b: usize| (b + B0) as f32 / N as f32;
        for dir in 0..2 {
            let mut o = [0f32; SY]; let (mut p, mut ve, mut tot) = (0f32, 0f32, 0f32);
            for i in 0..SY { let s = if dir == 0 { i } else { SY - 1 - i };
                if tr[s] == 0.0 { p += ve; o[s] = p; continue; }
                let mut sm = [0f32; 45];
                for &b in &self.pilot[s] { let k = s * NB + b; let (sn, cs) = (-2.0 * PI * f(b) * (p + ve - 2.2)).sin_cos(); let (ss, cc) = (-2.0 * PI * f(b) * 0.1).sin_cos();
                    let (mut a, mut q) = (self.zr[k] * cs - self.zi[k] * sn, self.zr[k] * sn + self.zi[k] * cs);
                    for j in 0..45 { sm[j] += a; let t = a * cc - q * ss; q = a * ss + q * cc; a = t; } }
                let mx = sm.iter().cloned().fold(f32::MIN, f32::max); let mut kb = 0; let mut sb = f32::MIN;
                for j in 0..45 { let g = -2.2 + 0.1 * j as f32; let z = sm[j] - 0.03 * mx * g * g; if z > sb { sb = z; kb = j; } }
                let n = p + ve - 2.2 + 0.1 * kb as f32; ve = 0.6 * (n - p); p = n; o[s] = n; tot += sb; }
            if tot > best.0 { best = (tot, o); } }
        let mut ok = [false; SY]; for s in 0..SY { ok[s] = tr[s] > 0.0; } let mut o = best.1; fill(&mut o, &ok); for s in 0..SY { warp[s] -= o[s]; }
        let mut all = 1e-30f32; for s in 0..SY { if tr[s] > 0.0 { for &b in &self.pilot[s] { let k = s * NB + b; all += (self.zr[k] * self.zr[k] + self.zi[k] * self.zi[k]).sqrt(); } } }
        Some((best.0 / all * tr.iter().sum::<f32>() / SY as f32, warp, tr, en))
    }
    /// First look: timing, level and channel from the pilots alone.
    fn first(&mut self, p0: f64, sc: f64, warp: [f32; SY], mut tr: [f32; SY], en: [f32; SY]) -> Option<Values> {
        let me = median(&en); let mut warp = warp; let mut ok = [false; SY]; let f = |b: usize| (b + B0) as f32 / N as f32;
        let (mut hr, mut hi) = ([0f32; NB], [0f32; NB]); let mut d = [0f32; SY]; let mut g = [1f32; SY]; let mut cliff = [0f32; NB]; let (mut c, mut q) = ([0f32; NB], [0f32; NB]);
        for ps in 0..self.passes { self.read(p0, sc, &warp); d = [0.0; SY]; g = [1.0; SY];
            for it in 0..4 {
                let mut n = [0f32; NB]; hr = [0.0; NB]; hi = [0.0; NB];
                for s in 0..SY { if tr[s] == 0.0 { continue; } turn(d[s], &mut c, &mut q); let w = tr[s] / g[s];
                    for &b in &self.pilot[s] { let k = s * NB + b; n[b] += tr[s]; hr[b] += w * (self.zr[k] * c[b] - self.zi[k] * q[b]); hi[b] += w * (self.zr[k] * q[b] + self.zi[k] * c[b]); } }
                // between pilots: size and turn on straight lines
                let mut last: Option<(usize, f32, f32)> = None;
                for b in 0..NB { if n[b] <= 0.02 { continue; } let (r, i) = (hr[b] / n[b] / self.pv, hi[b] / n[b] / self.pv); let m = (r * r + i * i).sqrt(); let mut a = i.atan2(r);
                    match last { None => { for j in 0..b { hr[j] = m * a.cos(); hi[j] = m * a.sin(); } }
                        Some((b_, m_, a_)) => { while a - a_ > PI { a -= 2.0 * PI; } while a - a_ < -PI { a += 2.0 * PI; }
                            let steep = (((m + 1e-9) / (m_ + 1e-9)).ln().abs() - 0.5).max(0.0);
                            for j in b_ + 1..b { let t = (j - b_) as f32 / (b - b_) as f32; let (mut turned, mut mm) = (a_ + (a - a_) * t, m_ + (m - m_) * t); cliff[j] = 1.2 * steep.powi(2) * t * (1.0 - t);
                                // A steep change: the edge of a band that is missing. Where it is, the tones say themselves, by
                                // how strongly they arrived; their turn is mostly that of the stronger pilot.
                                if steep > 0.7 { let (mut e, mut w) = (0f32, 1e-6f32); for s in 0..SY { let k = s * NB + j; if self.is_pilot[k] { continue; } e += tr[s] * (self.zr[k] * self.zr[k] + self.zi[k] * self.zi[k]) / (2.0 * g[s] * g[s]); w += tr[s]; }
                                    mm = (e / w).sqrt(); let (p, q) = (m_ * (1.0 - t), m * t); turned = (a_ * p + a * q) / (p + q + 1e-12); cliff[j] = 0.02; }
                                let (sn, cs) = turned.sin_cos(); hr[j] = mm * cs; hi[j] = mm * sn; } } }
                    hr[b] = r; hi[b] = i; last = Some((b, m, a)); }
                if let Some((b_, _, _)) = last { for j in b_ + 1..NB { hr[j] = hr[b_]; hi[j] = hi[b_]; } } else { return None; }
                for s in 0..SY { turn(d[s], &mut c, &mut q); let (mut nu, mut de) = (0f32, 1e-30f32);
                    for &b in &self.pilot[s] { let k = s * NB + b; let (a, e) = (self.zr[k] * c[b] - self.zi[k] * q[b], self.zr[k] * q[b] + self.zi[k] * c[b]);
                        let (r, i) = (a * hr[b] + e * hi[b], e * hr[b] - a * hi[b]); let w = (r * r + i * i).sqrt(); nu += w * i.atan2(r) * f(b); de += w * f(b) * f(b); }
                    d[s] += nu / (de * 2.0 * PI); turn(d[s], &mut c, &mut q); let (mut nu, mut de) = (0f32, 1e-30f32);
                    for &b in &self.pilot[s] { let k = s * NB + b; let (a, e) = (self.zr[k] * c[b] - self.zi[k] * q[b], self.zr[k] * q[b] + self.zi[k] * c[b]); nu += a * hr[b] + e * hi[b]; de += hr[b] * hr[b] + hi[b] * hi[b]; }
                    g[s] = nu / (self.pv * de); }
                for s in 0..SY { ok[s] = tr[s] > 0.02; } fill(&mut d, &ok); fill(&mut g, &ok);
                let o = g; for s in 0..SY { g[s] = 0.25 * o[s.max(1) - 1] + 0.5 * o[s] + 0.25 * o[(s + 1).min(SY - 1)]; if g[s].abs() < 0.05 { g[s] = 0.05; } }
                let mean = d.iter().sum::<f32>() / SY as f32; for x in d.iter_mut() { *x -= mean; }
                if it > 1 { let mut e = [0f32; SY];
                    for s in 0..SY { turn(d[s], &mut c, &mut q);
                        let mut w = 1e-20f32; for &b in &self.pilot[s] { let (r, i) = self.even(s, b, &c, &q, &hr, &hi, g[s]); let p = hr[b] * hr[b] + hi[b] * hi[b]; e[s] += p * ((r - self.pv) * (r - self.pv) + i * i); w += 2.0 * p; } e[s] /= w; }      // by strength: a tone that is missing says nothing about the block
                    let md = median(&e).max(0.002); for s in 0..SY { tr[s] = if en[s] > 0.3 * me && e[s] < (12.0 * md).max(0.1) { 1.0 / (1.0 + e[s] / md) } else { 0.0 }; }
                    if tr.iter().filter(|&&t| t > 0.02).count() < FEWEST { return None; } } }
            if ps + 1 < self.passes { for s in 0..SY { warp[s] -= d[s]; } } }
        // noise per tone as it arrived, spread smoothly from the pilots, and per block; evening a weak tone out raises it
        // (`cliff`: where the level changes steeply between two pilots, it is less clear between them)
        let power: [f32; NB] = std::array::from_fn(|b| hr[b] * hr[b] + hi[b] * hi[b] + 1e-12);
        let mut nr = [0f32; NB]; let mut nn = [0f32; NB]; let mut r2 = vec![0f32; CELLS]; let mut er = vec![0f32; CELLS]; let mut ei = vec![0f32; CELLS];
        for s in 0..SY { turn(d[s], &mut c, &mut q); for b in 0..NB { let (r, i) = self.even(s, b, &c, &q, &hr, &hi, g[s]); let k = s * NB + b; er[k] = r; ei[k] = i;
            if self.is_pilot[k] { r2[k] = ((r - self.pv) * (r - self.pv) + i * i) / 2.0; if tr[s] > 0.02 { nr[b] += r2[k] * power[b]; nn[b] += 1.0; } } } }
        let mut vb = [0f32; NB]; for b in 0..NB { let (mut a, mut w) = (0f32, 1e-30f32); for p in 0..NB { if nn[p] > 0.0 { let z = (b as f32 - p as f32) / 4.0; let e = (-0.5 * z * z).exp(); a += e * nr[p]; w += e * nn[p]; } } vb[b] = a / w; }
        let mut vs = [0f32; SY]; for s in 0..SY { for &b in &self.pilot[s] { vs[s] += r2[s * NB + b] * power[b] / vb[b].max(1e-12); } vs[s] = 0.5 + 0.5 * (vs[s] / self.pilot[s].len() as f32).max(0.2); }
        let mut o = Values { y: vec![0.0; 2 * CELLS], v: vec![0.0; 2 * CELLS] };
        for k in 0..CELLS { let (s, b) = (k / NB, k % NB); let n = if tr[s] > 0.02 { vb[b] / power[b] * vs[s] * 2.1 + cliff[b] } else { 1e3 }; let z = if n > 50.0 { 0.0 } else { 1.0 }; o.y[2 * k] = er[k] * z; o.y[2 * k + 1] = ei[k] * z; o.v[2 * k] = n; o.v[2 * k + 1] = n; }
        for s in 0..SY { warp[s] -= d[s]; } self.state = State { hr, hi, g, warp }; self.gaps(); Some(o)
    }
    #[inline(always)]
    fn even(&self, s: usize, b: usize, c: &[f32; NB], q: &[f32; NB], hr: &[f32; NB], hi: &[f32; NB], g: f32) -> (f32, f32) {
        let k = s * NB + b; let (a, e) = (self.zr[k] * c[b] - self.zi[k] * q[b], self.zr[k] * q[b] + self.zi[k] * c[b]); let m = 1.0 / ((hr[b] * hr[b] + hi[b] * hi[b]).max(1e-20) * g); ((a * hr[b] + e * hi[b]) * m, (e * hr[b] - a * hi[b]) * m)
    }
    /// Another look. A guess made from a value has followed some of its noise, so the two agree too well: by the
    /// guess's own variance, which `followed` adds to its size to keep the channel's strength right. `a`, `b`: best guess of every cell; `sure`: how much of it is known (0..1).
    fn again(&mut self, p0: f64, sc: f64, a: &[f32], b: &[f32], sure: &[f32], extra: &[f32; CELLS], bend: bool) -> Values {
        let mut st = self.state.clone(); let torn = self.share.iter().any(|&q| q > 0.0); if torn { let first = self.patch.iter().all(|&p| p == 0.0); self.mend(a, b, &st, first); } self.read(p0, sc, &st.warp); let (mut er, mut ei) = (vec![0f32; CELLS], vec![0f32; CELLS]); let (mut c, mut q) = ([0f32; NB], [0f32; NB]);
        turn(0.0, &mut c, &mut q); for s in 0..SY { for t in 0..NB { let (r, i) = self.even(s, t, &c, &q, &st.hr, &st.hi, st.g[s]); er[s * NB + t] = r; ei[s * NB + t] = i; } }
        // a mended block leans to the guess by the share that was mended: undo that
        if torn { for k in 0..CELLS { let q = self.share[k / NB]; if q > 0.0 && q <= MOSTLY { let g = 1.0 / (1.0 - q); er[k] = a[k] + (er[k] - a[k]) * g; ei[k] = b[k] + (ei[k] - b[k]) * g; } } }
        // how strongly each cell arrived (power): evening it out raises its noise by as much
        let strength = |st: &State| -> Vec<f32> { (0..CELLS).map(|k| (st.hr[k % NB].powi(2) + st.hi[k % NB].powi(2)) * st.g[k / NB].powi(2) + 1e-12).collect() };
        let size: Vec<f32> = (0..CELLS).map(|k| a[k] * a[k] + b[k] * b[k] + self.followed[k]).collect(); let mut moved = [0f32; SY]; let (alone, none): (Vec<f32>, _) = if self.exact { (self.is_pilot.iter().map(|&p| p as u8 as f32).collect(), [0f32; CELLS]) } else { (sure.to_vec(), *extra) }; let mut n = self.noise(a, b, &alone, &none, &er, &ei, &strength(&st));
        static NEAR: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new(); let near = NEAR.get_or_init(|| around(12, |d| (-0.07 * d * d).exp() + 0.02 * (-0.03 * d * d).exp()));
        for _ in 0..if self.exact { 12 } else { 3 } {
            let (mut ds, mut dw, mut gs, mut gw) = ([0f32; SY], [0f32; SY], [0f32; SY], [0f32; SY]);
            for s in 0..SY { let (mut nu, mut de, mut gn, mut gd) = (0f32, 1e-6f32, 0f32, 1e-6f32);
                for t in 0..NB { let k = s * NB + t; let w = sure[k] / n[k]; if w == 0.0 { continue; } let f = (t + B0) as f32 / N as f32 * 2.0 * PI; nu += w * (ei[k] * a[k] - er[k] * b[k]) * f; de += w * size[k] * f * f; gn += w * (er[k] * a[k] + ei[k] * b[k]); gd += w * size[k]; }
                ds[s] = st.warp[s] - moved[s] - (nu / de).clamp(-1.5, 1.5); dw[s] = de; gs[s] = (st.g[s].abs() * (gn / gd).clamp(0.3, 3.0)).ln(); gw[s] = gd; }
            if self.exact { straight(&mut ds, &dw, true); straight(&mut gs, &gw, false); } else { steady(&mut ds, &dw); steady(&mut gs, &gw); }
            for s in 0..SY { let d = st.warp[s] - moved[s] - ds[s]; let g = gs[s].exp() / st.g[s].abs(); moved[s] += d; st.g[s] *= g; turn(d, &mut c, &mut q); for t in 0..NB { let k = s * NB + t; let (x, z) = (er[k] / g, ei[k] / g); er[k] = x * c[t] - z * q[t]; ei[k] = x * q[t] + z * c[t]; } }
            let (mut nr, mut ni, mut nn) = ([0f32; NB], [0f32; NB], [0f32; NB]);
            for t in 0..NB { let mut best = f32::MAX; for s in 0..SY { best = best.min(n[s * NB + t]); } for s in 0..SY { let k = s * NB + t; let w = sure[k] * best / n[k]; nr[t] += w * (er[k] * a[k] + ei[k] * b[k]); ni[t] += w * (ei[k] * a[k] - er[k] * b[k]); nn[t] += w * size[k]; } }
            // exact: not what is left of the curve we had, which kept the kinks of earlier looks, but a new smooth one through all of it
            let (nr, ni, nn) = if self.exact { let (mut hr, mut hi) = ([0f32; NB], [0f32; NB]); for t in 0..NB { let m = 1.0 / (nn[t] + 1e-30); let (x, z) = (nr[t] * m, ni[t] * m); hr[t] = st.hr[t] * x - st.hi[t] * z; hi[t] = st.hr[t] * z + st.hi[t] * x; }
                let (hr, hi) = curve(&hr, &hi, &nn); let (mut x, mut z) = ([0f32; NB], [0f32; NB]); for t in 0..NB { let m = 1.0 / (st.hr[t] * st.hr[t] + st.hi[t] * st.hi[t] + 1e-20); x[t] = (hr[t] * st.hr[t] + hi[t] * st.hi[t]) * m; z[t] = (hi[t] * st.hr[t] - hr[t] * st.hi[t]) * m; } (x, z, [1.0 - 1e-6; NB]) } else { (gather(near, &nr), gather(near, &ni), gather(near, &nn)) }; for t in 0..NB { let m = nn[t] + 1e-6;
                let (x, z) = (nr[t] / m, ni[t] / m); let m = (x * x + z * z).max(0.05); for s in 0..SY { let k = s * NB + t; let (r, i) = (er[k], ei[k]); er[k] = (r * x + i * z) / m; ei[k] = (i * x - r * z) / m; }
                let (r, i) = (st.hr[t], st.hi[t]); st.hr[t] = r * x - i * z; st.hi[t] = r * z + i * x; }
            n = self.noise(a, b, &alone, &none, &er, &ei, &strength(&st));
        }
        let w: Vec<f32> = sure.iter().zip(&n).map(|(s, n)| s / n).collect(); if bend && !self.exact { self.bend.remove(a, b, &w, &mut er, &mut ei); }
        let mut h = strength(&st); if !self.exact { self.follow(a, b, &w, &size, &mut er, &mut ei, &mut h); } n = self.noise(a, b, &alone, &none, &er, &ei, &h);
        for s in 0..SY { st.warp[s] -= moved[s]; } self.state = st;
        let mut o = Values { y: vec![0.0; 2 * CELLS], v: vec![0.0; 2 * CELLS] }; for k in 0..CELLS { let n = n[k].clamp(if self.exact { 1e-12 } else { 1e-8 }, 1e3); o.y[2 * k] = er[k]; o.y[2 * k + 1] = ei[k]; o.v[2 * k] = n; o.v[2 * k + 1] = n; } o
    }
    /// Noise of every cell, from those that are known: a part per tone times a part per block, as it arrived,
    /// so more of it where the cell came in weakly.
    fn noise(&self, a: &[f32], b: &[f32], sure: &[f32], extra: &[f32; CELLS], er: &[f32], ei: &[f32], h: &[f32]) -> Vec<f32> {
        const FEW: f32 = 5.0;      // the fit to the known cells swallows some of their noise: the more, the fewer there are
        static NEAR: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new(); let near = NEAR.get_or_init(|| around(16, |d| (-0.06 * d * d).exp() + 0.01 * (-0.01 * d * d).exp()));
        // r2: what is left over, as it arrived; w: how far a cell is known; full: the same, or 1 where it was guessed from the value itself
        let (mut r2, mut full, mut low) = ([0f32; CELLS], [0f32; CELLS], [0f32; CELLS]); let guessed = self.guessed;
        for k in 0..CELLS { let (x, z) = (er[k] - a[k], ei[k] - b[k]); r2[k] = (0.5 * (x * x + z * z) - extra[k]) * h[k]; full[k] = if guessed && sure[k] > 0.0 { 1.0 } else { sure[k] }; low[k] = extra[k] * h[k]; }
        let mut vb = [1f32; NB]; let mut vs = [1f32; SY]; let row = |x: &[f32], s: usize| -> [f32; NB] { x[s * NB..(s + 1) * NB].try_into().unwrap() };
        // a few blocks may be far worse than the rest (a hole in the sound): start from that, or they spoil the tones' part for all
        for s in 0..SY { let (r, f) = (row(&r2, s), row(&full, s)); let e: f32 = total(|t| f[t] * r[t].max(0.0)); vs[s] = e / (total(|t| f[t]) + 1e-6); } let mid = median(&vs).max(1e-12); for v in vs.iter_mut() { *v = (*v / mid).max(1.0); if *v < 4.0 { *v = 1.0; } }
        let mut n = [0f32; NB]; for s in 0..SY { let w = row(sure, s); for t in 0..NB { n[t] += w[t]; } } let y = gather(near, &n);
        for _ in 0..2 {
            let (mut e, mut least) = ([0f32; NB], [0f32; NB]); for s in 0..SY { let (r, f, w, l) = (row(&r2, s), row(&full, s), row(sure, s), row(&low, s)); let g = 1.0 / vs[s].max(0.3); for t in 0..NB { e[t] += f[t] * r[t] * g; least[t] += w[t] * l[t] * g; } }
            let (x, z) = (gather(near, &e), gather(near, &least)); for t in 0..NB { let y = y[t] + 1e-9; vb[t] = 1.1 * x[t].max(0.03 * z[t]) / y * (1.0 + FEW / y) + 1e-12; }
            let g = vb.map(|v| 1.0 / v); for s in 0..SY { let (r, f, w) = (row(&r2, s), row(&full, s), row(sure, s)); vs[s] = (2.0 + total(|t| f[t] * r[t] * g[t])).max(1.0) / (2.0 + total(|t| w[t])); }
        }
        let mut o = vec![0f32; CELLS]; for s in 0..SY { let (o, h) = (&mut o[s * NB..(s + 1) * NB], row(h, s)); for t in 0..NB { o[t] = vb[t] * vs[s] / h[t] + if self.exact { 1e-12 } else { 1e-9 }; } } o
    }
    /// What is left of the channel's own movement: the known cells around each cell say how it differs there
    /// from the packet's average. How wide "around" is, is whatever foretells the known cells best.
    fn follow(&self, a: &[f32], b: &[f32], weight: &[f32], size: &[f32], er: &mut [f32], ei: &mut [f32], h: &mut [f32]) {
        const WIDTHS: [(f32, &[f32]); 3] = [(1.2, &[1.5, 3.0, 8.0]), (2.5, &[1.5, 3.0, 8.0]), (6.0, &[1.5, 3.0])];     // tones, blocks
        const CALM: f32 = 16.0;
        let mut x = [[0f32; CELLS]; 3]; let mut plain = 0f32;
        for k in 0..CELLS { let q = weight[k]; let (r, i) = (er[k] - a[k], ei[k] - b[k]); x[0][k] = q * (r * a[k] + i * b[k]); x[1][k] = q * (i * a[k] - r * b[k]); x[2][k] = q * size[k]; plain += q * (r * r + i * i); }
        let mut best = 0.97 * plain; let mut kept: Option<[[f32; CELLS]; 3]> = None;
        for (ft, blocks) in WIDTHS {
            let kt: Vec<f32> = (0..=(2.5 * ft) as usize).map(|d| (-0.5 * (d as f32 / ft).powi(2)).exp()).collect(); let mut o = [[0f32; CELLS]; 3];
            for (o, x) in o.iter_mut().zip(&x) { for (o, x) in o.chunks_exact_mut(NB).zip(x.chunks_exact(NB)) { for (d, &k) in kt.iter().enumerate() { for (o, x) in o[d..].iter_mut().zip(x) { *o += k * x; } if d > 0 { for (o, x) in o.iter_mut().zip(&x[d..]) { *o += k * x; } } } } }
            for &fs in blocks {
                let ks: [f32; SY] = std::array::from_fn(|d| (-0.5 * (d as f32 / fs).powi(2)).exp()); let mut p = [[0f32; CELLS]; 3];
                for (p, o) in p.iter_mut().zip(&o) { for (s, p) in p.chunks_exact_mut(NB).enumerate() { for (z, o) in o.chunks_exact(NB).enumerate() { let k = ks[s.abs_diff(z)]; if k < 0.02 { continue; } for (p, o) in p.iter_mut().zip(o) { *p += k * o; } } } }
                let mut left = 0f32; let (r, i, n) = (&p[0], &p[1], &p[2]);
                for s in 0..SY { let mut e = [0f32; NB]; for t in 0..NB { let k = s * NB + t; let d = 1.0 / (n[k] - x[2][k] + CALM); let (u, z) = ((r[k] - x[0][k]) * d, (i[k] - x[1][k]) * d); let (p, q) = (er[k] - a[k] - u * a[k] + z * b[k], ei[k] - b[k] - u * b[k] - z * a[k]); e[t] = weight[k] * (p * p + q * q); } left += total(|t| e[t]); }
                if left < best { best = left; kept = Some(p); }
            }
        }
        if let Some([r, i, n]) = kept { for k in 0..CELLS { let d = 1.0 / (n[k] + CALM); let (x, z) = (1.0 + r[k] * d, i[k] * d); let m = (x * x + z * z).max(0.04); let (p, q) = (er[k], ei[k]); er[k] = (p * x + q * z) / m; ei[k] = (q * x - p * z) / m; h[k] *= m; } }
    }
    /// Try a header at the mean speeds given (next to its own), then at others if none fits well.
    fn guesses(&mut self, a: &[f64], start: f64, scale: f64, up: f64, first: &[f64], best: &mut Option<Guess>) {
        let more = (1..=6).flat_map(|k| [-0.005 * k as f64, 0.005 * k as f64]).map(|c| 1.0 + c); let known = first.len();
        for (i, m) in first.iter().copied().chain(more).enumerate() {
            if i >= known && best.as_ref().map_or(false, |b| b.good > ENOUGH) { return; }
            let q = scale * m; let p = start + 16.0 * (scale - q); self.load(a, p, q, up); let c = (1.0 - 1.0 / m) as f32; let mut warp = [0f32; SY];
            for s in 0..SY { let u = ((288 + s * 272 + 144) as f32 - (MARK_AT as f32 + 16.0) / 2.0) / ((MARK_AT as f32 - 16.0) / 2.0); warp[s] = c * ((MARK_AT as f32 - 16.0) / 4.0) * (u * u - 1.0); }      // the speed at the header, changing evenly to twice as far off at the end
            if let Some(t) = self.track(p, q, warp) { if best.as_ref().map_or(true, |b| t.0 > b.good) { *best = Some(Guess { good: t.0, start: p, scale: q, warp: t.1, trust: t.2, energy: t.3 }); } if t.0 > SURE { return; } }
        }
    }
    /// `start`, `scale`: from the header. In warbling sound the header's speed is not the packet's: the end
    /// mark gives other guesses, the speed may change along the packet, and the pilots say which guess is
    /// right. When none is, there may be a second, stronger copy of the packet in the sound (an echo, a chorus).
    pub fn packet(&mut self, l: &Layout, a: &[f64], start: f64, scale: f64, looks: usize) -> Option<Packet> {
        self.gap.fill(false); self.share = [0.0; SY]; self.patch.fill(0.0); self.followed.fill(0.0); self.guessed = false; self.bend.reset();
        let mut up = polarity(a, start, scale); let mut best: Option<Guess> = None; let marks = end_marks(a, start, scale, up); self.guesses(a, start, scale, up, &marks, &mut best);
        // the header tells which way up the sound is, but it may be damaged or missing
        if best.as_ref().map_or(true, |b| b.good < DOUBTFUL) { let mut other = None; let marks = end_marks(a, start, scale, -up); self.guesses(a, start, scale, -up, &marks, &mut other); if other.as_ref().map_or(0.0, |b| b.good) > best.as_ref().map_or(0.0, |b| b.good) { best = other; up = -up; } }
        if best.as_ref().map_or(true, |b| b.good < DOUBTFUL) { for (p, q) in copies(a, start, scale, up) { self.guesses(a, p, q, up, &[1.0], &mut best); if best.as_ref().map_or(false, |b| b.good > SURE) { break; } } }
                self.gap.fill(false); self.share = [0.0; SY]; self.patch.fill(0.0); let best = best?; let (p0, sc) = (best.start, best.scale); self.load(a, p0, sc, up); self.found = (p0, sc); let mut now = self.first(p0, sc, best.warp, best.trust, best.energy)?; self.bend.reset(); self.straighten(a, up);
        if let Some(meta) = layout::read_details(l, &now.y, &now.v) { return Some(Packet { meta, values: now }); }
        // not clear yet: look again with what the details probably are
        let mut extra = [0f32; CELLS]; for &k in &l.details { extra[k as usize] = ON_TOP; } let (p0, sc) = self.found; let (mut re, mut im, mut sure) = (vec![0f32; CELLS], vec![0f32; CELLS], vec![0f32; CELLS]);
        for _ in 0..looks {
            for k in 0..CELLS { if self.is_pilot[k] { re[k] = self.pv; im[k] = 0.0; sure[k] = 1.0; } else { re[k] = now.y[2 * k] / (1.0 + now.v[2 * k]); im[k] = now.y[2 * k + 1] / (1.0 + now.v[2 * k + 1]); } }
            for &k in &l.details { let k = k as usize; let v = now.v[2 * k]; let t = [2 * k, 2 * k + 1].map(|i| (now.y[i] / (now.v[i] + ON_TOP)).clamp(-20.0, 20.0).tanh()); re[k] = t[0]; im[k] = t[1]; sure[k] = (t[0] * t[0]).min(t[1] * t[1]) * v / (v + ON_TOP); }
            now = self.again(p0, sc, &re, &im, &sure, &extra, false); if let Some(meta) = layout::read_details(l, &now.y, &now.v) { return Some(Packet { meta, values: now }); }
        }
        None
    }
    /// Two clocks that differ, and nothing worse: the timing curve is a straight line. Then that is the packet's speed.
    fn straighten(&mut self, a: &[f64], up: f64) {
        let Some((mean, slope)) = line(&self.state.warp) else { return }; let mid = centre(SY / 2); let left: [f64; SY] = std::array::from_fn(|s| self.state.warp[s] as f64 - mean - slope * (centre(s) - mid));
        let (p0, sc) = self.found; self.found = (p0 + (mean - slope * mid) * sc, sc * (1.0 + slope)); for s in 0..SY { self.state.warp[s] = (left[s] / (1.0 + slope)) as f32; } self.load(a, self.found.0, self.found.1, up);
    }
    /// The last look, to come `back` to when an exact one was no use.
    pub fn keep(&self, p: &Packet) -> (State, Values) { (self.state.clone(), Values { y: p.values.y.clone(), v: p.values.v.clone() }) }
    pub fn back(&mut self, p: &mut Packet, kept: (State, Values)) { self.exact = false; (self.state, p.values) = kept; }
    /// From here on the sound is read exactly. Two steady clocks make the timing curve a straight line; what little it bends is
    /// mostly our own error, and reading along that spreads every tone over its neighbours. So the first exact look takes the line.
    pub fn exactly(&mut self) { self.exact = true; let w = &mut self.state.warp; if let Some((mean, slope)) = line(w) { if (0..SY).all(|s| (w[s] as f64 - mean - slope * (centre(s) - centre(SY / 2))).abs() < 0.02) { for s in 0..SY { w[s] = (mean + slope * (centre(s) - centre(SY / 2))) as f32; } } } }
    /// Is sound missing that can be mended? Then more looks are worth it.
    pub fn torn(&self) -> bool { self.share.iter().any(|&q| q > 0.0 && q <= MOSTLY) }
    /// One more look at the last packet with the best guess of every value, by place. `open`: what the guess
    /// leaves open, squared; negative where the guess was made from the value itself and so followed its noise.
    pub fn better(&mut self, l: &Layout, p: &mut Packet, guess: &[f32], open: &[f32]) {
        let (mut re, mut im, mut sure, mut extra) = (vec![0f32; CELLS], vec![0f32; CELLS], vec![1f32; CELLS], [0f32; CELLS]); for k in 0..CELLS { if self.is_pilot[k] { re[k] = self.pv; } }
        for i in (0..ALL).step_by(2) { let k = l.places[i] as usize / 2; re[k] = guess[i]; im[k] = guess[i + 1]; let e = 0.5 * (open[i] + open[i + 1]); let v = p.values.v[2 * k]; let v = if self.exact { v.min(1e-8) } else { v }; extra[k] = e.max(0.0); self.followed[k] = 2.0 * (-e).max(0.0); sure[k] = if v > GONE { 0.0 } else if e < 0.0 { (1.0 + e / v).max(0.05) } else { v / (v + e) }; if v > GONE { self.followed[k] = 0.0; } }
        // what is left between a value and a guess made from it is only the part of the noise not followed (1 + e / v)
        self.guessed = open.iter().any(|&e| e < 0.0); let (p0, sc) = self.found; p.values = self.again(p0, sc, &re, &im, &sure, &extra, true); self.guessed = false; self.followed.fill(0.0);
    }
}
fn at(a: &[f64], p: f64) -> f64 { let n = a.len(); let p = p.clamp(0.0, (n - 2) as f64); let k = p as usize; a[k] + (a[k + 1] - a[k]) * (p - k as f64) }
/// 1, or -1 when the sound is upside down: from the header word.
fn polarity(a: &[f64], p0: f64, sc: f64) -> f64 { let mut s = 0.0; for (i, h) in header().iter().enumerate() { s += *h as f64 * at(a, p0 + i as f64 * sc); } if s < 0.0 { -1.0 } else { 1.0 } }
/// The packet's mean speed next to its header's, best guess first: by the clearest places for the end mark
/// within 2% of where the header puts it, and by the header alone.
fn end_marks(a: &[f64], p0: f64, sc: f64, up: f64) -> Vec<f64> {
    const REACH: usize = 78; const STEPS: usize = 8 * REACH + 1; const SPAN: usize = STEPS + 128;
    let from = TAIL_MARK as f64 - REACH as f64; let y: Vec<f64> = (0..SPAN).map(|i| at(a, p0 + (from - 4.0 + 0.25 * i as f64) * sc)).collect();
    let e = |k: usize| -> f64 { match k { 4..=7 => 1.0, 8..=15 => -1.0, 16..=21 => 1.0, 22..=27 => -1.0, _ => 0.0 } };
    let mut c = vec![0f64; STEPS]; for i in 0..STEPS { let (mut x, mut n) = (0.0, 1e-9); for k in 4..28 { let v = y[i + 4 * k]; x += v * e(k); n += v * v; } let far = (i as f64 - (STEPS / 2) as f64) / (STEPS / 2) as f64; c[i] = up * x / (24.0 * n).sqrt() * (1.0 - 0.15 * far * far); }
    let mut tops: Vec<usize> = (1..STEPS - 1).filter(|&i| c[i] >= c[i - 1] && c[i] > c[i + 1] && c[i] > 0.5).collect(); tops.sort_by(|&i, &j| c[j].total_cmp(&c[i])); tops.truncate(4);
    let mut o: Vec<f64> = tops.iter().map(|&m| { let d = 0.5 * (c[m - 1] - c[m + 1]) / (c[m - 1] - 2.0 * c[m] + c[m + 1]).min(-1e-9); let end = from + 0.25 * (m as f64 + d); (end - 16.0) / (TAIL_MARK - 16) as f64 }).collect();
    o.push(1.0); o
}
/// Other places near a header where the same header word is, at up to 9% another speed: the clearest three.
fn copies(a: &[f64], p0: f64, sc: f64, up: f64) -> Vec<(f64, f64)> {
    const EACH: usize = 4; let from = -600isize; let to = TAIL_MARK as isize - 1088; let n = ((to - from) as usize) / EACH; let mut all: Vec<(f64, f64, f64)> = vec![]; let h = header(); let points = HEAD / EACH;
    let y: Vec<f32> = (0..n + points * 2).map(|i| { let p = p0 + (from + (i * EACH) as isize) as f64 * sc; (0..4).map(|k| at(a, p + (k as f64 - 1.5) * sc)).sum::<f64>() as f32 * up as f32 / 4.0 }).collect();
    for way in -6..=6 { let m = 1.0 + 0.015 * way as f64; let long = ((HEAD as f64 * m) as usize / EACH).min(points * 2 - 2); let t: Vec<f32> = (0..long).map(|i| { let p = (i * EACH) as f64 / m; let k = (p as usize).min(HEAD - 4); (0..4).map(|j| h[k + j]).sum::<f32>() / 4.0 }).collect(); let e = t.iter().map(|x| x * x).sum::<f32>().sqrt();
        let c: Vec<f32> = (0..n).map(|i| t.iter().zip(&y[i..]).map(|(x, y)| x * y).sum::<f32>() / e).collect();
        for i in 1..n - 1 { if c[i] > c[i - 1] && c[i] >= c[i + 1] && c[i] > 0.0 { all.push((c[i] as f64, p0 + (from + (i * EACH) as isize) as f64 * sc, sc * m)); } } }
    all.sort_by(|x, y| y.0.total_cmp(&x.0)); let mut o: Vec<(f64, f64)> = vec![]; for (_, p, q) in all { if (p - p0).abs() > 24.0 * sc && o.iter().all(|x| (x.0 - p).abs() > 40.0 * sc) { o.push((p, q)); if o.len() == 3 { break; } } } o
}

/// A smooth curve over the tones: at every tone the parabola that fits its surroundings best.
fn curve(x: &[f32; NB], y: &[f32; NB], sure: &[f32; NB]) -> ([f32; NB], [f32; NB]) {
    const FAR: usize = 12; static K: std::sync::OnceLock<Vec<f64>> = std::sync::OnceLock::new(); let k = K.get_or_init(|| (0..=FAR).map(|d| 1.0 - (d as f64 / (FAR + 1) as f64).powi(2)).collect());
    let top = sure.iter().cloned().fold(1e-30, f32::max) as f64; let (mut p, mut q) = ([0f32; NB], [0f32; NB]);
    for t in 0..NB { let (mut m, mut a, mut b) = ([0f64; 5], [0f64; 3], [0f64; 3]);
        for u in t.saturating_sub(FAR)..(t + FAR + 1).min(NB) { let d = (u as f64 - t as f64) / FAR as f64; let w = k[u.abs_diff(t)] * (sure[u] as f64 / top); let mut e = w; for i in 0..5 { m[i] += e; if i < 3 { a[i] += e * x[u] as f64; b[i] += e * y[u] as f64; } e *= d; } }
        // Cramer's rule, only for the height at the tone itself
        let (c0, c1, c2) = (m[2] * m[4] - m[3] * m[3], m[2] * m[3] - m[1] * m[4], m[1] * m[3] - m[2] * m[2]); let det = m[0] * c0 + m[1] * c1 + m[2] * c2; p[t] = ((a[0] * c0 + a[1] * c1 + a[2] * c2) / det) as f32; q[t] = ((b[0] * c0 + b[1] * c1 + b[2] * c2) / det) as f32; }
    (p, q)
}
/// The same for a line that is as clean as the deep bits need it: a steady clock (a straight line) and a steady level (a constant).
fn straight(x: &mut [f32; SY], sure: &[f32; SY], slope: bool) {
    let at = |s: usize| s as f64 - (SY / 2) as f64; let (mut n, mut a, mut b, mut c, mut d) = (0f64, 0f64, 0f64, 0f64, 0f64); for s in 0..SY { let (w, t, y) = (sure[s] as f64, at(s), x[s] as f64); n += w; a += w * t; b += w * t * t; c += w * y; d += w * t * y; }
    let k = if slope { (n * d - a * c) / (n * b - a * a).max(1e-30) } else { 0.0 }; let m = (c - k * a) / n; for s in 0..SY { x[s] = (m + k * at(s)) as f32; }
}
/// A curve over the blocks, each point as sure as `sure` says: what a smooth curve does not explain is kept only
/// as far as it is more than the points' own noise.
fn steady(x: &mut [f32; SY], sure: &[f32; SY]) {
    const P: usize = if SY > 4 { 4 } else { 2 }; const DOUBT: f64 = 1.5; let base = |s: usize| { let half = (SY - 1) as f64 / 2.0; let t = (s as f64 - half) / half; [1.0, t, 1.5 * t * t - 0.5, 2.5 * t * t * t - 1.5 * t] };
    let mut m = [[0f64; P + 1]; P]; for s in 0..SY { let b = base(s); let w = sure[s] as f64; for i in 0..P { for j in 0..P { m[i][j] += w * b[i] * b[j]; } m[i][P] += w * b[i] * x[s] as f64; } }
    for i in 0..P { m[i][i] += 1e-6 * (m[0][0] + 1e-9); } for i in 0..P { let d = m[i][i]; for j in i..=P { m[i][j] /= d; } for k in 0..P { if k != i { let f = m[k][i]; for j in i..=P { m[k][j] -= f * m[i][j]; } } } }
    let fit: [f64; SY] = std::array::from_fn(|s| { let b = base(s); (0..P).map(|i| m[i][P] * b[i]).sum() }); let left = (0..SY).map(|s| sure[s] as f64 * (x[s] as f64 - fit[s]).powi(2)).sum::<f64>(); let all = sure.iter().map(|&w| w as f64).sum::<f64>();
    let extra = ((left - DOUBT * (SY - P) as f64) / (all * (SY - P) as f64 / SY as f64)).max(0.0);     // variance beyond the noise
    for s in 0..SY { let k = extra / (extra + DOUBT / sure[s] as f64); x[s] = (fit[s] + k * (x[s] as f64 - fit[s])) as f32; }
}
