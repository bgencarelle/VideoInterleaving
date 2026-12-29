//! Receiver for one packet: audio samples in, details and picture values out. Uses nothing but the packet.
//!
//! 1. `first`: timing, level and channel from the pilots alone.
//! 2. `again`: the same once more with everything that is known by now (the details) serving as pilots, and now also following a channel that changes inside
//!    the packet: warble, chorus, level pumping.
//! There is no point at which it gives up on a poor packet: poor values only come with a larger noise figure.
use crate::bend::Bend;
use crate::format::*;
use crate::levels::{self, Layout};
use crate::sharp::{FIRST, WIDTH};
use std::f32::consts::PI;
const EY: f32 = 8.0;

type Plane = [f32; CELLS];
pub struct Rx {
    pilot: Vec<Vec<usize>>,          // per block: pilot tones
    is_pilot: Vec<bool>,
    twr: Vec<f32>, twi: Vec<f32>,    // per cell: undo the reference turn and the early read
    cs: Vec<f32>, sn: Vec<f32>,      // NB x 256
    pv: f32,
    // work space
    co: Vec<f32>, x: Vec<f32>, zr: Box<Plane>, zi: Box<Plane>, origin: f64, passes: usize, bend: Bend, state: State, pub found: (f64, f64),
}
/// How well the pilots fit a guess of a packet's timing (`track`): no need to look further; good enough not to
/// try other speeds; so poor that this may be the wrong copy of the packet.
const SURE: f32 = 0.85;
const ENOUGH: f32 = 0.75;
const DOUBTFUL: f32 = 0.7;
struct Guess { good: f32, start: f64, scale: f64, warp: [f32; SY], trust: [f32; SY], energy: [f32; SY] }
/// What is known of the channel: per tone, per block, and the timing curve.
#[derive(Clone)]
struct State { hr: [f32; NB], hi: [f32; NB], g: [f32; SY], warp: [f32; SY] }
/// A packet's values, two for every cell, evened out, and how noisy each is.
pub struct Values { pub y: Vec<f32>, pub v: Vec<f32> }
pub struct Packet { pub meta: Vec<u8>, pub zone: usize, pub bands: Vec<u8>, pub values: Values, details: Vec<u8> }

fn median(v: &[f32]) -> f32 { let mut a = v.to_vec(); let n = a.len(); a.sort_unstable_by(|x, y| x.total_cmp(y)); if n % 2 == 1 { a[n / 2] } else { 0.5 * (a[n / 2] + a[n / 2 - 1]) } }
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
    /// Values and their noise in the order of the layout's places. Of the details' places only what is on top of
    /// the detail, counted from the sharp layer's first spots.
    pub fn look(&self, l: &Layout) -> (Vec<f32>, Vec<f32>) {
        let mut d = vec![0f32; 2 * CELLS]; levels::details_values(l, &self.details, &mut d); l.places.iter().enumerate().map(|(i, &k)| { let k = k as usize; (self.values.y[k] + if i < levels::PLACES { 0.0 } else { FIRST - d[k] }, self.values.v[k]) }).unzip()
    }
}
impl Rx {
    pub fn new(f: &Format) -> Rx {
        let (mut twr, mut twi) = (vec![0f32; CELLS], vec![0f32; CELLS]);
        for k in 0..CELLS { let (s, c) = (2.0 * PI * (k % NB + B0) as f32 / N as f32 * EY).sin_cos(); twr[k] = c * f.turn_re[k] + s * f.turn_im[k]; twi[k] = s * f.turn_re[k] - c * f.turn_im[k]; }
        Rx { pilot: (0..SY).map(|s| (0..NB).filter(|b| f.pilot[s * NB + b]).collect()).collect(), is_pilot: f.pilot.clone(), twr, twi, cs: f.cos.clone(), sn: f.sin.clone(),
            pv: PILOT, co: vec![], x: vec![0.0; SY * N], zr: Box::new([0.0; CELLS]), zi: Box::new([0.0; CELLS]), origin: 0.0, passes: 2, bend: Bend::new(f),
            state: State { hr: [1.0; NB], hi: [0.0; NB], g: [1.0; SY], warp: [0.0; SY] }, found: (0.0, 1.0) }
    }
    /// Spline coefficients of this packet's stretch of audio.
    fn load(&mut self, a: &[f64], p0: f64, sc: f64, up: f64) {
        let lo = (p0 + 200.0 * sc) as isize - 40; let hi = (p0 + 3900.0 * sc) as isize + 48; let n = (hi - lo) as usize;
        self.origin = lo as f64; let mut c = vec![0f64; n];
        for i in 0..n { let k = lo + i as isize; if k >= 0 && (k as usize) < a.len() { c[i] = up * a[k as usize]; } }
        for z in [-0.430_575_347_099_973_f64, -0.043_096_288_203_264_4] {
            let g = (1.0 - z) * (1.0 - 1.0 / z); for v in c.iter_mut() { *v *= g; }
            for i in 1..n { c[i] += z * c[i - 1]; }
            c[n - 1] = z / (z * z - 1.0) * (c[n - 1] + z * c[n - 2]);
            for i in (0..n - 1).rev() { c[i] = z * (c[i + 1] - c[i]); }
        }
        self.co.clear(); self.co.extend(c.iter().map(|&v| v as f32));
    }
    /// Read all 13 blocks along the timing curve and take them to tones.
    fn read(&mut self, p0: f64, sc: f64, warp: &[f32; SY]) {
        // smooth curve through the block centres, zero at both ends of the packet
        const K: usize = SY + 2; let mut kx = [0f64; K]; let mut ky = [0f64; K]; kx[0] = 16.0; kx[K - 1] = 3892.0;
        for s in 0..SY { kx[s + 1] = (288 + s * 272 + 16 + 128) as f64; ky[s + 1] = warp[s] as f64; }
        let mut m = [0f64; K]; let mut u = [0f64; K];
        for i in 1..K - 1 { let sg = (kx[i] - kx[i - 1]) / (kx[i + 1] - kx[i - 1]); let p = sg * m[i - 1] + 2.0; m[i] = (sg - 1.0) / p;
            let d = (ky[i + 1] - ky[i]) / (kx[i + 1] - kx[i]) - (ky[i] - ky[i - 1]) / (kx[i] - kx[i - 1]); u[i] = (6.0 * d / (kx[i + 1] - kx[i - 1]) - sg * u[i - 1]) / p; }
        m[K - 1] = 0.0; for i in (0..K - 1).rev() { m[i] = m[i] * m[i + 1] + u[i]; }
        let n = self.co.len() as isize;
        for s in 0..SY { let first = (288 + s * 272 + 16) as f64 - EY as f64; let cut = ((kx[s + 1] - first).ceil() as usize).min(N); let mut pos = [0f64; N];
            for (k, a, b) in [(s, 0, cut), (s + 1, cut, N)] { let h = kx[k + 1] - kx[k]; let hi = 1.0 / h; let (y0, y1, m0, m1, x1, h6) = (ky[k], ky[k + 1], m[k], m[k + 1], kx[k + 1], h * h / 6.0); let base = p0 - self.origin;
                for t in a..b { let g = first + t as f64; let a = (x1 - g) * hi; let b = 1.0 - a; pos[t] = base + (g + a * y0 + b * y1 + (a * (a * a - 1.0) * m0 + b * (b * b - 1.0) * m1) * h6) * sc; } }
            if pos[0] < 3.0 || pos[N - 1] as isize + 4 > n { self.x[s * N..(s + 1) * N].fill(0.0); continue; }
            let mut w = [[0f32; N]; 6]; let mut ix = [0i32; N]; let mut f = [0f32; N]; for t in 0..N { ix[t] = pos[t] as i32; f[t] = (pos[t] - ix[t] as f64) as f32; }
            for t in 0..N { let f = f[t]; let e = 1.0 - f; let (f2, e2) = (f * f, e * e); w[0][t] = e2 * e2 * e * (1.0 / 120.0); w[5][t] = f2 * f2 * f * (1.0 / 120.0);
                w[2][t] = 0.55 + f2 * (-0.5 + f2 * (0.25 - f * (1.0 / 12.0))); w[3][t] = 0.55 + e2 * (-0.5 + e2 * (0.25 - e * (1.0 / 12.0)));
                let g = 1.0 + f; w[1][t] = 0.425 + g * (0.625 + g * (-1.75 + g * (1.25 + g * (-0.375 + g * (1.0 / 24.0))))); let g = 1.0 + e; w[4][t] = 0.425 + g * (0.625 + g * (-1.75 + g * (1.25 + g * (-0.375 + g * (1.0 / 24.0))))); }
            let co = &self.co[..]; let x = &mut self.x[s * N..(s + 1) * N]; for t in 0..N { let c = &co[ix[t] as usize - 2..ix[t] as usize + 4]; x[t] = c[0] * w[0][t] + c[1] * w[1][t] + c[2] * w[2][t] + c[3] * w[3][t] + c[4] * w[4][t] + c[5] * w[5][t]; } }
        const H: usize = N / 2;
        for s in 0..SY { let x = &self.x[s * N..(s + 1) * N]; let (mut ev, mut od) = ([0f32; H], [0f32; H]); for t in 1..H { ev[t] = x[t] + x[N - t]; od[t] = x[t] - x[N - t]; } ev[0] = x[0];
            for b in 0..NB { let (c, q) = (&self.cs[b * N..b * N + H], &self.sn[b * N..b * N + H]); let mut re = [0f32; 16]; let mut im = [0f32; 16];
                for (((xx, dd), cc), qq) in ev.chunks_exact(16).zip(od.chunks_exact(16)).zip(c.chunks_exact(16)).zip(q.chunks_exact(16)) { for j in 0..16 { re[j] += xx[j] * cc[j]; im[j] -= dd[j] * qq[j]; } }
                let r = re.iter().sum::<f32>() + if (b + B0) % 2 == 0 { x[H] } else { -x[H] }; let i = im.iter().sum::<f32>(); let k = s * NB + b;
                self.zr[k] = r * self.twr[k] - i * self.twi[k]; self.zi[k] = r * self.twi[k] + i * self.twr[k]; } }
    }
    /// The timing curve from the pilots, and how well they agree with it (1: perfectly).
    fn track(&mut self, p0: f64, sc: f64, mut warp: [f32; SY]) -> Option<(f32, [f32; SY], [f32; SY], [f32; SY])> {
        self.read(p0, sc, &warp);
        let mut en = [0f32; SY]; for s in 0..SY { for b in 0..NB { let k = s * NB + b; en[s] += self.zr[k] * self.zr[k] + self.zi[k] * self.zi[k]; } en[s] /= NB as f32; }
        let me = median(&en); let mut tr = [0f32; SY]; for s in 0..SY { tr[s] = if en[s] > 0.3 * me { 1.0 } else { 0.0 }; }
        if tr.iter().sum::<f32>() < 5.0 { return None; }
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
        let (mut hr, mut hi) = ([0f32; NB], [0f32; NB]); let mut d = [0f32; SY]; let mut g = [1f32; SY]; let (mut c, mut q) = ([0f32; NB], [0f32; NB]);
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
                            for j in b_ + 1..b { let t = (j - b_) as f32 / (b - b_) as f32; let (sn, cs) = (a_ + (a - a_) * t).sin_cos(); let mm = m_ + (m - m_) * t; hr[j] = mm * cs; hi[j] = mm * sn; } } }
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
                        for &b in &self.pilot[s] { let (r, i) = self.even(s, b, &c, &q, &hr, &hi, g[s]); e[s] += (r - self.pv) * (r - self.pv) + i * i; } e[s] /= 2.0 * self.pilot[s].len() as f32; }
                    let md = median(&e) + 1e-6; for s in 0..SY { tr[s] = if en[s] > 0.3 * me && e[s] < (12.0 * md).max(0.02) { 1.0 / (1.0 + e[s] / md) } else { 0.0 }; }
                    if tr.iter().filter(|&&t| t > 0.02).count() < 5 { return None; } } }
            if ps + 1 < self.passes { for s in 0..SY { warp[s] -= d[s]; } } }
        // noise per tone, spread smoothly from the pilots, and per block
        let mut nr = [0f32; NB]; let mut nn = [0f32; NB]; let mut r2 = vec![0f32; CELLS]; let mut er = vec![0f32; CELLS]; let mut ei = vec![0f32; CELLS];
        for s in 0..SY { turn(d[s], &mut c, &mut q); for b in 0..NB { let (r, i) = self.even(s, b, &c, &q, &hr, &hi, g[s]); let k = s * NB + b; er[k] = r; ei[k] = i;
            if self.is_pilot[k] { r2[k] = ((r - self.pv) * (r - self.pv) + i * i) / 2.0; if tr[s] > 0.02 { nr[b] += r2[k]; nn[b] += 1.0; } } } }
        let mut vb = [0f32; NB]; for b in 0..NB { let (mut a, mut w) = (0f32, 1e-30f32); for p in 0..NB { if nn[p] > 0.0 { let z = (b as f32 - p as f32) / 4.0; let e = (-0.5 * z * z).exp(); a += e * nr[p]; w += e * nn[p]; } } vb[b] = a / w; }
        let mut vs = [0f32; SY]; for s in 0..SY { for &b in &self.pilot[s] { vs[s] += r2[s * NB + b] / vb[b].max(1e-9); } vs[s] = 0.5 + 0.5 * (vs[s] / self.pilot[s].len() as f32).max(0.2); }
        let mut o = Values { y: vec![0.0; 2 * CELLS], v: vec![0.0; 2 * CELLS] };
        for k in 0..CELLS { let (s, b) = (k / NB, k % NB); let n = if tr[s] > 0.02 { vb[b] * vs[s] * 1.15 } else { 1e3 }; let z = if n > 50.0 { 0.0 } else { 1.0 }; o.y[2 * k] = er[k] * z; o.y[2 * k + 1] = ei[k] * z; o.v[2 * k] = n; o.v[2 * k + 1] = n; }
        for s in 0..SY { warp[s] -= d[s]; } self.state = State { hr, hi, g, warp }; Some(o)
    }
    #[inline(always)]
    fn even(&self, s: usize, b: usize, c: &[f32; NB], q: &[f32; NB], hr: &[f32; NB], hi: &[f32; NB], g: f32) -> (f32, f32) {
        let k = s * NB + b; let (a, e) = (self.zr[k] * c[b] - self.zi[k] * q[b], self.zr[k] * q[b] + self.zi[k] * c[b]); let m = 1.0 / ((hr[b] * hr[b] + hi[b] * hi[b]).max(1e-20) * g); ((a * hr[b] + e * hi[b]) * m, (e * hr[b] - a * hi[b]) * m)
    }
    /// Another look. `a`, `b`: best guess of every cell; `sure`: how much of it is known (0..1).
    fn again(&mut self, p0: f64, sc: f64, a: &[f32], b: &[f32], sure: &[f32], extra: &[f32; CELLS], bend: bool) -> Values {
        let mut st = self.state.clone(); self.read(p0, sc, &st.warp); let (mut er, mut ei) = (vec![0f32; CELLS], vec![0f32; CELLS]); let (mut c, mut q) = ([0f32; NB], [0f32; NB]);
        turn(0.0, &mut c, &mut q); for s in 0..SY { for t in 0..NB { let (r, i) = self.even(s, t, &c, &q, &st.hr, &st.hi, st.g[s]); er[s * NB + t] = r; ei[s * NB + t] = i; } }
        // how strongly each cell arrived (power): evening it out raises its noise by as much
        let strength = |st: &State| -> Vec<f32> { (0..CELLS).map(|k| (st.hr[k % NB].powi(2) + st.hi[k % NB].powi(2)) * st.g[k / NB].powi(2) + 1e-12).collect() };
        let size: Vec<f32> = (0..CELLS).map(|k| a[k] * a[k] + b[k] * b[k]).collect(); let mut moved = [0f32; SY]; let mut n = self.noise(a, b, sure, extra, &er, &ei, &strength(&st));
        for _ in 0..3 {
            let (mut ds, mut dw, mut gs, mut gw) = ([0f32; SY], [0f32; SY], [0f32; SY], [0f32; SY]);
            for s in 0..SY { let (mut nu, mut de, mut gn, mut gd) = (0f32, 1e-6f32, 0f32, 1e-6f32);
                for t in 0..NB { let k = s * NB + t; let w = sure[k] / n[k]; if w == 0.0 { continue; } let f = (t + B0) as f32 / N as f32 * 2.0 * PI; nu += w * (ei[k] * a[k] - er[k] * b[k]) * f; de += w * size[k] * f * f; gn += w * (er[k] * a[k] + ei[k] * b[k]); gd += w * size[k]; }
                ds[s] = st.warp[s] - moved[s] - (nu / de).clamp(-1.5, 1.5); dw[s] = de; gs[s] = (st.g[s].abs() * (gn / gd).clamp(0.3, 3.0)).ln(); gw[s] = gd; }
            steady(&mut ds, &dw); steady(&mut gs, &gw);
            for s in 0..SY { let d = st.warp[s] - moved[s] - ds[s]; let g = gs[s].exp() / st.g[s].abs(); moved[s] += d; st.g[s] *= g; turn(d, &mut c, &mut q); for t in 0..NB { let k = s * NB + t; let (x, z) = (er[k] / g, ei[k] / g); er[k] = x * c[t] - z * q[t]; ei[k] = x * q[t] + z * c[t]; } }
            let (mut nr, mut ni, mut nn) = ([0f32; NB], [0f32; NB], [0f32; NB]);
            for t in 0..NB { let mut best = f32::MAX; for s in 0..SY { best = best.min(n[s * NB + t]); } for s in 0..SY { let k = s * NB + t; let w = sure[k] * best / n[k]; nr[t] += w * (er[k] * a[k] + ei[k] * b[k]); ni[t] += w * (ei[k] * a[k] - er[k] * b[k]); nn[t] += w * size[k]; } }
            for t in 0..NB { let (mut x, mut z, mut m) = (0f32, 0f32, 1e-6f32); for j in t.saturating_sub(12)..(t + 13).min(NB) { let d = j as f32 - t as f32; let w = (-0.07 * d * d).exp() + 0.02 * (-0.03 * d * d).exp(); x += w * nr[j]; z += w * ni[j]; m += w * nn[j]; }
                let (x, z) = (x / m, z / m); let m = (x * x + z * z).max(0.05); for s in 0..SY { let k = s * NB + t; let (r, i) = (er[k], ei[k]); er[k] = (r * x + i * z) / m; ei[k] = (i * x - r * z) / m; }
                let (r, i) = (st.hr[t], st.hi[t]); st.hr[t] = r * x - i * z; st.hi[t] = r * z + i * x; }
            n = self.noise(a, b, sure, extra, &er, &ei, &strength(&st));
        }
        let w: Vec<f32> = sure.iter().zip(&n).map(|(s, n)| s / n).collect(); if bend { self.bend.remove(a, b, &w, &mut er, &mut ei); }
        let mut h = strength(&st); self.follow(a, b, &w, &size, &mut er, &mut ei, &mut h); n = self.noise(a, b, sure, extra, &er, &ei, &h);
        for s in 0..SY { st.warp[s] -= moved[s]; } self.state = st;
        let mut o = Values { y: vec![0.0; 2 * CELLS], v: vec![0.0; 2 * CELLS] }; for k in 0..CELLS { let n = n[k].clamp(1e-5, 1e3); o.y[2 * k] = er[k]; o.y[2 * k + 1] = ei[k]; o.v[2 * k] = n; o.v[2 * k + 1] = n; } o
    }
    /// Noise of every cell, from those that are known: a part per tone times a part per block, as it arrived,
    /// so more of it where the cell came in weakly.
    fn noise(&self, a: &[f32], b: &[f32], sure: &[f32], extra: &[f32; CELLS], er: &[f32], ei: &[f32], h: &[f32]) -> Vec<f32> {
        const FEW: f32 = 5.0;      // the fit to the known cells swallows some of their noise: the more, the fewer there are
        let r2: Vec<f32> = (0..CELLS).map(|k| { let (x, z) = (er[k] - a[k], ei[k] - b[k]); (0.5 * (x * x + z * z) - extra[k]) * h[k] }).collect(); let mut vb = [1f32; NB]; let mut vs = [1f32; SY];
        for _ in 0..2 {
            let (mut e, mut n, mut least) = ([0f32; NB], [0f32; NB], [0f32; NB]); for k in 0..CELLS { let w = sure[k] / vs[k / NB].max(0.3); e[k % NB] += w * r2[k]; n[k % NB] += sure[k]; least[k % NB] += w * extra[k] * h[k]; }
            for t in 0..NB { let (mut x, mut y, mut z) = (0f32, 1e-9f32, 0f32); for j in t.saturating_sub(16)..(t + 17).min(NB) { let d = j as f32 - t as f32; let w = (-0.06 * d * d).exp() + 0.01 * (-0.01 * d * d).exp(); x += w * e[j]; y += w * n[j]; z += w * least[j]; } vb[t] = 1.1 * x.max(0.1 * z) / y * (1.0 + FEW / y) + 1e-12; }
            for s in 0..SY { let (mut x, mut y) = (2f32, 2f32); for t in 0..NB { let k = s * NB + t; x += sure[k] * r2[k] / vb[t]; y += sure[k]; } vs[s] = x.max(1.0) / y; }
        }
        (0..CELLS).map(|k| vb[k % NB] * vs[k / NB] / h[k] + 1e-6).collect()
    }
    /// What is left of the channel's own movement: the known cells around each cell say how it differs there
    /// from the packet's average. How wide "around" is, is whatever foretells the known cells best.
    fn follow(&self, a: &[f32], b: &[f32], weight: &[f32], size: &[f32], er: &mut [f32], ei: &mut [f32], h: &mut [f32]) {
        const WIDTHS: [(f32, f32); 8] = [(1.2, 1.5), (1.2, 3.0), (2.5, 1.5), (2.5, 3.0), (6.0, 1.5), (6.0, 3.0), (1.2, 8.0), (2.5, 8.0)];     // tones, blocks
        const CALM: f32 = 16.0;
        let (mut xr, mut xi, mut w) = (vec![0f32; CELLS], vec![0f32; CELLS], vec![0f32; CELLS]); let mut plain = 0f32;
        for k in 0..CELLS { let q = weight[k]; let (r, i) = (er[k] - a[k], ei[k] - b[k]); xr[k] = q * (r * a[k] + i * b[k]); xi[k] = q * (i * a[k] - r * b[k]); w[k] = q * size[k]; plain += q * (r * r + i * i); }
        let mut best = (0.97 * plain, None);
        for (ft, fs) in WIDTHS {
            let kt: Vec<f32> = (0..=(2.5 * ft) as usize).map(|d| (-0.5 * (d as f32 / ft).powi(2)).exp()).collect(); let ks: Vec<f32> = (0..SY).map(|d| (-0.5 * (d as f32 / fs).powi(2)).exp()).collect();
            let along = |x: &[f32]| -> Vec<f32> { let mut o = vec![0f32; CELLS]; for s in 0..SY { let (o, x) = (&mut o[s * NB..(s + 1) * NB], &x[s * NB..(s + 1) * NB]); for (d, &k) in kt.iter().enumerate() { for t in d..NB { o[t] += k * x[t - d]; } if d > 0 { for t in 0..NB - d { o[t] += k * x[t + d]; } } } }
                let mut p = vec![0f32; CELLS]; for s in 0..SY { for z in 0..SY { let k = ks[s.abs_diff(z)]; if k < 0.02 { continue; } for (p, o) in p[s * NB..(s + 1) * NB].iter_mut().zip(&o[z * NB..(z + 1) * NB]) { *p += k * o; } } } p };
            let (r, i, n) = (along(&xr), along(&xi), along(&w)); let mut left = 0f32;
            for k in 0..CELLS { if weight[k] == 0.0 { continue; } let d = n[k] - w[k] + CALM; let (x, z) = ((r[k] - xr[k]) / d, (i[k] - xi[k]) / d); let (p, q) = (er[k] - a[k] - x * a[k] + z * b[k], ei[k] - b[k] - x * b[k] - z * a[k]); left += weight[k] * (p * p + q * q); }
            if left < best.0 { best = (left, Some((r, i, n))); }
        }
        if let Some((r, i, n)) = best.1 { for k in 0..CELLS { let (x, z) = (1.0 + r[k] / (n[k] + CALM), i[k] / (n[k] + CALM)); let m = (x * x + z * z).max(0.04); let (p, q) = (er[k], ei[k]); er[k] = (p * x + q * z) / m; ei[k] = (q * x - p * z) / m; h[k] *= m; } }
    }
    /// Try a header at the mean speeds given (next to its own), then at others if none fits well.
    fn guesses(&mut self, a: &[f64], start: f64, scale: f64, up: f64, first: &[f64], best: &mut Option<Guess>) {
        let more = (1..=6).flat_map(|k| [-0.005 * k as f64, 0.005 * k as f64]).map(|c| 1.0 + c); let known = first.len();
        for (i, m) in first.iter().copied().chain(more).enumerate() {
            if i >= known && best.as_ref().map_or(false, |b| b.good > ENOUGH) { return; }
            let q = scale * m; let p = start + 16.0 * (scale - q); self.load(a, p, q, up); let c = (1.0 - 1.0 / m) as f32; let mut warp = [0f32; SY];
            for s in 0..SY { let u = ((288 + s * 272 + 144) as f32 - 1954.0) / 1938.0; warp[s] = c * 969.0 * (u * u - 1.0); }      // the speed at the header, changing evenly to twice as far off at the end
            if let Some(t) = self.track(p, q, warp) { if best.as_ref().map_or(true, |b| t.0 > b.good) { *best = Some(Guess { good: t.0, start: p, scale: q, warp: t.1, trust: t.2, energy: t.3 }); } if t.0 > SURE { return; } }
        }
    }
    /// `start`, `scale`: from the header. In warbling sound the header's speed is not the packet's: the end
    /// mark gives other guesses, the speed may change along the packet, and the pilots say which guess is
    /// right. When none is, there may be a second, stronger copy of the packet in the sound (an echo, a chorus).
    pub fn packet(&mut self, l: &Layout, a: &[f64], start: f64, scale: f64, looks: usize) -> Option<Packet> {
        let up = polarity(a, start, scale); let mut best: Option<Guess> = None; let marks = end_marks(a, start, scale); self.guesses(a, start, scale, up, &marks, &mut best);
        if best.as_ref().map_or(true, |b| b.good < DOUBTFUL) { for (p, q) in copies(a, start, scale, up) { self.guesses(a, p, q, up, &[1.0], &mut best); if best.as_ref().map_or(false, |b| b.good > SURE) { break; } } }
        let best = best?; let (p0, sc) = (best.start, best.scale); self.load(a, p0, sc, up); self.found = (p0, sc); let mut now = self.first(p0, sc, best.warp, best.trust, best.energy)?; self.bend.reset(); let mut found = levels::read_details(l, &now.y, &now.v);
        let mut sent = vec![0f32; 2 * CELLS]; let mut trust = vec![0f32; 2 * CELLS]; let mut extra = [0f32; CELLS]; for &k in &l.details { extra[k as usize] = WIDTH * WIDTH / 12.0; } let (mut re, mut im, mut sure) = (vec![0f32; CELLS], vec![0f32; CELLS], vec![0f32; CELLS]);
        for look in 0..looks {
            if look > 1 && found.is_none() { break; }
            for (s, (y, v)) in sent.iter_mut().zip(now.y.iter().zip(&now.v)) { *s = y / (1.0 + v); }
            for &k in &l.details { for k in [2 * k as usize, 2 * k as usize + 1] { sent[k] = (now.y[k] / now.v[k].max(0.02)).clamp(-20.0, 20.0).tanh(); trust[k] = sent[k] * sent[k]; } }
            if let Some(d) = &found { levels::details_values(l, &d.3, &mut sent); for &k in &l.details { trust[2 * k as usize] = 1.0; trust[2 * k as usize + 1] = 1.0; } }
            for k in 0..CELLS { if self.is_pilot[k] { re[k] = self.pv; im[k] = 0.0; sure[k] = 1.0; } else { re[k] = sent[2 * k]; im[k] = sent[2 * k + 1]; let v = now.v[2 * k]; sure[k] = trust[2 * k].min(trust[2 * k + 1]) * v / (v + extra[k]); } }
            now = self.again(p0, sc, &re, &im, &sure, &extra, found.is_some() && look > 0); if found.is_none() { found = levels::read_details(l, &now.y, &now.v); }
        }
        let d = found?; Some(Packet { meta: d.0, zone: d.1, bands: d.2, values: now, details: d.3 })
    }
    /// One more look at the last packet, when most of what was sent is known: values by place, and how far
    /// (squared) each may be off.
    pub fn better(&mut self, l: &Layout, p: &mut Packet, known: &[f32], off: &[f32]) {
        const OPEN: f32 = 0.1;      // further off than this is not known at all: then the best guess, for rebuilding the wave
        let mut sent = vec![0f32; 2 * CELLS]; levels::details_values(l, &p.details, &mut sent); let mut open = vec![0f32; 2 * CELLS]; for (i, ((&k, &x), &o)) in l.places.iter().zip(known).zip(off).enumerate() { let k = k as usize; if i >= levels::PLACES { sent[k] += x - FIRST; open[k] = o; continue; } sent[k] = if o > OPEN { p.values.y[k] / (1.0 + p.values.v[k]) } else { x }; open[k] = o; }
        let (mut re, mut im, mut sure, mut extra) = (vec![0f32; CELLS], vec![0f32; CELLS], vec![1f32; CELLS], [0f32; CELLS]);
        for k in 0..CELLS { if self.is_pilot[k] { re[k] = self.pv; continue; } re[k] = sent[2 * k]; im[k] = sent[2 * k + 1]; let e = 0.5 * (open[2 * k] + open[2 * k + 1]); let v = p.values.v[2 * k]; extra[k] = e; sure[k] = if e > OPEN { 0.0 } else { v / (v + e) }; }
        let (p0, sc) = self.found; p.values = self.again(p0, sc, &re, &im, &sure, &extra, true);
    }
}
fn at(a: &[f64], p: f64) -> f64 { let n = a.len(); let p = p.clamp(0.0, (n - 2) as f64); let k = p as usize; a[k] + (a[k + 1] - a[k]) * (p - k as f64) }
/// 1, or -1 when the sound is upside down: from the header word.
fn polarity(a: &[f64], p0: f64, sc: f64) -> f64 { let mut s = 0.0; for (i, h) in header().iter().enumerate() { s += *h as f64 * at(a, p0 + i as f64 * sc); } if s < 0.0 { -1.0 } else { 1.0 } }
/// The packet's mean speed next to its header's, best guess first: by the clearest places for the end mark
/// within 2% of where the header puts it, and by the header alone.
fn end_marks(a: &[f64], p0: f64, sc: f64) -> Vec<f64> {
    const REACH: usize = 78; const STEPS: usize = 8 * REACH + 1; const SPAN: usize = STEPS + 128;
    let from = TAIL_MARK as f64 - REACH as f64; let y: Vec<f64> = (0..SPAN).map(|i| at(a, p0 + (from - 4.0 + 0.25 * i as f64) * sc)).collect();
    let e = |k: usize| -> f64 { match k { 4..=7 => 1.0, 8..=15 => -1.0, 16..=21 => 1.0, 22..=27 => -1.0, _ => 0.0 } }; let up = polarity(a, p0, sc);
    let mut c = vec![0f64; STEPS]; for i in 0..STEPS { let (mut x, mut n) = (0.0, 1e-9); for k in 4..28 { let v = y[i + 4 * k]; x += v * e(k); n += v * v; } let far = (i as f64 - (STEPS / 2) as f64) / (STEPS / 2) as f64; c[i] = up * x / (24.0 * n).sqrt() * (1.0 - 0.15 * far * far); }
    let mut tops: Vec<usize> = (1..STEPS - 1).filter(|&i| c[i] >= c[i - 1] && c[i] > c[i + 1] && c[i] > 0.5).collect(); tops.sort_by(|&i, &j| c[j].total_cmp(&c[i])); tops.truncate(4);
    let mut o: Vec<f64> = tops.iter().map(|&m| { let d = 0.5 * (c[m - 1] - c[m + 1]) / (c[m - 1] - 2.0 * c[m] + c[m + 1]).min(-1e-9); let end = from + 0.25 * (m as f64 + d); (end - 16.0) / (TAIL_MARK - 16) as f64 }).collect();
    o.push(1.0); o
}
/// Other places near a header where the same header word is, at up to 9% another speed: the clearest three.
fn copies(a: &[f64], p0: f64, sc: f64, up: f64) -> Vec<(f64, f64)> {
    const EACH: usize = 4; let from = -600isize; let to = 2800isize; let n = ((to - from) as usize) / EACH; let mut all: Vec<(f64, f64, f64)> = vec![]; let h = header(); let points = HEAD / EACH;
    let y: Vec<f32> = (0..n + points * 2).map(|i| { let p = p0 + (from + (i * EACH) as isize) as f64 * sc; (0..4).map(|k| at(a, p + (k as f64 - 1.5) * sc)).sum::<f64>() as f32 * up as f32 / 4.0 }).collect();
    for way in -6..=6 { let m = 1.0 + 0.015 * way as f64; let long = ((HEAD as f64 * m) as usize / EACH).min(points * 2 - 2); let t: Vec<f32> = (0..long).map(|i| { let p = (i * EACH) as f64 / m; let k = (p as usize).min(HEAD - 4); (0..4).map(|j| h[k + j]).sum::<f32>() / 4.0 }).collect(); let e = t.iter().map(|x| x * x).sum::<f32>().sqrt();
        let c: Vec<f32> = (0..n).map(|i| t.iter().zip(&y[i..]).map(|(x, y)| x * y).sum::<f32>() / e).collect();
        for i in 1..n - 1 { if c[i] > c[i - 1] && c[i] >= c[i + 1] && c[i] > 0.0 { all.push((c[i] as f64, p0 + (from + (i * EACH) as isize) as f64 * sc, sc * m)); } } }
    all.sort_by(|x, y| y.0.total_cmp(&x.0)); let mut o: Vec<(f64, f64)> = vec![]; for (_, p, q) in all { if (p - p0).abs() > 24.0 * sc && o.iter().all(|x| (x.0 - p).abs() > 40.0 * sc) { o.push((p, q)); if o.len() == 3 { break; } } } o
}

/// A curve over the blocks, each point as sure as `sure` says: what a smooth curve does not explain is kept only
/// as far as it is more than the points' own noise.
fn steady(x: &mut [f32; SY], sure: &[f32; SY]) {
    const P: usize = 4; const DOUBT: f64 = 1.5; let base = |s: usize| { let t = (s as f64 - 6.0) / 6.0; [1.0, t, 1.5 * t * t - 0.5, 2.5 * t * t * t - 1.5 * t] };
    let mut m = [[0f64; P + 1]; P]; for s in 0..SY { let b = base(s); let w = sure[s] as f64; for i in 0..P { for j in 0..P { m[i][j] += w * b[i] * b[j]; } m[i][P] += w * b[i] * x[s] as f64; } }
    for i in 0..P { m[i][i] += 1e-6 * (m[0][0] + 1e-9); } for i in 0..P { let d = m[i][i]; for j in i..=P { m[i][j] /= d; } for k in 0..P { if k != i { let f = m[k][i]; for j in i..=P { m[k][j] -= f * m[i][j]; } } } }
    let fit: [f64; SY] = std::array::from_fn(|s| { let b = base(s); (0..P).map(|i| m[i][P] * b[i]).sum() }); let left = (0..SY).map(|s| sure[s] as f64 * (x[s] as f64 - fit[s]).powi(2)).sum::<f64>(); let all = sure.iter().map(|&w| w as f64).sum::<f64>();
    let extra = ((left - DOUBT * (SY - P) as f64) / (all * (SY - P) as f64 / SY as f64)).max(0.0);     // variance beyond the noise
    for s in 0..SY { let k = extra / (extra + DOUBT / sure[s] as f64); x[s] = (fit[s] + k * (x[s] as f64 - fit[s])) as f32; }
}
