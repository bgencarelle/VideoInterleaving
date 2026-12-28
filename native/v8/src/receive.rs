//! Receiver for one packet: audio samples in, checked bytes out. Uses nothing but the packet itself.
//! 13 blocks of 256 samples (gap 16), tones 2..=96, 2262 values of 32 levels; five coded grids on the
//! main side and five on the quiet side underneath.
use crate::bend::Bend;
use crate::block::*;
use crate::format::*;
use std::f32::consts::PI;
const EY: f32 = 8.0;
const W: usize = 16;

type Plane = [f32; CELLS];
pub struct Rx {
    pilot: Vec<Vec<usize>>,          // per block: pilot tones
    is_pilot: Vec<bool>,
    twr: Vec<f32>, twi: Vec<f32>,    // per cell: undo the reference turn and the early read
    da: Vec<u32>,
    cs: Vec<f32>, sn: Vec<f32>,      // NB x 256
    codes: [Vec<Block>; 2],
    lv: [f32; LEVELS],
    pv: f32, al: f32,
    // work space
    co: Vec<f32>, x: Vec<f32>, zr: Box<Plane>, zi: Box<Plane>, origin: f64,
    wk: Work, llr: Vec<f32>,
    pub rounds: [usize; 3], pub lazy: bool, pub give_up: f32, pub tm: [f64; 6], info: f32, looks_in: usize, carry: bool, passes: usize, bend: Bend,
}

#[inline(always)]
fn fexp(x: f32) -> f32 {             // e^x for x <= 0, good to about 1e-6 relative
    let x = x.max(-80.0) * std::f32::consts::LOG2_E;
    let k = x.floor(); let f = x - k;
    let p = 1.0 + f * (0.693_147_2 + f * (0.240_226_5 + f * (0.055_504_1 + f * (0.009_618_1 + f * (0.001_333_4 + f * 0.000_154_0)))));
    f32::from_bits((((k as i32) + 127) << 23) as u32) * p
}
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
pub fn crc(b: &[u8], tag: u8) -> u16 {
    let mut c: u16 = 0x1d0f;
    for &x in b.iter().chain(std::iter::once(&tag)) { c ^= (x as u16) << 8; for _ in 0..8 { c = if c & 0x8000 != 0 { (c << 1) ^ 0x1021 } else { c << 1 }; } }
    c
}
impl Rx {
    pub fn new() -> Rx {
        let f = Format::new(); let nv = 2 * f.data.len(); let (mut twr, mut twi) = (vec![0f32; CELLS], vec![0f32; CELLS]);
        for k in 0..CELLS { let (s, c) = (2.0 * PI * (k % NB + B0) as f32 / N as f32 * EY).sin_cos(); twr[k] = c * f.turn_re[k] + s * f.turn_im[k]; twi[k] = s * f.turn_re[k] - c * f.turn_im[k]; }
        Rx { pilot: (0..SY).map(|s| (0..NB).filter(|b| f.pilot[s * NB + b]).collect()).collect(), is_pilot: f.pilot.clone(), twr, twi, da: f.data.clone(), cs: f.cos.clone(), sn: f.sin.clone(),
            codes: codes(), lv: f.levels, pv: PILOT, al: QUIET, co: vec![], x: vec![0.0; SY * N], zr: Box::new([0.0; CELLS]), zi: Box::new([0.0; CELLS]), origin: 0.0, wk: Work::new(), llr: vec![0.0; nv],
            rounds: [4, 3, 20], lazy: true, give_up: 0.98, tm: [0.0; 6], info: 0.0, looks_in: 1, carry: true, passes: 2, bend: Bend::new(&f) }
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
        let t0 = std::time::Instant::now();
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
        self.tm[1] += t0.elapsed().as_secs_f64();
    }
    /// First look: timing, level and channel from the pilots alone. -> (timing curve, values, their noise)
    fn first(&mut self, p0: f64, sc: f64, y: &mut [f32], v: &mut [f32]) -> Option<[f32; SY]> {
        let mut warp = [0f32; SY]; self.read(p0, sc, &warp);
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
        let mut ok = [false; SY]; for s in 0..SY { ok[s] = tr[s] > 0.0; } let mut o = best.1; fill(&mut o, &ok); for s in 0..SY { warp[s] = -o[s]; }
        let (mut hr, mut hi) = ([0f32; NB], [0f32; NB]); let mut d = [0f32; SY]; let mut g = [1f32; SY]; let (mut c, mut q) = ([0f32; NB], [0f32; NB]);
        for ps in 0..self.passes { self.read(p0, sc, &warp); d = [0.0; SY]; g = [1.0; SY];
            for it in 0..self.rounds[0] {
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
        for (i, &k) in self.da.iter().enumerate() { let k = k as usize; let (s, b) = (k / NB, k % NB); let n = if tr[s] > 0.02 { vb[b] * vs[s] * 1.15 } else { 1e3 }; let z = if n > 50.0 { 0.0 } else { 1.0 };
            y[2 * i] = er[k] * z; y[2 * i + 1] = ei[k] * z; v[2 * i] = n; v[2 * i + 1] = n; }
        Some(warp)
    }
    #[inline(always)]
    fn even(&self, s: usize, b: usize, c: &[f32; NB], q: &[f32; NB], hr: &[f32; NB], hi: &[f32; NB], g: f32) -> (f32, f32) {
        let k = s * NB + b; let (a, e) = (self.zr[k] * c[b] - self.zi[k] * q[b], self.zr[k] * q[b] + self.zi[k] * c[b]); let m = 1.0 / ((hr[b] * hr[b] + hi[b] * hi[b]).max(1e-20) * g); ((a * hr[b] + e * hi[b]) * m, (e * hr[b] - a * hi[b]) * m)
    }
    /// Another look, with every value known so far (or its best guess) serving as a pilot.
    fn again(&mut self, p0: f64, sc: f64, known: &[f32], start: &mut [f32; SY], rounds: usize, y: &mut [f32], v: &mut [f32]) {
        let t0 = std::time::Instant::now();
        let mut tr_ = vec![0f32; CELLS]; let mut ti = vec![0f32; CELLS]; for k in 0..CELLS { tr_[k] = self.pv; }
        for (i, &k) in self.da.iter().enumerate() { let (a, b) = (known[2 * i], known[2 * i + 1]); if a * a + b * b < 0.0025 { tr_[k as usize] = 0.05; ti[k as usize] = 0.0; } else { tr_[k as usize] = a; ti[k as usize] = b; } }
        let mut warp = *start; let mut tr = [1f32; SY]; let mut vb = [1f32; NB]; let mut vs = [1f32; SY]; let mut er = vec![0f32; CELLS]; let mut ei = vec![0f32; CELLS];
        let mut cc = vec![[0f32; NB]; SY]; let mut qq = vec![[0f32; NB]; SY]; let mut r2 = vec![0f32; CELLS];
        for ps in 0..rounds { self.read(p0, sc, &warp); let mut d = [0f32; SY]; let mut g = [1f32; SY];
            for it in 0..self.rounds[1] {
                let (mut ar, mut ai, mut an) = ([0f32; NB], [0f32; NB], [1e-9f32; NB]);
                for s in 0..SY { turn(d[s], &mut cc[s], &mut qq[s]); let w = tr[s] * g[s]; let w2 = w * g[s]; let (c, q) = (&cc[s], &qq[s]); let o = s * NB; let (zr, zi, a, b) = (&self.zr[o..o + NB], &self.zi[o..o + NB], &tr_[o..o + NB], &ti[o..o + NB]);
                    for k in 0..NB { let (x, z) = (zr[k] * c[k] - zi[k] * q[k], zr[k] * q[k] + zi[k] * c[k]); ar[k] += w * (x * a[k] + z * b[k]); ai[k] += w * (z * a[k] - x * b[k]); an[k] += w2 * (a[k] * a[k] + b[k] * b[k]); } }
                for k in 0..NB { ar[k] /= an[k]; ai[k] /= an[k]; }
                let (mut hr, mut hi) = ([0f32; NB], [0f32; NB]); let at = |i: isize| -> usize { let n = NB as isize; (if i < 0 { -i } else if i >= n { 2 * n - 2 - i } else { i }) as usize };
                for k in 0..NB { for (j, w) in [0.1f32, 0.2, 0.4, 0.2, 0.1].iter().enumerate() { let i = at(k as isize + j as isize - 2); hr[k] += w * ar[i]; hi[k] += w * ai[i]; } }
                let mut w = [1f32; NB]; if it > 0 || ps > 0 { let mut m = 0f32; for k in 0..NB { w[k] = 1.0 / vb[k]; m += w[k]; } m /= NB as f32; for k in 0..NB { w[k] /= m; } }
                let mut h2 = [0f32; NB]; for k in 0..NB { h2[k] = (hr[k] * hr[k] + hi[k] * hi[k]) * w[k]; }
                for s in 0..SY { let o = s * NB; let (zr, zi, a, b) = (&self.zr[o..o + NB], &self.zi[o..o + NB], &tr_[o..o + NB], &ti[o..o + NB]);
                    // z times the expected value turned back, per tone; then only the turn changes
                    let mut ur = [0f32; NB]; let mut ui = [0f32; NB]; let mut e2 = [0f32; NB];
                    for k in 0..NB { let (x, z) = (a[k] * hr[k] - b[k] * hi[k], a[k] * hi[k] + b[k] * hr[k]); ur[k] = (zr[k] * x + zi[k] * z) * w[k]; ui[k] = (zi[k] * x - zr[k] * z) * w[k]; e2[k] = (a[k] * a[k] + b[k] * b[k]) * h2[k]; }
                    let (mut den, mut e0) = (1e-9f32, 1e-9f32); for k in 0..NB { let f = (k + B0) as f32 * (2.0 * PI / N as f32); den += e2[k] * f * f; e0 += e2[k]; }
                    for _ in 0..2 { let (c, q) = (&cc[s], &qq[s]); let mut nu = 0f32; for k in 0..NB { nu += (ur[k] * q[k] + ui[k] * c[k]) * (k + B0) as f32; } d[s] += nu * (2.0 * PI / N as f32) / (den * g[s].max(0.05)); turn(d[s], &mut cc[s], &mut qq[s]); }
                    let (c, q) = (&cc[s], &qq[s]); let mut nu = 0f32; for k in 0..NB { nu += ur[k] * c[k] - ui[k] * q[k]; } g[s] = nu / e0; if g[s].abs() < 0.05 { g[s] = 0.05; }
                    for k in 0..NB { let (x, z) = (zr[k] * c[k] - zi[k] * q[k], zr[k] * q[k] + zi[k] * c[k]); let m = 1.0 / ((hr[k] * hr[k] + hi[k] * hi[k]).max(1e-20) * g[s]); let (r, i) = ((x * hr[k] + z * hi[k]) * m, (z * hr[k] - x * hi[k]) * m);
                        er[o + k] = r; ei[o + k] = i; r2[o + k] = ((r - a[k]) * (r - a[k]) + (i - b[k]) * (i - b[k])) / 2.0; } }
                let ts = tr.iter().sum::<f32>(); let mut vv = [0f32; NB]; for s in 0..SY { for k in 0..NB { vv[k] += r2[s * NB + k] * tr[s] / ts; } }
                for k in 0..NB { let mut a = 0f32; for j in 0..7 { a += vv[at(k as isize + j - 3)]; } vb[k] = a / 7.0 + 1e-6; }
                for s in 0..SY { let mut a = 0f32; for k in 0..NB { a += r2[s * NB + k] / vb[k]; } vs[s] = a / NB as f32; tr[s] = 1.0 / vs[s].max(0.3); } }
            if ps + 1 == rounds && self.bend.remove(&tr_, &ti, &mut er, &mut ei, &vb, &tr) {
                for k in 0..CELLS { r2[k] = ((er[k] - tr_[k]) * (er[k] - tr_[k]) + (ei[k] - ti[k]) * (ei[k] - ti[k])) / 2.0; }
                let ts = tr.iter().sum::<f32>(); let mut vv = [0f32; NB]; for s in 0..SY { for k in 0..NB { vv[k] += r2[s * NB + k] * tr[s] / ts; } }
                for k in 0..NB { let mut a = 0f32; for j in 0..7isize { let i = k as isize + j - 3; let n = NB as isize; a += vv[(if i < 0 { -i } else if i >= n { 2 * n - 2 - i } else { i }) as usize]; } vb[k] = a / 7.0 + 1e-6; }
                for s in 0..SY { let mut a = 0f32; for k in 0..NB { a += r2[s * NB + k] / vb[k]; } vs[s] = a / NB as f32; } }
            for s in 0..SY { warp[s] -= d[s]; } }
        if self.carry { *start = warp; }
        for (i, &k) in self.da.iter().enumerate() { let k = k as usize; let n = vb[k % NB] * vs[k / NB].max(0.3); y[2 * i] = er[k]; y[2 * i + 1] = ei[k]; v[2 * i] = n; v[2 * i + 1] = n; }
        self.tm[4] += t0.elapsed().as_secs_f64();
    }
    /// Best guess of every value, given the grids already known (block of levels st .. st+len).
    fn guess(&self, y: &[f32], v: &[f32], st: &[u8], len: usize, o: &mut [f32]) {
        let (l0, dl) = (self.lv[0], self.lv[1] - self.lv[0]); let n = y.len();
        if len == 1 { for i in 0..n { o[i] = l0 + dl * st[i] as f32; } return; }
        let mut i = 0; while i < n { let m = (n - i).min(W); let (mut b, mut h, mut e, mut mn) = ([0f32; W], [0f32; W], [[0f32; W]; LEVELS], [f32::MAX; W]);
            for j in 0..m { b[j] = y[i + j] - l0 - dl * st[i + j] as f32; h[j] = 0.5 / v[i + j]; }
            for k in 0..len { let x = dl * k as f32; for j in 0..W { let d = b[j] - x; e[k][j] = d * d * h[j]; mn[j] = mn[j].min(e[k][j]); } }
            let (mut p, mut q) = ([0f32; W], [0f32; W]); for k in 0..len { let x = k as f32; for j in 0..W { let z = fexp(mn[j] - e[k][j]); p[j] += z * x; q[j] += z; } }
            for j in 0..m { o[i + j] = l0 + dl * (st[i + j] as f32 + p[j] / q[j]); } i += m; }
    }
    /// One grid: how sure each bit is, error correction, check. True when the check passes.
    fn grid(&mut self, layer: usize, j: usize, y: &[f32], v: &[f32], st: &[u8], out: &mut Vec<u8>) -> bool {
        let half = (LEVELS >> j) / 2; let nv = y.len(); let (l0, dl) = (self.lv[0], self.lv[1] - self.lv[0]); let mut h_ = 0f32; let t0 = std::time::Instant::now();
        let mut i = 0; while i < nv { let m = (nv - i).min(W); let (mut b, mut h) = ([0f32; W], [0f32; W]); let (mut ea, mut eb) = ([[0f32; W]; LEVELS / 2], [[0f32; W]; LEVELS / 2]); let (mut ma, mut mb) = ([f32::MAX; W], [f32::MAX; W]);
            for k in 0..m { b[k] = y[i + k] - l0 - dl * st[i + k] as f32; h[k] = 0.5 / v[i + k]; }
            for g in 0..half { let (x, z) = (dl * g as f32, dl * (g + half) as f32); for k in 0..W { let (p, q) = (b[k] - x, b[k] - z); ea[g][k] = p * p * h[k]; eb[g][k] = q * q * h[k]; ma[k] = ma[k].min(ea[g][k]); mb[k] = mb[k].min(eb[g][k]); } }
            let (mut p, mut q) = ([0f32; W], [0f32; W]); for g in 0..half { for k in 0..W { p[k] += fexp(ma[k] - ea[g][k]); q[k] += fexp(mb[k] - eb[g][k]); } }
            for k in 0..m { let x = (mb[k] - ma[k] + (p[k] / q[k]).ln()).clamp(-25.0, 25.0); self.llr[i + k] = if gray(st[i + k] as usize, j) == 0 { x } else { -x }; } i += m; }
        for x in &self.llr[..nv] { let a = x.abs(); let e = fexp(-a); h_ += ln1p(e) + a * e / (1.0 + e); } self.info = 1.0 - h_ / nv as f32 * std::f32::consts::LOG2_E; self.tm[5] += t0.elapsed().as_secs_f64();
        let c = &self.codes[layer][j]; if self.info < self.give_up * (if layer == 0 { 1.0 } else { 0.0 }) * (8 * c.bytes) as f32 / nv as f32 { return false; }
        let t0 = std::time::Instant::now(); let ok = c.decode(&self.llr, &mut self.wk, self.rounds[2]); self.tm[3] += t0.elapsed().as_secs_f64(); if !ok { return false; }
        let mut by = vec![0u8; c.bytes]; for i in 0..8 * c.bytes { by[i / 8] = by[i / 8] << 1 | (self.wk.bit(i) as u8 ^ c.wh[i]); }
        let n = c.bytes - 2; if crc(&by[..n], (j + 8 * layer) as u8).to_be_bytes() != by[n..] { return false; } out.extend_from_slice(&by[..n]); true
    }
    pub fn packet(&mut self, a: &[f64], p0: f64, sc: f64, up: f64, out: &mut Vec<u8>, looks: usize) -> [usize; 2] {
        let nv = 2 * self.da.len(); let (mut y, mut v) = (vec![0f32; nv], vec![0f32; nv]); let mut got = [0usize; 2]; let t0 = std::time::Instant::now(); self.load(a, p0, sc, up); self.tm[0] += t0.elapsed().as_secs_f64(); let t0 = std::time::Instant::now();
        let Some(mut start) = self.first(p0, sc, &mut y, &mut v) else { return got }; self.bend.reset(); self.tm[2] += t0.elapsed().as_secs_f64(); let mut base = vec![0f32; nv]; let (mut sy, mut sv, mut kn) = (vec![0f32; nv], vec![0f32; nv], vec![0f32; nv]); let al = self.al;
        for layer in 0..2 {
            let mut st = vec![0u8; nv]; let gain = if layer == 0 { 1.0 } else { al };
            if layer == 1 { self.bend.reset(); let b = base.clone(); self.again(p0, sc, &b, &mut start, self.looks_in + 1, &mut y, &mut v); if median(&v) > 2.5 * al * al { break; } self.bend.rest(); }
            let soft = |y: &[f32], v: &[f32], base: &[f32], known: usize, sy: &mut [f32], sv: &mut [f32]| { if layer == 0 { for i in 0..nv { sy[i] = y[i]; sv[i] = v[i].min(1e3); } }
                else { let off = if known == 0 { 0.97 * al * al } else { 0.0 }; for i in 0..nv { sy[i] = (y[i] - base[i]) / al; sv[i] = (v[i] - off).clamp(0.03 * al * al, 1e3) / (al * al); } } };
            for j in 0..MB { let mut good = false;
                for t in 0..looks { soft(&y, &v, &base, j, &mut sy, &mut sv); if self.grid(layer, j, &sy, &sv, &st, out) { good = true; break; }
                    if t + 1 < looks { self.guess(&sy, &sv, &st, LEVELS >> j, &mut kn); for i in 0..nv { kn[i] = base[i] + gain * kn[i]; } self.again(p0, sc, &kn, &mut start, self.looks_in, &mut y, &mut v); } }
                if !good { break; } got[layer] += 1; let c = &self.codes[layer][j]; let half = (LEVELS >> j) / 2;
                for i in 0..nv { let bit = self.wk.bit(c.perm[i] as usize) as usize; if gray(st[i] as usize, j) != bit { st[i] += half as u8; } }
                if j + 1 < MB && !(self.lazy && layer == 0) { soft(&y, &v, &base, j + 1, &mut sy, &mut sv); self.guess(&sy, &sv, &st, LEVELS >> (j + 1), &mut kn); for i in 0..nv { kn[i] = base[i] + gain * kn[i]; } self.again(p0, sc, &kn, &mut start, self.looks_in, &mut y, &mut v); } }
            if got[layer] < MB || al == 0.0 { break; } for i in 0..nv { base[i] = self.lv[st[i] as usize]; } }
        got
    }
}
#[inline(always)]
fn ln1p(e: f32) -> f32 { e * (0.999_9 + e * (-0.496_8 + e * (0.309_5 + e * (-0.165_7 + e * 0.046_3)))) }   // ln(1+e) for 0..1
#[inline(always)]
fn gray(i: usize, j: usize) -> usize { ((i ^ (i >> 1)) >> (MB - 1 - j)) & 1 }
/// End marker: refine where the packet starts and how fast it runs. -> (start, scale, 1 or -1 when the sound is upside down)
pub fn end_marker(a: &[f64], p0: f64, sc: f64) -> (f64, f64, f64) {
    let n = a.len(); let mut y = [0f64; 340]; for i in 0..340 { let p = (p0 + (3860.0 + 0.25 * i as f64) * sc).max(0.0); let k = (p as usize).min(n - 2); y[i] = a[k] + (a[k + 1] - a[k]) * (p - k as f64).min(1.0); }
    let e = |k: usize| -> f64 { match k { 4..=7 => 1.0, 8..=15 => -1.0, 16..=21 => 1.0, 22..=27 => -1.0, _ => 0.0 } }; let mut c = [0f64; 212]; let mut m = 0;
    for i in 0..212 { for k in 4..28 { c[i] += y[i + 4 * k] * e(k); } if c[i].abs() > c[m].abs() { m = i; } }      // either way up
    let mut at = 3860.0 + 0.25 * m as f64; if m > 0 && m < 211 { at += 0.125 * (c[m - 1] - c[m + 1]) / (c[m - 1] - 2.0 * c[m] + c[m + 1]); }
    let s2 = (at - 16.0) * sc / 3876.0; (p0 + 16.0 * sc - 16.0 * s2, s2, if c[m] < 0.0 { -1.0 } else { 1.0 })
}
