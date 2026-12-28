//! Taking the chain's own distortion back out.
//!
//! Tape driven hot, or an overdriven input, bends the wave and so spreads every tone onto the others. From the
//! best guess of what was sent, the wave is rebuilt and put through a handful of simple bends; how much of each
//! explains what is left over between guess and capture is a small least-squares fit, and that much is taken off.
//! Two kinds: hinges, straight up to a knee (saturation), and backlash, which follows only after a slack (the
//! memory of magnetic tape). Nothing is assumed about the machine, and nothing is kept from packet to packet.
use crate::format::*;

const HINGES: [f32; 5] = [0.5, 1.0, 1.5, 2.0, 2.6];
const SLACKS: [f32; 5] = [0.15, 0.4, 0.8, 1.3, 2.0];
const K: usize = HINGES.len() + SLACKS.len() + 1;
/// record equalisers a deck may have in front of the tape: (time constant, seconds; most boost)
const RECORD: [(f32, f32); 3] = [(0.0, 1.0), (70e-6, 3.2), (120e-6, 4.0)];
/// taken off only when it explains this share of what is left over
const WORTH: f32 = 0.04;
const H: usize = N / 2;

pub struct Bend { turn_re: Vec<f32>, turn_im: Vec<f32>, cos: Vec<f32>, sin: Vec<f32>, wave: Vec<f32>, bent: Vec<f32>, re: Vec<f32>, im: Vec<f32>, record: Option<usize>, idle: bool }

/// how much the record equaliser lifts a tone, and its turn
fn lift(kind: usize, b: usize) -> (f32, f32) {
    let (tau, most) = RECORD[kind]; if tau == 0.0 { return (1.0, 0.0); }
    let w = 2.0 * std::f32::consts::PI * (b + B0) as f32 * 187.5 * tau; let q = w / most; let d = 1.0 + q * q; ((1.0 + w * q) / d, (w - q) / d)
}
impl Bend {
    pub fn new(f: &Format) -> Bend { let n = SY * (GAP + N); Bend { turn_re: f.turn_re.clone(), turn_im: f.turn_im.clone(), cos: f.cos.clone(), sin: f.sin.clone(), wave: vec![0.0; n], bent: vec![0.0; n], re: vec![0.0; K * CELLS], im: vec![0.0; K * CELLS], record: None, idle: false } }
    /// A new packet: look for a bend, and for the record equaliser, again.
    pub fn reset(&mut self) { self.record = None; self.idle = false; }

    /// Enough for this packet: what is left is fitted no further.
    pub fn rest(&mut self) { self.idle = true; }

    fn rebuild(&mut self, a: &[f32], b: &[f32], kind: usize) {
        for s in 0..SY { let mut x = [0f32; N];
            for t in 0..NB { let k = s * NB + t; let (lr, li) = lift(kind, t); let (p, q) = (a[k] * lr - b[k] * li, a[k] * li + b[k] * lr);
                let (c, d) = (p * self.turn_re[k] - q * self.turn_im[k], p * self.turn_im[k] + q * self.turn_re[k]);
                for (x, (p, q)) in x.iter_mut().zip(self.cos[t * N..(t + 1) * N].iter().zip(&self.sin[t * N..(t + 1) * N])) { *x += c * p - d * q; } }
            let o = &mut self.wave[s * (GAP + N)..(s + 1) * (GAP + N)]; o[GAP..].copy_from_slice(&x); o[..GAP].copy_from_slice(&x[N - GAP..]); }
        let rms = (self.wave.iter().map(|x| x * x).sum::<f32>() / self.wave.len() as f32).sqrt().max(1e-9); for x in self.wave.iter_mut() { *x /= rms; }
    }
    fn bend(&mut self, k: usize) {
        if k < HINGES.len() { let h = HINGES[k]; for (o, &x) in self.bent.iter_mut().zip(&self.wave) { *o = (x - h).max(0.0) + (x + h).min(0.0); } }
        else if k < K - 1 { let r = SLACKS[k - HINGES.len()]; let mut p = 0f32; for (o, &x) in self.bent.iter_mut().zip(&self.wave) { p = p.max(x - r).min(x + r); *o = p; } }
        else { for (o, &x) in self.bent.iter_mut().zip(&self.wave) { *o = x * x; } }
    }
    /// The bent wave's tones, as the receiver would see them.
    fn tones(&mut self, k: usize, kind: usize) {
        for s in 0..SY { let x = &self.bent[s * (GAP + N) + GAP..(s + 1) * (GAP + N)]; let (mut ev, mut od) = ([0f32; H], [0f32; H]); for t in 1..H { ev[t] = x[t] + x[N - t]; od[t] = x[t] - x[N - t]; } ev[0] = x[0];
            for b in 0..NB { let (c, q) = (&self.cos[b * N..b * N + H], &self.sin[b * N..b * N + H]); let mut re = [0f32; 16]; let mut im = [0f32; 16];
                for (((xx, dd), cc), qq) in ev.chunks_exact(16).zip(od.chunks_exact(16)).zip(c.chunks_exact(16)).zip(q.chunks_exact(16)) { for j in 0..16 { re[j] += xx[j] * cc[j]; im[j] -= dd[j] * qq[j]; } }
                let r = re.iter().sum::<f32>() + if (b + B0) % 2 == 0 { x[H] } else { -x[H] }; let i = im.iter().sum::<f32>(); let m = s * NB + b; let (tr, ti) = (self.turn_re[m], self.turn_im[m]);
                let (r, i) = ((r * tr + i * ti) * (2.0 / N as f32), (i * tr - r * ti) * (2.0 / N as f32)); let (lr, li) = lift(kind, b); let d = lr * lr + li * li;     // playback undoes the record equaliser
                self.re[k * CELLS + m] = (r * lr + i * li) / d; self.im[k * CELLS + m] = (i * lr - r * li) / d; } }
    }
    /// The part of each bend that is only a louder or quieter copy belongs to the channel, which is known already.
    fn straighten(&mut self, k: usize, a: &[f32], b: &[f32], trust: &[f32; SY]) {
        let (re, im) = (&mut self.re[k * CELLS..(k + 1) * CELLS], &mut self.im[k * CELLS..(k + 1) * CELLS]); let (mut gr, mut gi) = ([0f32; NB], [0f32; NB]);
        for t in 0..NB { let mut n = 1e-9; for s in 0..SY { let m = s * NB + t; let w = trust[s]; gr[t] += w * (re[m] * a[m] + im[m] * b[m]); gi[t] += w * (im[m] * a[m] - re[m] * b[m]); n += w * (a[m] * a[m] + b[m] * b[m]); } gr[t] /= n; gi[t] /= n; }
        let at = |i: isize| -> usize { let n = NB as isize; (if i < 0 { -i } else if i >= n { 2 * n - 2 - i } else { i }) as usize };
        for t in 0..NB { let (mut g, mut h) = (0f32, 0f32); for (j, w) in [0.1f32, 0.2, 0.4, 0.2, 0.1].iter().enumerate() { let i = at(t as isize + j as isize - 2); g += w * gr[i]; h += w * gi[i]; }
            for s in 0..SY { let m = s * NB + t; re[m] -= g * a[m] - h * b[m]; im[m] -= g * b[m] + h * a[m]; } }
    }
    fn fit(&self, er: &[f32], ei: &[f32], w: &[f32]) -> ([f32; K], f32) {
        let mut m = [[0f64; K + 1]; K];
        for i in 0..K { let (ar, ai) = (&self.re[i * CELLS..(i + 1) * CELLS], &self.im[i * CELLS..(i + 1) * CELLS]);
            let dot = |br: &[f32], bi: &[f32]| { let mut s = [0f32; 8]; for c in 0..CELLS / 8 { for j in 0..8 { let k = 8 * c + j; s[j] += w[k] * (ar[k] * br[k] + ai[k] * bi[k]); } } for k in CELLS / 8 * 8..CELLS { s[0] += w[k] * (ar[k] * br[k] + ai[k] * bi[k]); } s.iter().sum::<f32>() as f64 };
            for j in 0..=i { m[i][j] = dot(&self.re[j * CELLS..(j + 1) * CELLS], &self.im[j * CELLS..(j + 1) * CELLS]); m[j][i] = m[i][j]; } m[i][K] = dot(er, ei); }
        let rhs: Vec<f64> = (0..K).map(|i| m[i][K]).collect(); for i in 0..K { m[i][i] = m[i][i] * 1.0005 + 1e-6; }
        for i in 0..K { for r in i + 1..K { let q = m[r][i] / m[i][i]; for c in i..=K { m[r][c] -= q * m[i][c]; } } }
        let mut x = [0f64; K]; for i in (0..K).rev() { let mut v = m[i][K]; for c in i + 1..K { v -= m[i][c] * x[c]; } x[i] = v / m[i][i]; }
        let won = (0..K).map(|i| x[i] * rhs[i]).sum::<f64>() as f32; (x.map(|v| v as f32), won)
    }
    /// a, b: what was sent, as far as known. er, ei: what came, evened out; the bend is taken off here.
    /// tone, block: noise found for each. -> whether anything was taken off
    pub fn remove(&mut self, a: &[f32], b: &[f32], er: &mut [f32], ei: &mut [f32], tone: &[f32; NB], trust: &[f32; SY]) -> bool {
        if self.idle { return false; }
        let mut w = vec![0f32; CELLS]; let (mut rr, mut ri) = (vec![0f32; CELLS], vec![0f32; CELLS]); let mut all = 0f32;
        for s in 0..SY { for t in 0..NB { let k = s * NB + t; w[k] = trust[s] / tone[t]; rr[k] = er[k] - a[k]; ri[k] = ei[k] - b[k]; all += w[k] * (rr[k] * rr[k] + ri[k] * ri[k]); } }
        let kinds = match self.record { Some(k) => k..k + 1, None => 0..RECORD.len() }; let one = kinds.len() == 1; let mut best = (f32::MIN, 0, [0f32; K]);
        let mut now = 0;
        for kind in kinds { self.rebuild(a, b, kind); for k in 0..K { self.bend(k); self.tones(k, kind); self.straighten(k, a, b, trust); } let (x, won) = self.fit(&rr, &ri, &w); now = kind; if won > best.0 { best = (won, kind, x); } }
        if best.0 < WORTH * all { self.idle = true; return false; }
        if !one { self.record = Some(best.1); if now != best.1 { self.rebuild(a, b, best.1); for k in 0..K { self.bend(k); self.tones(k, best.1); self.straighten(k, a, b, trust); } } }
        for k in 0..K { let x = best.2[k]; for (o, d) in er.iter_mut().zip(&self.re[k * CELLS..(k + 1) * CELLS]) { *o -= x * d; } for (o, d) in ei.iter_mut().zip(&self.im[k * CELLS..(k + 1) * CELLS]) { *o -= x * d; } }
        true
    }
}
