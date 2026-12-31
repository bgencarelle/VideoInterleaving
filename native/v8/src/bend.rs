//! Taking the chain's own distortion back out.
//!
//! Tape driven hot, or an overdriven input, bends the wave and so spreads every tone onto the others. From the
//! best guess of what was sent, the wave is rebuilt and put through a handful of simple bends; how much of each
//! explains what is left over between guess and capture is a small least-squares fit, and that much is taken off.
//! Two kinds: hinges, straight up to a knee (saturation), and backlash, which follows only after a slack (the
//! memory of magnetic tape). Nothing is assumed about the machine, and nothing is kept from packet to packet.
use crate::fft::{Blocks, Fft};
use crate::format::*;

const HINGES: [f32; 5] = [0.5, 1.0, 1.5, 2.0, 2.6];
const SLACKS: [f32; 5] = [0.15, 0.4, 0.8, 1.3, 2.0];
const K: usize = HINGES.len() + SLACKS.len() + 1;
/// All bends are worked on side by side, each in its own lane: the hinges, the square, three empty ones, the slacks, three empty ones.
const L: usize = 16;
const LANE: [usize; K] = [0, 1, 2, 3, 4, 8, 9, 10, 11, 12, 5];
type V = [f32; L];
/// record equalisers a deck may have in front of the tape: (time constant, seconds; most boost). The last one is no tape but
/// samples cut off in a digital device: `OVER`.
const RECORD: [(f32, f32); 4] = [(0.0, 1.0), (70e-6, 3.2), (120e-6, 4.0), (0.0, 1.0)];
const DIGITAL: usize = 3;
/// taken off only when it explains this share of what is left over
const WORTH: f32 = 0.04;
/// A bend makes tones far above the sound. In the air, on tape and in amplifiers they stay there; made from 48,000 samples a second
/// they fold back into the sound, where nothing of the kind arrived. So every bend is made at so many times the rate: as often
/// at the same rate, each time a fraction of a sample later, and averaged.
const OVER: usize = 3;
const fn over(kind: usize) -> usize { if kind == DIGITAL { 1 } else { OVER } }
const PAIRS: usize = SY.div_ceil(2);

pub struct Bend { now_re: Vec<f32>, now_im: Vec<f32>, turn_re: Vec<f32>, turn_im: Vec<f32>, wave: Vec<f32>, blocks: Blocks, bent: Box<[Fft<L>; PAIRS]>, all: [(Vec<V>, Vec<V>); RECORD.len()], lift: [[(f32, f32); NB]; RECORD.len()], record: Option<usize>, idle: bool }

/// how much the record equaliser lifts a tone, and its turn
fn lift(kind: usize, b: usize) -> (f32, f32) {
    let (tau, most) = RECORD[kind]; if tau == 0.0 { return (1.0, 0.0); }
    let w = 2.0 * std::f32::consts::PI * (b + B0) as f32 * 187.5 * tau; let q = w / most; let d = 1.0 + q * q; ((1.0 + w * q) / d, (w - q) / d)
}
impl Bend {
    pub fn new(f: &Format) -> Bend { Bend { now_re: vec![0.0; CELLS], now_im: vec![0.0; CELLS], turn_re: f.turn_re.clone(), turn_im: f.turn_im.clone(), wave: vec![0.0; SY * N], blocks: Blocks::new(), bent: Box::new(std::array::from_fn(|_| Fft::new())), all: std::array::from_fn(|_| (vec![[0.0; L]; CELLS], vec![[0.0; L]; CELLS])), lift: std::array::from_fn(|k| std::array::from_fn(|b| lift(k, b))), record: None, idle: false } }
    /// A new packet: look for a bend, and for the record equaliser, again.
    pub fn reset(&mut self) { self.record = None; self.idle = false; }

    /// The turns of a wave that is read the `k`th fraction of a sample later.
    fn late(&mut self, kind: usize, k: usize) { for c in 0..CELLS { let w = 2.0 * std::f32::consts::PI * (c % NB + B0) as f32 / N as f32 * k as f32 / over(kind) as f32; let (s, q) = w.sin_cos(); (self.now_re[c], self.now_im[c]) = (self.turn_re[c] * q - self.turn_im[c] * s, self.turn_re[c] * s + self.turn_im[c] * q); } }
    /// The wave as it was sent, behind this record equaliser.
    fn rebuild(&mut self, a: &[f32], b: &[f32], kind: usize, late: usize) {
        self.late(kind, late);
        let (tr, ti, lift) = (&self.now_re, &self.now_im, &self.lift[kind]);
        self.blocks.sound(|k| { let (lr, li) = lift[k % NB]; let (p, q) = (a[k] * lr - b[k] * li, a[k] * li + b[k] * lr); (p * tr[k] - q * ti[k], p * ti[k] + q * tr[k]) }, &mut self.wave);
        let mut e = 0f32; for x in self.wave.chunks_exact(N) { e += x.iter().chain(&x[N - GAP..]).map(|x| x * x).sum::<f32>(); }
        let g = 1.0 / (e / (SY * (GAP + N)) as f32).sqrt().max(1e-9); for x in self.wave.iter_mut() { *x *= g; }
    }
    /// All bends of the wave, and their tones as the receiver would see them.
    fn bend(&mut self, kind: usize, late: usize) {
        let mut h = [f32::MAX; 8]; h[..5].copy_from_slice(&HINGES); let mut r = [0f32; 8]; r[..5].copy_from_slice(&SLACKS); let mut p = [0f32; 8];
        let slack = |p: &mut [f32; 8], x: f32| for j in 0..8 { p[j] = p[j].max(x - r[j]).min(x + r[j]); };
        for (s, wave) in self.wave.chunks_exact(N).enumerate() { for &x in &wave[N - GAP..] { slack(&mut p, x); } let f = &mut self.bent[s / 2]; let out = if s % 2 == 0 { &mut f.re } else { &mut f.im };
            for (o, &x) in out.iter_mut().zip(wave) { slack(&mut p, x); for j in 0..8 { o[j] = (x - h[j]).max(0.0) + (x + h[j]).min(0.0); } o[5] = x * x; o[8..].copy_from_slice(&p); } }
        if SY % 2 == 1 { self.bent[PAIRS - 1].im.fill([0.0; L]); }
        let (re, im) = &mut self.all[kind];
        for (z, f) in self.bent.iter_mut().enumerate() { f.forward();
            for b in 0..NB { let v = f.both(b + B0); let (lr, li) = self.lift[kind][b]; let d = 2.0 / (N * over(kind)) as f32 / (lr * lr + li * li);     // playback undoes the record equaliser
                for (s, r, i) in [(2 * z, &v[0], &v[1]), (2 * z + 1, &v[2], &v[3])] { if s == SY { break; } let m = s * NB + b; let (tr, ti) = (self.now_re[m], self.now_im[m]); let (c, e) = ((tr * lr - ti * li) * d, (tr * li + ti * lr) * d);
                    let (x, y) = (&mut re[m], &mut im[m]); if late == 0 { x.fill(0.0); y.fill(0.0); } for j in 0..L { x[j] += r[j] * c + i[j] * e; y[j] += i[j] * c - r[j] * e; } } } }
    }
    /// The part of each bend that is only a louder or quieter copy belongs to the channel, which is known already.
    fn straighten(&mut self, kind: usize, a: &[f32], b: &[f32], weight: &[f32]) {
        let (re, im) = &mut self.all[kind]; let mut n = [1e-9f32; NB]; let (mut gr, mut gi) = ([[0f32; L]; NB], [[0f32; L]; NB]);
        for s in 0..SY { for t in 0..NB { let m = s * NB + t; let w = weight[m]; if w == 0.0 { continue; } let (x, y) = (w * a[m], w * b[m]); let (r, i) = (&re[m], &im[m]); let (p, q) = (&mut gr[t], &mut gi[t]); for j in 0..L { p[j] += r[j] * x + i[j] * y; q[j] += i[j] * x - r[j] * y; } n[t] += x * a[m] + y * b[m]; } }
        for t in 0..NB { let g = 1.0 / n[t]; for j in 0..L { gr[t][j] *= g; gi[t][j] *= g; } }
        let at = |i: isize| -> usize { let n = NB as isize; (if i < 0 { -i } else if i >= n { 2 * n - 2 - i } else { i }) as usize };
        let even = |x: &[V; NB]| -> [V; NB] { std::array::from_fn(|t| { let mut g = [0f32; L]; for (k, w) in [0.1f32, 0.2, 0.4, 0.2, 0.1].iter().enumerate() { let x = &x[at(t as isize + k as isize - 2)]; for j in 0..L { g[j] += w * x[j]; } } g }) }; let (gr, gi) = (even(&gr), even(&gi));
        for s in 0..SY { for t in 0..NB { let m = s * NB + t; let (a, b, g, h) = (a[m], b[m], &gr[t], &gi[t]); let (r, i) = (&mut re[m], &mut im[m]); for j in 0..L { r[j] -= g[j] * a - h[j] * b; i[j] -= g[j] * b + h[j] * a; } } }
    }
    fn fit(&self, kind: usize, er: &[f32], ei: &[f32], w: &[f32]) -> ([f32; K], f32) {
        let (re, im) = &self.all[kind]; let mut all = [[0f64; L]; K + 1];
        for s in 0..SY { let mut m = [[0f32; L]; K + 1];
            for c in s * NB..(s + 1) * NB { let w = w[c]; if w == 0.0 { continue; } let (r, i) = (&re[c], &im[c]); for k in 0..=K { let (x, y) = if k < K { (w * r[LANE[k]], w * i[LANE[k]]) } else { (w * er[c], w * ei[c]) }; let m = &mut m[k]; for j in 0..L { m[j] += x * r[j] + y * i[j]; } } }
            for (a, m) in all.iter_mut().zip(&m) { for j in 0..L { a[j] += m[j] as f64; } } }
        let mut m = [[0f64; K + 1]; K]; for i in 0..K { for j in 0..K { m[i][j] = all[i][LANE[j]]; } m[i][K] = all[K][LANE[i]]; }
        let rhs: [f64; K] = std::array::from_fn(|i| m[i][K]); for i in 0..K { m[i][i] = m[i][i] * 1.0005 + 1e-6; }
        for i in 0..K { for r in i + 1..K { let q = m[r][i] / m[i][i]; for c in i..=K { m[r][c] -= q * m[i][c]; } } }
        let mut x = [0f64; K]; for i in (0..K).rev() { let mut v = m[i][K]; for c in i + 1..K { v -= m[i][c] * x[c]; } x[i] = v / m[i][i]; }
        let won = (0..K).map(|i| x[i] * rhs[i]).sum::<f64>() as f32; (x.map(|v| v as f32), won)
    }
    /// a, b: what was sent, as far as known, and each cell's weight. er, ei: what came, evened out; the bend is taken off here.
    /// -> whether anything was taken off
    pub fn remove(&mut self, a: &[f32], b: &[f32], w: &[f32], er: &mut [f32], ei: &mut [f32]) -> bool {
        if self.idle { return false; }
        let (mut rr, mut ri) = ([0f32; CELLS], [0f32; CELLS]); let mut all = 0f32; for k in 0..CELLS { rr[k] = er[k] - a[k]; ri[k] = ei[k] - b[k]; all += w[k] * (rr[k] * rr[k] + ri[k] * ri[k]); }
        // Is there a bend at all, and behind which equaliser? One quick look each tells; the slow one is only for that one.
        let (kind, mut best) = match self.record { Some(k) => (k, (f32::MIN, 0, [0f32; K])), None => { let mut best = (f32::MIN, 0, [0f32; K]);
            for kind in [DIGITAL, 1, 2] { self.rebuild(a, b, kind, 0); self.bend(kind, 0); self.straighten(kind, a, b, w); let (x, won) = self.fit(kind, &rr, &ri, w); if won > best.0 { best = (won, kind, x); } }
            if best.0 < 0.8 * WORTH * all { self.idle = true; return false; }
            (if best.1 == DIGITAL { 0 } else { best.1 }, if best.1 == DIGITAL { best } else { (f32::MIN, 0, [0f32; K]) }) } };
        for k in 0..over(kind) { self.rebuild(a, b, kind, k); self.bend(kind, k); } self.straighten(kind, a, b, w); let (x, won) = self.fit(kind, &rr, &ri, w); if won > best.0 { best = (won, kind, x); }
        if best.0 < WORTH * all { self.idle = true; return false; }
        self.record = Some(best.1); let mut x = [0f32; L]; for (k, &l) in LANE.iter().enumerate() { x[l] = best.2[k]; } let (re, im) = &self.all[best.1];
        for k in 0..CELLS { let (r, i) = (&re[k], &im[k]); er[k] -= (0..L).map(|j| x[j] * r[j]).sum::<f32>(); ei[k] -= (0..L).map(|j| x[j] * i[j]).sum::<f32>(); }
        true
    }
}
