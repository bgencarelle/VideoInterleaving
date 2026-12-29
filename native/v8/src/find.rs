//! Finding a packet without its header: by the known tones (pilots) in its thirteen blocks, which lie all over the
//! range and all along the packet. Used only while no header can be read; who asks then checks the packet's details.
use crate::format::*;

const SIZE: usize = 8192;
/// speeds tried, next to the expected one
const SPEEDS: [f32; 9] = [1.0, 0.99, 1.01, 0.98, 1.02, 0.97, 1.03, 0.96, 1.04];
/// Within a block a percent does not matter; from the first block to the last a thousandth does.
const FINER: [f64; 11] = [0.0, -0.001, 0.001, -0.002, 0.002, -0.003, 0.003, -0.004, 0.004, -0.005, 0.005];
/// samples from the packet's start to the end of its last block, with room for the slowest speed
const SPAN: usize = HEAD + SY * (GAP + N);
/// How well the thirteen blocks must fit, added up. A clean packet gives 1; noise and music stay under 0.25.
const LEAST: f32 = 0.3;
#[derive(Clone, Copy, Default)]
struct C { r: f32, i: f32 }
impl C { #[inline(always)] fn by(self, o: C) -> C { C { r: self.r * o.r - self.i * o.i, i: self.r * o.i + self.i * o.r } } }

pub struct Finder { turn: Vec<C>, blocks: Vec<Vec<(usize, C)>>, scale: f32, known: Vec<Vec<C>> }
impl Finder {
    pub fn new(f: &Format) -> Finder {
        let turn = (0..SIZE / 2).map(|k| { let (s, c) = (-2.0 * std::f64::consts::PI * k as f64 / SIZE as f64).sin_cos(); C { r: c as f32, i: s as f32 } }).collect();
        let blocks = (0..SY).map(|s| (0..NB).filter(|b| f.pilot[s * NB + b]).map(|b| (b + B0, C { r: f.turn_re[s * NB + b], i: f.turn_im[s * NB + b] })).collect()).collect();
        Finder { turn, blocks, scale: 0.0, known: vec![] }
    }
    fn fft(&self, a: &mut [C]) {
        let bits = SIZE.trailing_zeros(); for i in 0..SIZE { let j = (i as u32).reverse_bits() as usize >> (32 - bits); if i < j { a.swap(i, j); } }
        let mut n = 1; while n < SIZE { let step = SIZE / (2 * n); for g in a.chunks_exact_mut(2 * n) { let (p, q) = g.split_at_mut(n); for k in 0..n { let t = q[k].by(self.turn[k * step]); let u = p[k]; p[k] = C { r: u.r + t.r, i: u.i + t.i }; q[k] = C { r: u.r - t.r, i: u.i - t.i }; } } n *= 2; }
    }
    /// The spectrum of every block's known tones at every speed.
    fn learn(&mut self, scale: f32) {
        if self.scale == scale { return; } self.scale = scale; self.known.clear();
        for m in SPEEDS { let q = scale * m; for b in &self.blocks { let mut a = vec![C::default(); SIZE]; let n = (N as f32 * q) as usize; let mut power = 0f32;
            for &(k, t) in b { let w = 2.0 * std::f64::consts::PI * k as f64 / N as f64 / q as f64; let (s, c) = w.sin_cos(); let on = C { r: c as f32, i: s as f32 }; let mut z = t; for x in a[..n].iter_mut() { x.r += z.r; x.i += z.i; z = z.by(on); } }
            for x in &a[..n] { power += x.r * x.r + x.i * x.i; } self.fft(&mut a); let g = 1.0 / power.sqrt(); for x in a.iter_mut() { *x = C { r: x.r * g, i: -x.i * g }; } self.known.push(a); } }
    }
    /// The last stretch of `audio`, about two packets: the likeliest starts in it, best first: (start, scale).
    pub fn find(&mut self, audio: &[f64], scale: f64) -> Vec<(f64, f64)> {
        let reach = (SPAN as f64 * scale * 1.046) as usize + 4; if audio.len() < reach + 64 || !(0.7..1.7).contains(&scale) { return vec![]; } self.learn(scale as f32);
        let from = audio.len().saturating_sub(SIZE); let part = &audio[from..]; let mut a = vec![C::default(); SIZE]; for (x, &y) in a.iter_mut().zip(part) { x.r = y as f32; }
        let mut energy = vec![0f32; part.len() + 1]; for (i, &x) in part.iter().enumerate() { energy[i + 1] = energy[i] + (x * x) as f32; } if energy[part.len()] < 1e-7 * part.len() as f32 { return vec![]; }
        self.fft(&mut a); let starts = part.len() - reach; let mut best: Vec<(f32, usize, f64)> = vec![]; let width = (N as f64 * scale) as usize;
        let least = 0.05 * energy[part.len()] / part.len() as f32 * width as f32;      // a silent stretch says nothing
        for (m, speed) in SPEEDS.iter().enumerate() { let q = scale * *speed as f64;
            let fits: Vec<Vec<f32>> = (0..SY).map(|s| { let mut z: Vec<C> = a.iter().zip(&self.known[m * SY + s]).map(|(x, k)| { let p = x.by(*k); C { r: p.r, i: -p.i } }).collect(); self.fft(&mut z);      // conjugate in and out: the way back
                (0..part.len() - width).map(|t| (z[t].r * z[t].r + z[t].i * z[t].i) / (SIZE as f32 * SIZE as f32) / (energy[t + width] - energy[t] + least)).collect() }).collect();
            for finer in FINER { let q = q + scale * finer; let mut sum = vec![0f32; starts];
                for (s, fit) in fits.iter().enumerate() { let at = ((HEAD + GAP + s * (GAP + N)) as f64 * q).round() as usize; for (o, z) in sum.iter_mut().zip(&fit[at..]) { *o += z; } }
                let top = (0..starts).max_by(|&i, &j| sum[i].total_cmp(&sum[j])).unwrap(); if sum[top] > LEAST { best.push((sum[top], top, q)); } } }
        best.sort_unstable_by(|a, b| b.0.total_cmp(&a.0)); let mut o: Vec<(f64, f64)> = vec![]; for (_, t, q) in best { let p = (from + t) as f64; if o.iter().all(|x| (x.0 - p).abs() > 40.0) { o.push((p, q)); if o.len() == 3 { break; } } } o
    }
}
