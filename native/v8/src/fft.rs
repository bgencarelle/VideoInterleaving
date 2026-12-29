//! A block's sound to its tones and back: transforms of 256 points, several at once so that every step is one
//! vector instruction. Two blocks share one transform, as its real and its imaginary part.
use crate::format::*;

type Lanes<const L: usize> = [[f32; L]; N];
pub struct Fft<const L: usize> { pub re: Box<Lanes<L>>, pub im: Box<Lanes<L>>, or: Box<Lanes<L>>, oi: Box<Lanes<L>>, turns: Vec<[f32; 6]> }
#[inline(always)]
fn add<const L: usize>(a: &[f32; L], b: &[f32; L]) -> [f32; L] { std::array::from_fn(|j| a[j] + b[j]) }
#[inline(always)]
fn sub<const L: usize>(a: &[f32; L], b: &[f32; L]) -> [f32; L] { std::array::from_fn(|j| a[j] - b[j]) }
/// (a + bi) times (c + di)
#[inline(always)]
fn turned<const L: usize>(a: &[f32; L], b: &[f32; L], c: f32, d: f32) -> ([f32; L], [f32; L]) { (std::array::from_fn(|j| a[j] * c - b[j] * d), std::array::from_fn(|j| a[j] * d + b[j] * c)) }

fn run<const L: usize>(turns: &[[f32; 6]], xr: &mut Lanes<L>, xi: &mut Lanes<L>, yr: &mut Lanes<L>, yi: &mut Lanes<L>) {
    let (mut n, mut s, mut at) = (N, 1, 0); let mut x = (xr, xi); let mut y = (yr, yi);
    while n > 1 { let m = n / 4;
        for p in 0..m { let w = turns[at + p];
            for q in 0..s { let i = [0, 1, 2, 3].map(|k| q + s * (p + k * m) & N - 1); let o = [0, 1, 2, 3].map(|k| q + s * (4 * p + k) & N - 1);
                let (ar, ai, br, bi, cr, ci, dr, di) = (&x.0[i[0]], &x.1[i[0]], &x.0[i[1]], &x.1[i[1]], &x.0[i[2]], &x.1[i[2]], &x.0[i[3]], &x.1[i[3]]);
                let (pr, pi, mr, mi) = (add(ar, cr), add(ai, ci), sub(ar, cr), sub(ai, ci)); let (qr, qi, jr, ji) = (add(br, dr), add(bi, di), sub(bi, di), sub(dr, br));      // j: -i (b - d)
                y.0[o[0]] = add(&pr, &qr); y.1[o[0]] = add(&pi, &qi);
                let (r, i) = turned(&add(&mr, &jr), &add(&mi, &ji), w[0], w[1]); y.0[o[1]] = r; y.1[o[1]] = i;
                let (r, i) = turned(&sub(&pr, &qr), &sub(&pi, &qi), w[2], w[3]); y.0[o[2]] = r; y.1[o[2]] = i;
                let (r, i) = turned(&sub(&mr, &jr), &sub(&mi, &ji), w[4], w[5]); y.0[o[3]] = r; y.1[o[3]] = i; } }
        at += m; n = m; s *= 4; std::mem::swap(&mut x, &mut y); }
}
impl<const L: usize> Fft<L> {
    pub fn new() -> Fft<L> {
        let mut turns = vec![]; let mut n = N; while n > 1 { for p in 0..n / 4 { let mut w = [0f32; 6]; for k in 1..4 { let (s, c) = (-2.0 * std::f64::consts::PI * (k * p) as f64 / n as f64).sin_cos(); w[2 * k - 2] = c as f32; w[2 * k - 1] = s as f32; } turns.push(w); } n /= 4; }
        let z = || Box::new([[0f32; L]; N]); Fft { re: z(), im: z(), or: z(), oi: z(), turns }
    }
    /// Sound to tones: e^(-i w t)
    pub fn forward(&mut self) { run(&self.turns, &mut self.re, &mut self.im, &mut self.or, &mut self.oi); }
    /// Tones to sound: e^(+i w t)
    pub fn back(&mut self) { run(&self.turns, &mut self.im, &mut self.re, &mut self.oi, &mut self.or); }
    /// After `forward`: tone `f` (1..N/2) of the first and of the second block in every lane, as (re, im, re, im).
    #[inline(always)]
    pub fn both(&self, f: usize) -> [[f32; L]; 4] {
        let (a, b, c, d) = (&self.re[f], &self.im[f], &self.re[N - f], &self.im[N - f]);
        [std::array::from_fn(|j| 0.5 * (a[j] + c[j])), std::array::from_fn(|j| 0.5 * (b[j] - d[j])), std::array::from_fn(|j| 0.5 * (b[j] + d[j])), std::array::from_fn(|j| 0.5 * (c[j] - a[j]))]
    }
}
/// All blocks of one packet, eight pairs of which one and a half stay empty.
pub struct Blocks(Fft<8>);
impl Blocks {
    pub fn new() -> Blocks { Blocks(Fft::new()) }
    /// `x`: SY x N samples -> what every cell holds: the sum of x e^(-i w t)
    pub fn tones(&mut self, x: &[f32], mut cell: impl FnMut(usize, f32, f32)) {
        let f = &mut self.0; for t in 0..N { for j in 0..8 { let (a, b) = (2 * j * N + t, (2 * j + 1) * N + t); f.re[t][j] = if a < SY * N { x[a] } else { 0.0 }; f.im[t][j] = if b < SY * N { x[b] } else { 0.0 }; } }
        f.forward(); for b in 0..NB { let v = f.both(b + B0); for s in 0..SY { let k = 2 * (s % 2); cell(s * NB + b, v[k][s / 2], v[k + 1][s / 2]); } }
    }
    /// The other way: `x` becomes the sum of (re cos w t - im sin w t) of every cell.
    pub fn sound(&mut self, cell: impl Fn(usize) -> (f32, f32), x: &mut [f32]) {
        let f = &mut self.0; f.re.fill([0.0; 8]); f.im.fill([0.0; 8]);
        for s in 0..SY { let j = s / 2; for b in 0..NB { let (r, i) = cell(s * NB + b); let (r, i) = (0.5 * r, 0.5 * i); let (p, q) = (b + B0, N - b - B0);
            if s % 2 == 0 { f.re[p][j] += r; f.im[p][j] += i; f.re[q][j] += r; f.im[q][j] -= i; } else { f.re[p][j] -= i; f.im[p][j] += r; f.re[q][j] += i; f.im[q][j] += r; } } }
        f.back(); for t in 0..N { for s in 0..SY { x[s * N + t] = if s % 2 == 0 { f.re[t][s / 2] } else { f.im[t][s / 2] }; } }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn the_same_as_term_by_term() {
        let mut r = crate::block::Rng::new(1); let mut x: Vec<f32> = (0..SY * N).map(|_| r.below(2000) as f32 / 1000.0 - 1.0).collect(); let mut b = Blocks::new(); let mut got = vec![(0f32, 0f32); CELLS]; b.tones(&x, |k, p, q| got[k] = (p, q));
        let w = |b: usize, t: usize| (2.0 * std::f64::consts::PI * ((b + B0) * t % N) as f64 / N as f64).sin_cos();
        for k in 0..CELLS { let (mut p, mut q) = (0f64, 0f64); for t in 0..N { let (s, c) = w(k % NB, t); let v = x[k / NB * N + t] as f64; p += v * c; q -= v * s; } assert!((p - got[k].0 as f64).abs() < 2e-5 && (q - got[k].1 as f64).abs() < 2e-5, "{k} {p} {q} {:?}", got[k]); }
        let c: Vec<(f32, f32)> = got.iter().map(|v| (v.0 / 16.0, v.1 / 16.0)).collect(); b.sound(|k| c[k], &mut x);
        for s in 0..SY { for t in 0..N { let mut p = 0f64; for b in 0..NB { let (n, m) = w(b, t); let v = c[s * NB + b]; p += v.0 as f64 * m - v.1 as f64 * n; } assert!((p - x[s * N + t] as f64).abs() < 2e-5, "{s} {t} {p} {}", x[s * N + t]); } }
    }
}
