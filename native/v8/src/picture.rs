//! Pictures: shrinking the source, and to patterns (a cosine transform of the whole picture) and back.
use crate::av1::Planes;
/// The source, averaged down to a little over what the largest stage needs: red, green, blue in 0..255.
struct Rough { h: usize, w: usize, high: f64, wide: f64, c: [Vec<f32>; 3] }
fn rough(rgb: &[u8], h: usize, w: usize, tone: &[f32; 256], need: (usize, usize)) -> Rough {
    let f = (h / (2 * need.0)).min(w / (2 * need.1)).max(1); let (oh, ow) = (h.div_ceil(f), w.div_ceil(f));
    let mut c = [vec![0f32; oh * ow], vec![0f32; oh * ow], vec![0f32; oh * ow]]; let plain = (0..256).all(|i| tone[i] == i as f32);
    for y in 0..oh {
        let (a, b) = (y * f, ((y + 1) * f).min(h)); let mut sum = [vec![0f32; ow], vec![0f32; ow], vec![0f32; ow]];
        for r in a..b { let row = &rgb[3 * w * r..3 * w * (r + 1)];
            for (x, px) in row.chunks(3 * f).enumerate() {
                if plain { let mut s = [0u32; 3]; for p in px.chunks_exact(3) { s[0] += p[0] as u32; s[1] += p[1] as u32; s[2] += p[2] as u32; } for k in 0..3 { sum[k][x] += s[k] as f32; } }
                else { let mut s = [0f32; 3]; for p in px.chunks_exact(3) { for k in 0..3 { s[k] += tone[p[k] as usize]; } } for k in 0..3 { sum[k][x] += s[k]; } } } }
        for x in 0..ow { let n = ((b - a) * (((x + 1) * f).min(w) - x * f)) as f32; for k in 0..3 { c[k][y * ow + x] = sum[k][x] / n; } }
    }
    Rough { h: oh, w: ow, high: h as f64 / f as f64, wide: w as f64 / f as f64, c }
}
/// Shrinking weights from `len` samples (true length `span`) to `out`: (first sample, weights). A cubic (B=0,
/// C=1/2): as sharp as Lanczos on these small pictures, with half its halo.
fn shrink(len: usize, span: f64, out: usize) -> Vec<(usize, Vec<f32>)> {
    let step = span / out as f64; let wide = step.max(1.0); let cubic = |x: f64| if x < 1.0 { (1.5 * x - 2.5) * x * x + 1.0 } else if x < 2.0 { ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0 } else { 0.0 };
    (0..out).map(|i| { let mid = (i as f64 + 0.5) * step; let a = (mid - 2.0 * wide).floor().max(0.0) as usize; let b = ((mid + 2.0 * wide).ceil() as usize).clamp(a + 1, len);
        let w: Vec<f64> = (a..b).map(|j| cubic(((j as f64 + 0.5 - mid) / wide).abs())).collect(); let n: f64 = w.iter().sum();
        (a, w.iter().map(|x| (x / n) as f32).collect()) }).collect()
}
fn resize(a: &[f32], w: usize, down: &[(usize, Vec<f32>)], across: &[(usize, Vec<f32>)], out: &mut [f32]) {
    let mut row = vec![0f32; w];
    for ((from, ws), o) in down.iter().zip(out.chunks_exact_mut(across.len())) {
        row.fill(0.0); for (k, &q) in ws.iter().enumerate() { for (r, x) in row.iter_mut().zip(&a[(from + k) * w..(from + k + 1) * w]) { *r += q * x; } }
        for ((from, ws), o) in across.iter().zip(o) { *o = ws.iter().zip(&row[*from..]).map(|(q, x)| q * x).sum(); } }
}

/// The source in YCbCr (BT.601, full range).
pub struct Source { rough: Rough }
impl Source {
    pub fn new(rgb: &[u8], h: usize, w: usize, brightness: f32, gamma: f32, need: (usize, usize)) -> Source {
        let mut tone = [0f32; 256]; for (i, t) in tone.iter_mut().enumerate() { let mut x = (i as f32 * brightness).clamp(0.0, 255.0); if gamma != 1.0 { x = (x / 255.0).powf(1.0 / gamma) * 255.0; } *t = x; }
        let mut r = rough(rgb, h, w, &tone, need);
        for i in 0..r.h * r.w { let (a, b, c) = (r.c[0][i], r.c[1][i], r.c[2][i]); r.c[0][i] = 0.299 * a + 0.587 * b + 0.114 * c; r.c[1][i] = 128.0 - 0.168736 * a - 0.331264 * b + 0.5 * c; r.c[2][i] = 128.0 + 0.5 * a - 0.418688 * b - 0.081312 * c; }
        Source { rough: r }
    }
    /// One plane at a size, -1..1.
    pub fn plane(&self, p: usize, h: usize, w: usize) -> Vec<f32> {
        let r = &self.rough; let mut t = vec![0f32; h * w]; resize(&r.c[p], r.w, &shrink(r.h, r.high, h), &shrink(r.w, r.wide, w), &mut t); for x in t.iter_mut() { *x = x.clamp(0.0, 255.0) / 127.5 - 1.0; } t
    }
}
/// Brightness is coded at this share of its range, so that colour gets a finer step than brightness: at an
/// equal step small coloured things come out grey in places.
pub const LUMA: f32 = 0.5;
impl Source {
    /// The picture at a size for the coder: 10 bits, colour at half size.
    pub fn planes(&self, s: (usize, usize)) -> Planes {
        let mut o = Planes::new(s.0, s.1); for p in 0..3 { let (h, w) = o.shape(p); let k = 511.5 * if p == 0 { LUMA } else { 1.0 }; for (o, x) in o.plane_mut(p).iter_mut().zip(self.plane(p, h, w)) { *o = ((x + 1.0) * k + 0.5) as u16; } } o
    }
}
/// Cosine patterns of a side of `n` samples, the first `k` of them: k x n, each with mean square 1.
fn waves(n: usize, k: usize) -> Vec<f32> { let mut o = vec![0f32; k * n]; for u in 0..k { let a = if u == 0 { 1.0 } else { std::f64::consts::SQRT_2 }; for i in 0..n { o[u * n + i] = (a * (std::f64::consts::PI * ((2 * i + 1) * u % (4 * n)) as f64 / (2 * n) as f64).cos()) as f32; } } o }
/// Between a grid of h x w patterns and a picture `fine` times as large.
pub struct Transform { h: usize, w: usize, fine: usize, down: Vec<f32>, across: Vec<f32> }
/// strength of a pattern that fills the whole range
pub const FULL: f32 = 100.0;
impl Transform {
    pub fn new(h: usize, w: usize, fine: usize) -> Transform { Transform { h, w, fine, down: waves(fine * h, h), across: waves(fine * w, w) } }
    pub fn patterns(&self, x: &[f32]) -> Vec<f32> {
        let (h, w, hh, ww) = (self.h, self.w, self.h * self.fine, self.w * self.fine); let mut t = vec![0f32; h * ww]; let mut o = vec![0f32; h * w];
        for u in 0..h { let d = &self.down[u * hh..(u + 1) * hh]; let t = &mut t[u * ww..(u + 1) * ww]; for y in 0..hh / 2 { let (a, b) = (&x[y * ww..(y + 1) * ww], &x[(hh - 1 - y) * ww..(hh - y) * ww]); let q = d[y]; if u % 2 == 0 { for i in 0..ww { t[i] += q * (a[i] + b[i]); } } else { for i in 0..ww { t[i] += q * (a[i] - b[i]); } } } }
        let k = FULL / (hh * ww) as f32; for u in 0..h { let t = &t[u * ww..(u + 1) * ww]; for v in 0..w { o[u * w + v] = k * dot(t, &self.across[v * ww..(v + 1) * ww]); } } o
    }
    /// Only for fine = 1.
    pub fn picture(&self, c: &[f32], o: &mut [f32]) {
        let (h, w) = (self.h, self.w); let mut t = vec![0f32; h * w];
        for u in 0..h { let r = &mut t[u * w..(u + 1) * w]; for v in 0..w { let q = c[u * w + v] / FULL; if q != 0.0 { for (r, a) in r.iter_mut().zip(&self.across[v * w..(v + 1) * w]) { *r += q * a; } } } }
        let mut even = vec![0f32; w]; let mut odd = vec![0f32; w];
        for y in 0..h / 2 { even.fill(0.0); odd.fill(0.0); for u in 0..h { let q = self.down[u * h + y]; let s = if u % 2 == 0 { &mut even } else { &mut odd }; for (s, t) in s.iter_mut().zip(&t[u * w..(u + 1) * w]) { *s += q * t; } }
            for x in 0..w { o[y * w + x] = even[x] + odd[x]; o[(h - 1 - y) * w + x] = even[x] - odd[x]; } }
    }
}
fn dot(a: &[f32], b: &[f32]) -> f32 { let mut s = [0f32; 16]; for (a, b) in a.chunks_exact(16).zip(b.chunks_exact(16)) { for i in 0..16 { s[i] += a[i] * b[i]; } } let n = a.len() / 16 * 16; s.iter().sum::<f32>() + a[n..].iter().zip(&b[n..]).map(|(x, y)| x * y).sum::<f32>() }
