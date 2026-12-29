//! Shrinking the source.
use crate::{av1::Planes, format::STAGES};
/// The source, averaged in whole blocks down to at least OVER times what the largest stage needs: red, green, blue
/// in 0..255. A block average lets false detail through, so it must stay well away from the final size.
const OVER: usize = 4;
struct Rough { h: usize, w: usize, high: f64, wide: f64, c: [Vec<f32>; 3] }
fn rough(rgb: &[u8], h: usize, w: usize, tone: &[f32; 256], need: (usize, usize)) -> Rough {
    let f = (h / (OVER * need.0)).min(w / (OVER * need.1)).max(1); let (oh, ow) = (h.div_ceil(f), w.div_ceil(f));
    let mut c = [vec![0f32; oh * ow], vec![0f32; oh * ow], vec![0f32; oh * ow]]; let plain = (0..256).all(|i| tone[i] == i as f32);
    if f == 1 { let [r, g, b] = &mut c; for ((p, r), (g, b)) in rgb.chunks_exact(3).zip(r.iter_mut()).zip(g.iter_mut().zip(b.iter_mut())) { *r = tone[p[0] as usize]; *g = tone[p[1] as usize]; *b = tone[p[2] as usize]; } return Rough { h, w, high: h as f64, wide: w as f64, c }; }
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
/// Shrinking weights from `len` samples (true length `span`) to `out`: (first sample, weights). Mitchell's cubic
/// (B = C = 1/3). Sharper ones (Catmull-Rom, Lanczos) let more false detail in, and the coder makes noise of it
/// that changes with every packet: this one boils about a fifth less on text and charts.
fn shrink(len: usize, span: f64, out: usize) -> Vec<(usize, Vec<f32>)> {
    let step = span / out as f64; let wide = step.max(1.0); let cubic = |x: f64| if x < 1.0 { (7.0 * x * x * x - 12.0 * x * x + 16.0 / 3.0) / 6.0 } else if x < 2.0 { (-7.0 / 3.0 * x * x * x + 12.0 * x * x - 20.0 * x + 32.0 / 3.0) / 6.0 } else { 0.0 };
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
        let [x, y, z] = &mut r.c;
        for (x, (y, z)) in x.iter_mut().zip(y.iter_mut().zip(z.iter_mut())) { let (a, b, c) = (*x, *y, *z); *x = 0.299 * a + 0.587 * b + 0.114 * c; *y = 128.0 - 0.168736 * a - 0.331264 * b + 0.5 * c; *z = 128.0 + 0.5 * a - 0.418688 * b - 0.081312 * c; }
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
/// How much of its faint brightness detail each stage gets on top: the coder drops that first, and what is left
/// then looks like wax. Strong edges (over EDGE levels) and noise (under NOISE) are left as they are. Twice this
/// keeps more but makes still parts of film change more with every packet.
const LIFT: [f32; STAGES] = [0.6, 0.5, 0.2];
const EDGE: f32 = 8.0;
const NOISE: f32 = 1.2;
/// Averages over 2r + 1 samples each way.
fn mean(a: &[f32], h: usize, w: usize, r: usize) -> Vec<f32> {
    let one = |a: &[f32], n: usize, m: usize| { let mut o = vec![0f32; n * m]; for i in 0..n { for j in 0..m { let (b, e) = (j.saturating_sub(r), (j + r + 1).min(m)); o[j * n + i] = a[i * m + b..i * m + e].iter().sum::<f32>() / (e - b) as f32; } } o };
    one(&one(a, h, w), w, h)
}
impl Source {
    /// The picture as a stage codes it: with its faint detail lifted.
    pub fn lifted(&self, s: (usize, usize), stage: usize) -> Planes {
        let mut p = self.planes(s); let (h, w) = s; let full = 1023.0 * LUMA; let k = 255.0 / full; let x: Vec<f32> = p.plane(0).iter().map(|&v| v as f32 * k).collect();
        let d: Vec<f32> = x.iter().zip(mean(&mean(&x, h, w, 2), h, w, 1)).map(|(a, b)| a - b).collect(); let power = mean(&d.iter().map(|v| v * v).collect::<Vec<_>>(), h, w, 2);
        for (i, o) in p.plane_mut(0).iter_mut().enumerate() { let e = power[i]; let g = LIFT[stage] * (e / (e + NOISE * NOISE)) * (EDGE * EDGE / (e + EDGE * EDGE)); *o = ((x[i] + g * d[i]) / k + 0.5).clamp(0.0, full + 0.5) as u16; }
        p
    }
}
