//! Shrinking the source.
use crate::av1::Planes;
use std::sync::{Arc, Mutex};
/// The source, averaged in whole blocks down to at least OVER times what the largest stage needs: red, green, blue
/// in 0..255, then YCbCr. A block average lets false detail through, so it must stay well away from the final size.
const OVER: usize = 4;
/// Pixels taken together.
const PIECE: usize = 32;
/// Red, green, blue to YCbCr (BT.601, full range), in place.
fn ycc(x: &mut [f32], y: &mut [f32], z: &mut [f32]) {
    for (x, (y, z)) in x.iter_mut().zip(y.iter_mut().zip(z.iter_mut())) { let (a, b, c) = (*x, *y, *z); *x = 0.299 * a + 0.587 * b + 0.114 * c; *y = 128.0 - 0.168736 * a - 0.331264 * b + 0.5 * c; *z = 128.0 + 0.5 * a - 0.418688 * b - 0.081312 * c; }
}
/// Room for one source, used again by the next: asking the system for megabytes with every picture costs more than filling them.
static ROOMS: Mutex<Vec<[Vec<f32>; 3]>> = Mutex::new(vec![]);
fn room(n: usize) -> [Vec<f32>; 3] { let mut c = ROOMS.lock().unwrap_or_else(|e| e.into_inner()).pop().unwrap_or_default(); for c in c.iter_mut() { c.resize(n, 0.0); } c }
impl Drop for Rough { fn drop(&mut self) { let mut r = ROOMS.lock().unwrap_or_else(|e| e.into_inner()); if r.len() < 3 { r.push(std::mem::take(&mut self.c)); } } }
struct Rough { h: usize, w: usize, high: f64, wide: f64, c: [Vec<f32>; 3] }
fn rough(rgb: &[u8], h: usize, w: usize, tone: &[f32; 256], need: (usize, usize)) -> Rough {
    let f = (h / (OVER * need.0)).min(w / (OVER * need.1)).max(1); let (oh, ow) = (h.div_ceil(f), w.div_ceil(f));
    let mut c = room(oh * ow); let plain = (0..256).all(|i| tone[i] == i as f32);
    if f == 1 { let [r, g, b] = &mut c;
        for (((p, r), g), b) in rgb.chunks_exact(3 * PIECE).zip(r.chunks_exact_mut(PIECE)).zip(g.chunks_exact_mut(PIECE)).zip(b.chunks_exact_mut(PIECE)) { let p: &[u8; 3 * PIECE] = p.try_into().unwrap();
            if plain { for i in 0..PIECE { r[i] = p[3 * i] as f32; } for i in 0..PIECE { g[i] = p[3 * i + 1] as f32; } for i in 0..PIECE { b[i] = p[3 * i + 2] as f32; } } else { for i in 0..PIECE { r[i] = tone[p[3 * i] as usize]; g[i] = tone[p[3 * i + 1] as usize]; b[i] = tone[p[3 * i + 2] as usize]; } } ycc(r, g, b); }
        for i in h * w / PIECE * PIECE..h * w { r[i] = tone[rgb[3 * i] as usize]; g[i] = tone[rgb[3 * i + 1] as usize]; b[i] = tone[rgb[3 * i + 2] as usize]; } let i = h * w / PIECE * PIECE; ycc(&mut r[i..], &mut g[i..], &mut b[i..]); return Rough { h, w, high: h as f64, wide: w as f64, c }; }
    for y in 0..oh {
        let (a, b) = (y * f, ((y + 1) * f).min(h)); let mut sum = [vec![0f32; ow], vec![0f32; ow], vec![0f32; ow]];
        for r in a..b { let row = &rgb[3 * w * r..3 * w * (r + 1)];
            for (x, px) in row.chunks(3 * f).enumerate() {
                if plain { let mut s = [0u32; 3]; for p in px.chunks_exact(3) { s[0] += p[0] as u32; s[1] += p[1] as u32; s[2] += p[2] as u32; } for k in 0..3 { sum[k][x] += s[k] as f32; } }
                else { let mut s = [0f32; 3]; for p in px.chunks_exact(3) { for k in 0..3 { s[k] += tone[p[k] as usize]; } } for k in 0..3 { sum[k][x] += s[k]; } } } }
        for x in 0..ow { let n = ((b - a) * (((x + 1) * f).min(w) - x * f)) as f32; for k in 0..3 { c[k][y * ow + x] = sum[k][x] / n; } }
        let [r, g, b] = &mut c; let row = y * ow..(y + 1) * ow; ycc(&mut r[row.clone()], &mut g[row.clone()], &mut b[row]);
    }
    Rough { h: oh, w: ow, high: h as f64 / f as f64, wide: w as f64 / f as f64, c }
}
type Weights = Vec<(usize, Vec<f32>)>;
/// Shrinking weights from `len` samples (true length `span`) to `out`: (first sample, weights). Mitchell's cubic
/// (B = C = 1/3). Sharper ones (Catmull-Rom, Lanczos) let more false detail in, and the coder makes noise of it
/// that changes with every packet: this one boils about a fifth less on text and charts. It also softens a little, so
/// nearer to the final size it turns into Catmull-Rom's, and a picture that has the size already goes through untouched.
fn shrink(len: usize, span: f64, out: usize) -> Weights {
    let step = span / out as f64; let wide = step.max(1.0); let b = (step - 1.0).clamp(0.0, 1.0) / 3.0; let c = (1.0 - b) / 2.0;
    let cubic = |x: f64| if x < 1.0 { ((12.0 - 9.0 * b - 6.0 * c) * x * x * x + (12.0 * b + 6.0 * c - 18.0) * x * x + 6.0 - 2.0 * b) / 6.0 } else if x < 2.0 { ((-b - 6.0 * c) * x * x * x + (6.0 * b + 30.0 * c) * x * x - (12.0 * b + 48.0 * c) * x + 8.0 * b + 24.0 * c) / 6.0 } else { 0.0 };
    (0..out).map(|i| { let mid = (i as f64 + 0.5) * step; let a = (mid - 2.0 * wide).floor().max(0.0) as usize; let b = ((mid + 2.0 * wide).ceil() as usize).clamp(a + 1, len);
        let w: Vec<f64> = (a..b).map(|j| cubic(((j as f64 + 0.5 - mid) / wide).abs())).collect(); let n: f64 = w.iter().sum();
        (a, w.iter().map(|x| (x / n) as f32).collect()) }).collect()
}
/// Shrinking weights whose result, enlarged again (Catmull-Rom's cubic: both ends do it so with colour, and the window does
/// nearly the same), comes nearest to the source (least squares). `hold` takes away the halos this makes at strong edges.
fn matched(len: usize, span: f64, out: usize) -> Weights {
    let step = span / out as f64; let at = |j: usize| { let p = ((j as f64 + 0.5) / step - 0.5).min(out as f64 - 0.5); let b = p.floor(); let f = p - b; let (g, k) = (f * f, f * f * f);
        ([-1isize, 0, 1, 2].map(|i| (b as isize + i).clamp(0, out as isize - 1) as usize), [-0.5 * f + g - 0.5 * k, 1.0 - 2.5 * g + 1.5 * k, 0.5 * f + 2.0 * g - 1.5 * k, -0.5 * g + 0.5 * k]) };
    let mut g = vec![vec![0f64; out]; out]; let mut a = vec![vec![0f64; len]; out];
    for j in 0..len { let (i, q) = at(j); for x in 0..4 { a[i[x]][j] += q[x]; for y in 0..4 { g[i[x]][i[y]] += q[x] * q[y]; } } }
    // Gauss-Jordan; g is near a band and well behaved
    for i in 0..out { let d = 1.0 / g[i][i]; for x in g[i].iter_mut().chain(a[i].iter_mut()) { *x *= d; }
        for r in 0..out { if r == i { continue; } let f = g[r][i]; if f.abs() < 1e-9 { continue; } let (gi, ai) = (g[i].clone(), a[i].clone()); for (x, y) in g[r].iter_mut().zip(&gi) { *x -= f * y; } for (x, y) in a[r].iter_mut().zip(&ai) { *x -= f * y; } } }
    // half of it only: all of it makes specks in faces and takes too many bytes
    { let mix = 0.5; for (w, (from, old)) in a.iter_mut().zip(shrink(len, span, out)) { for x in w.iter_mut() { *x *= mix; } for (k, x) in old.iter().enumerate() { w[from + k] += (1.0 - mix) * *x as f64; } } }
    a.iter().map(|w| { let least = 0.004 * w.iter().fold(0f64, |m, x| m.max(x.abs())); let from = w.iter().position(|x| x.abs() > least).unwrap(); let to = w.iter().rposition(|x| x.abs() > least).unwrap() + 1; let n: f64 = w[from..to].iter().sum(); (from, w[from..to].iter().map(|x| (x / n) as f32).collect()) }).collect()
}
/// The same, kept from the last few sizes: every picture of a film asks for the same ones.
fn weights(len: usize, span: f64, out: usize) -> Arc<Weights> {
    type Key = (usize, u64, usize); static KEPT: Mutex<Vec<(Key, Arc<Weights>)>> = Mutex::new(vec![]); let key = (len, span.to_bits(), out); let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(k) = kept.iter().find(|k| k.0 == key) { return k.1.clone(); } let w = Arc::new(if span > 1.2 * out as f64 { matched(len, span, out) } else { shrink(len, span, out) }); if kept.len() >= 64 { kept.remove(0); } kept.push((key, w.clone())); w
}
fn resize(a: &[f32], w: usize, down: &Weights, across: &Weights, out: &mut [f32]) {
    const ROWS: usize = 8; let wide = w.next_multiple_of(PIECE); let mut row = vec![0f32; ROWS * wide]; let mut side = vec![[0f32; ROWS]; w];
    for (down, out) in down.chunks(ROWS).zip(out.chunks_mut(ROWS * across.len())) {
        // down: eight lines at a time, each read once from end to end
        for ((from, ws), row) in down.iter().zip(row.chunks_exact_mut(wide)) { row.fill(0.0); let line = |k: usize| &a[(from + k) * w..(from + k + 1) * w]; let mut k = 0;
            while k + 8 <= ws.len() { let q: [f32; 8] = ws[k..k + 8].try_into().unwrap(); let l: [&[f32]; 8] = std::array::from_fn(|j| line(k + j)); let [a, b, c, d, e, f, g, h] = l;
                for ((((((((s, a), b), c), d), e), f), g), h) in row.iter_mut().zip(a).zip(b).zip(c).zip(d).zip(e).zip(f).zip(g).zip(h) { *s = *s + q[0] * a + q[1] * b + q[2] * c + q[3] * d + q[4] * e + q[5] * f + q[6] * g + q[7] * h; } k += 8; }
            for k in k..ws.len() { let q = ws[k]; for (s, x) in row.iter_mut().zip(line(k)) { *s += q * x; } } }
        // across: eight rows side by side
        let r: [&[f32]; ROWS] = std::array::from_fn(|j| &row[j * wide..j * wide + w]); for (x, side) in side.iter_mut().enumerate() { *side = std::array::from_fn(|j| r[j][x]); }
        for (x, (from, ws)) in across.iter().enumerate() { let mut s = [0f32; ROWS]; for (&q, a) in ws.iter().zip(&side[*from..]) { for j in 0..ROWS { s[j] += q * a[j]; } } for (j, out) in out.chunks_exact_mut(across.len()).enumerate() { out[x] = s[j]; } }
    }
}
/// Keeps every pixel between the least and the most the source has within a pixel's width of it: sharp edges, no halos.
fn hold(a: &[f32], n: (usize, usize), span: (f64, f64), t: &mut [f32], out: (usize, usize)) {
    let ranges = |out: usize, len: usize, span: f64| -> Vec<(usize, usize)> { let s = span / out as f64; (0..out).map(|i| { let m = (i as f64 + 0.5) * s; let from = ((m - s).round().max(0.0) as usize).min(len - 1); (from, ((m + s).round() as usize).clamp(from + 1, len)) }).collect() };
    let across = ranges(out.1, n.1, span.1); let (mut lo, mut hi) = (vec![0f32; n.1], vec![0f32; n.1]);
    for ((from, to), t) in ranges(out.0, n.0, span.0).into_iter().zip(t.chunks_exact_mut(out.1)) {
        let line = |k: usize| &a[k * n.1..(k + 1) * n.1]; lo.copy_from_slice(line(from)); hi.copy_from_slice(line(from));
        for k in from + 1..to { for ((l, h), &v) in lo.iter_mut().zip(hi.iter_mut()).zip(line(k)) { *l = if v < *l { v } else { *l }; *h = if v > *h { v } else { *h }; } }
        for (&(b, e), x) in across.iter().zip(t) { let l = lo[b..e].iter().copied().fold(f32::MAX, |m, v| if v < m { v } else { m }); let h = hi[b..e].iter().copied().fold(f32::MIN, |m, v| if v > m { v } else { m }); *x = x.clamp(l, h); }
    }
}

/// The source in YCbCr (BT.601, full range).
pub struct Source { rough: Rough }
impl Source {
    pub fn new(rgb: &[u8], h: usize, w: usize, brightness: f32, gamma: f32, need: (usize, usize)) -> Source {
        let mut tone = [0f32; 256]; for (i, t) in tone.iter_mut().enumerate() { let mut x = (i as f32 * brightness).clamp(0.0, 255.0); if gamma != 1.0 { x = (x / 255.0).powf(1.0 / gamma) * 255.0; } *t = x; }
        Source { rough: rough(rgb, h, w, &tone, need) }
    }
    /// One plane at a size, -1..1.
    pub fn plane(&self, p: usize, h: usize, w: usize) -> Vec<f32> {
        let r = &self.rough; let mut t = vec![0f32; h * w]; resize(&r.c[p], r.w, &weights(r.h, r.high, h), &weights(r.w, r.wide, w), &mut t); if p == 0 { hold(&r.c[p], (r.h, r.w), (r.high, r.wide), &mut t, (h, w)); } for x in t.iter_mut() { *x = x.clamp(0.0, 255.0) / 127.5 - 1.0; } t
    }
}
/// Brightness is coded at this share of its range, so that colour gets a finer step than brightness: at an
/// equal step small coloured things come out grey in places.
pub const LUMA: f32 = 0.5;
/// Colour at full size (cut = 1) in turn at this share of its range: at more it takes too much from the brightness.
pub fn colour(cut: usize) -> f32 { if cut == 1 { 0.38 } else { 1.0 } }
impl Source {
    /// Step one of two: the one picture that everything in a packet is about, at the size of its finest part, as near to
    /// the source as that size allows. Step two, the coding, only ever looks at this.
    pub fn ideal(&self, s: (usize, usize)) -> Source {
        let c = std::array::from_fn(|p| self.plane(p, s.0, s.1).into_iter().map(|x| (x + 1.0) * 127.5).collect());
        Source { rough: Rough { h: s.0, w: s.1, high: s.0 as f64, wide: s.1 as f64, c } }
    }
    /// The picture at a size for the coder: 10 bits, colour at half size (cut = 2) or full.
    pub fn planes(&self, s: (usize, usize), cut: usize) -> Planes { self.planes_at(s, cut, colour(cut)) }
    pub fn planes_at(&self, s: (usize, usize), cut: usize, share: f32) -> Planes {
        let mut o = Planes::new(s.0, s.1, cut); o.share = share; for p in 0..3 { let (h, w) = o.shape(p); let (k, mid) = if p == 0 { (511.5 * LUMA, 511.5 * LUMA) } else { (511.5 * share, 511.5) }; for (o, x) in o.plane_mut(p).iter_mut().zip(self.plane(p, h, w)) { *o = (x * k + mid + 0.5) as u16; } } o
    }
}
