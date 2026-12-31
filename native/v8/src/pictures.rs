//! The picture and its bytes. Compressed once (csrc/coder.c), the most important first, so the bytes may be cut off
//! anywhere: every further one only makes the picture sharper. A packet holds them in parts (grids.rs), in this order.
use crate::format::{size, tall, ALL_STRETCHES, SHOWN};
use crate::picture::Source;

extern "C" { fn coder_ready(tables: *const u8); fn coder_pack(px: *const f32, out: *mut u8, cap: i32); fn coder_unpack(from: *const u8, n: i32, px: *mut f32); }
/// The C code works in memory of its own: one picture at a time.
fn coder() -> std::sync::MutexGuard<'static, ()> {
    static ONE: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
    ONE.get_or_init(|| { unsafe { coder_ready(include_bytes!("coder.bin").as_ptr()) }; std::sync::Mutex::new(()) }).lock().unwrap_or_else(|e| e.into_inner())
}
/// Brightness, and colour at half size, one after the other: -127.5..127.5.
const VALUES: usize = SHOWN.0 * SHOWN.1 * 3 / 2;
/// A picture as it is shown: three planes of one size, -1..1.
pub struct Shown { pub h: usize, pub w: usize, pub data: Vec<f32> }

/// Tall pictures lie on their side while they are coded. `h`, `w`: of `a`.
fn turned(a: &[f32], h: usize, w: usize, out: &mut [f32]) { for (y, row) in a.chunks_exact(w).enumerate() { for (x, &v) in row.iter().enumerate() { out[x * h + y] = v; } } }
/// Twice as high and wide, with the sharp cubic (B = 0, C = 1/2).
fn doubled(a: &[f32], h: usize, w: usize, out: &mut [f32]) {
    const Q: [f32; 4] = [-0.0703125, 0.8671875, 0.2265625, -0.0234375]; let mut t = vec![0f32; h * 2 * w];
    for (r, o) in a.chunks_exact(w).zip(t.chunks_exact_mut(2 * w)) { let mut e = vec![r[0]; w + 4]; e[2..w + 2].copy_from_slice(r); e[w + 2] = r[w - 1]; e[w + 3] = r[w - 1];
        for (o, e) in o.chunks_exact_mut(2).zip(e.windows(5)) { o[0] = Q[3] * e[0] + Q[2] * e[1] + Q[1] * e[2] + Q[0] * e[3]; o[1] = Q[0] * e[1] + Q[1] * e[2] + Q[2] * e[3] + Q[3] * e[4]; } }
    for (y, o) in out.chunks_exact_mut(2 * w).enumerate() { let at = |d: isize| { let k = ((y / 2) as isize + d).clamp(0, h as isize - 1) as usize; &t[k * 2 * w..(k + 1) * 2 * w] };
        let r = if y % 2 == 0 { [at(1), at(0), at(-1), at(-2)] } else { [at(-1), at(0), at(1), at(2)] }; for (x, o) in o.iter_mut().enumerate() { *o = Q[0] * r[0][x] + Q[1] * r[1][x] + Q[2] * r[2][x] + Q[3] * r[3][x]; } }
}
fn shown(aspect: usize, px: &[f32]) -> Shown {
    let (h, w) = SHOWN; let n = h * w; let mut flat = vec![0f32; 3 * n]; flat[..n].copy_from_slice(&px[..n]);
    for (o, c) in flat[n..].chunks_exact_mut(n).zip(px[n..].chunks_exact(n / 4)) { doubled(c, h / 2, w / 2, o); }
    for x in &mut flat { *x = (*x * (1.0 / 127.5)).clamp(-1.0, 1.0); }
    if tall(aspect) { let mut data = vec![0f32; 3 * n]; for (a, o) in flat.chunks_exact(n).zip(data.chunks_exact_mut(n)) { turned(a, h, w, o); } flat = data; }
    let (h, w) = size(aspect); Shown { h, w, data: flat }
}
/// -> the bytes and, when `keep` is set, what a receiver makes of them if everything arrives.
pub fn compress(src: &Source, aspect: usize, keep: bool) -> (Vec<u8>, Option<Shown>) {
    let (h, w) = size(aspect); let mut px = vec![0f32; VALUES]; let mut at = 0;
    for p in 0..3 { let (h, w) = if p == 0 { (h, w) } else { (h / 2, w / 2) }; let a = src.plane(p, h, w); let o = &mut px[at..at + h * w]; if tall(aspect) { turned(&a, h, w, o); } else { o.copy_from_slice(&a); } at += h * w; }
    for x in &mut px { *x *= 127.5; }
    let mut all = vec![0u8; ALL_STRETCHES]; { let _one = coder(); unsafe { coder_pack(px.as_ptr(), all.as_mut_ptr(), all.len() as i32); if keep { coder_unpack(all.as_ptr(), all.len() as i32, px.as_mut_ptr()); } } }
    (all, keep.then(|| shown(aspect, &px)))
}
/// The bytes that arrived, from the first on -> the picture.
pub fn restore(aspect: usize, bytes: &[u8]) -> Shown { let mut px = vec![0f32; VALUES]; { let _one = coder(); unsafe { coder_unpack(bytes.as_ptr(), bytes.len() as i32, px.as_mut_ptr()); } } shown(aspect, &px) }
