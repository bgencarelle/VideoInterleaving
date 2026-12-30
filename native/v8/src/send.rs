//! Values to sound: one packet of 3,920 samples.
use crate::format::*;

/// the end mark's level. Not as loud as the header: a hot tape then bends it, and the timing read from it.
const MARK: f32 = 0.55;

/// the body's level (mean square root)
const LOUD: f32 = 0.26;
/// Peaks above this would clip somewhere on the way.
const PEAK: f32 = 0.89;
/// Tones above the picture's, 18.2 to 21 kHz, which nobody reads: what goes into them only lowers peaks.
const SPARE: std::ops::Range<usize> = 97..113;
/// Take single peaks down with the spare tones, instead of turning the whole packet down. The picture's own tones
/// stay exactly as they are.
fn tame(body: &mut [f32], most: f32) {
    static WAVES: std::sync::OnceLock<Vec<[f32; 2]>> = std::sync::OnceLock::new(); let w = WAVES.get_or_init(|| (0..N).map(|t| { let a = 2.0 * std::f64::consts::PI * t as f64 / N as f64; [a.cos() as f32, a.sin() as f32] }).collect());
    for o in body.chunks_exact_mut(GAP + N) {
        for _ in 0..30 { let mut over = vec![]; for t in 0..N { let x = o[GAP + t]; if x.abs() > most { over.push((t, x - most.copysign(x))); } } if over.is_empty() { break; }
            for k in SPARE { let (mut a, mut b) = (0f32, 0f32); for &(t, e) in &over { let q = w[k * t % N]; a += e * q[0]; b += e * q[1]; } let g = 1.2 / SPARE.len() as f32; for t in 0..N { let q = w[k * t % N]; o[GAP + t] -= g * (a * q[0] + b * q[1]); } } }
        for t in 0..GAP { o[t] = o[N + t]; } }
}
/// Samples over which one block turns into the next.
const JOIN: usize = 8;
/// A block goes on a little beyond both its ends (it repeats itself) while the next one comes up. A sharp cut between them
/// is heard far above the tones, and what a device with a lower rate makes of that rings into the blocks.
fn soften(body: &mut [f32]) {
    if JOIN == 0 { return; }
    const M: usize = GAP + N; let up: [f32; JOIN] = std::array::from_fn(|j| 0.5 - 0.5 * (std::f32::consts::PI * (j as f32 + 0.5) / JOIN as f32).cos());
    for s in 1..SY { let at = s * M; let mut x = [0f32; JOIN];
        for j in 0..JOIN { let k = at + j - JOIN / 2; let (old, new) = (if k < at { body[k] } else { body[k - N] }, if k < at { body[k + N] } else { body[k] }); x[j] = old + up[j] * (new - old); }
        body[at - JOIN / 2..at + JOIN / 2].copy_from_slice(&x); }
}
/// `values`: two for every cell. Pilots are filled in here.
pub fn packet(f: &Format, values: &[f32], out: &mut [f32]) {
    out.fill(0.0); out[..HEAD].copy_from_slice(&f.head); let body = &mut out[HEAD..HEAD + SY * (GAP + N)];
    for s in 0..SY { let mut x = [0f32; N];
        for b in 0..NB { let k = s * NB + b; let (re, im) = if f.pilot[k] { (PILOT, 0.0) } else { (values[2 * k], values[2 * k + 1]) }; let (c, d) = (re * f.turn_re[k] - im * f.turn_im[k], re * f.turn_im[k] + im * f.turn_re[k]);
            for (x, (p, q)) in x.iter_mut().zip(f.cos[b * N..(b + 1) * N].iter().zip(&f.sin[b * N..(b + 1) * N])) { *x += c * p - d * q; } }
        let o = &mut body[s * (GAP + N)..(s + 1) * (GAP + N)]; for t in 0..N { o[GAP + t] = x[t] * (2.0 / N as f32); } for t in 0..GAP { o[t] = o[N + t]; } }
    let n = body.len() as f32; let mean = body.iter().sum::<f32>() / n; let spread = (body.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / n).sqrt(); tame(body, 0.98 * PEAK * spread / LOUD); soften(body);
    let peak = body.iter().fold(0f32, |m, x| m.max(x.abs())); let g = (LOUD / spread).min(PEAK / peak); for x in body.iter_mut() { *x *= g; }
    let mut p = TAIL_MARK; for (run, v) in [(4, MARK), (8, -MARK), (6, MARK), (6, -MARK)] { out[p..p + run].fill(v); p += run; }
}
