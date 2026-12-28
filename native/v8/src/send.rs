//! Values to sound: one packet of 3,920 samples.
use crate::format::*;

/// the end mark's level. Not as loud as the header: a hot tape then bends it, and the timing read from it.
const MARK: f32 = 0.55;

/// `values`: two for every cell. Pilots are filled in here.
pub fn packet(f: &Format, values: &[f32], out: &mut [f32]) {
    out.fill(0.0); out[..HEAD].copy_from_slice(&f.head); let body = &mut out[HEAD..HEAD + SY * (GAP + N)];
    for s in 0..SY { let mut x = [0f32; N];
        for b in 0..NB { let k = s * NB + b; let (re, im) = if f.pilot[k] { (PILOT, 0.0) } else { (values[2 * k], values[2 * k + 1]) }; let (c, d) = (re * f.turn_re[k] - im * f.turn_im[k], re * f.turn_im[k] + im * f.turn_re[k]);
            for (x, (p, q)) in x.iter_mut().zip(f.cos[b * N..(b + 1) * N].iter().zip(&f.sin[b * N..(b + 1) * N])) { *x += c * p - d * q; } }
        let o = &mut body[s * (GAP + N)..(s + 1) * (GAP + N)]; for t in 0..N { o[GAP + t] = x[t] * (2.0 / N as f32); } for t in 0..GAP { o[t] = o[N + t]; } }
    let n = body.len() as f32; let mean = body.iter().sum::<f32>() / n; let spread = (body.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / n).sqrt(); let peak = body.iter().fold(0f32, |m, x| m.max(x.abs()));
    let g = (0.2 / spread).min(0.7 / peak); for x in body.iter_mut() { *x *= g; }
    let mut p = TAIL_MARK; for (run, v) in [(4, MARK), (8, -MARK), (6, MARK), (6, -MARK)] { out[p..p + run].fill(v); p += run; }
}
