//! Values to sound: one packet of 3,920 samples.
use crate::fft::Blocks;
use crate::format::*;
use crate::receive::fade;

/// the end mark's level. Not as loud as the header: a hot tape then bends it, and the timing read from it.
const MARK: f32 = 0.55;

/// the body's level (mean square root)
const LOUD: f32 = 0.26;
/// Peaks above this would clip somewhere on the way.
const PEAK: f32 = 0.89;
/// Tones right above the picture's, which nobody reads: what goes into them only lowers peaks.
const SPARE: std::ops::Range<usize> = NB + 2..NB + 6;
/// Peaks may be so much higher than the loudest a packet at full level can have; the packet is then turned down.
const QUIETER: f32 = 1.06;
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
/// Nothing is sent above this (Hz): AAC spends bits on whatever there is up to 20 kHz and more, and has fewer left for the tones.
#[cfg(not(feature = "fast-30"))]
const TOP: f64 = 19000.0;
#[cfg(feature = "fast-30")]
const TOP: f64 = 21900.0;     // of 48: 20.1 kHz at 44.1
const TAPS: usize = 129;
/// Each brings all but 1.6% of what is missing back.
const ROUNDS: usize = 4;
/// The end mark's edges are rounded over so many samples, the same way.
const ROUND: usize = 17;
fn round() -> &'static [f32; ROUND] { static H: std::sync::OnceLock<[f32; ROUND]> = std::sync::OnceLock::new(); H.get_or_init(|| { let h = sinc::<{ ROUND / 2 + 1 }>(10000.0, 5.0); std::array::from_fn(|j| 0.9 * h[j.abs_diff(ROUND / 2)]) }) }
fn lowpass() -> &'static [f32; TAPS / 2 + 1] { static H: std::sync::OnceLock<[f32; TAPS / 2 + 1]> = std::sync::OnceLock::new(); H.get_or_init(|| sinc(TOP, 7.0)) }
/// A windowed sinc (Kaiser, `b`), one half of it and the middle.
fn sinc<const H: usize>(top: f64, b: f64) -> [f32; H] {
    let bessel = |x: f64| { let (mut s, mut t) = (1.0, 1.0); for k in 1..40 { t *= (x / 2.0 / k as f64).powi(2); s += t; } s }; let m = (H - 1) as f64; let w = 2.0 * top / 48000.0;
    let h: [f64; H] = std::array::from_fn(|k| { let k = k as f64; let a = std::f64::consts::PI * w * k; (if k == 0.0 { w } else { w * a.sin() / a }) * bessel(b * (1.0 - (k / m) * (k / m)).sqrt()) });
    let all = h[0] + 2.0 * h[1..].iter().sum::<f64>(); h.map(|x| (x / all) as f32)
}
/// Take off what lies above the tones, without touching what the receiver reads. So steep a filter is longer than the gap
/// between two blocks and runs them into each other; but the sender knows them all. So it reads the filtered blocks as the
/// receiver will, adds what each tone lacks, filters again, and so on: what is left over shrinks every time.
/// `out`: the packet, whose blocks begin at HEAD, with nothing else within half a filter of them that matters.
fn band(blocks: &mut Blocks, out: &mut [f32]) {
    const M: usize = GAP + N; const R: usize = TAPS / 2; const L: usize = SY * M; let (h, up) = (lowpass(), fade());
    let mut y = vec![0f32; L + 4 * R]; y[2 * R..2 * R + L].copy_from_slice(&out[HEAD..HEAD + L]); let mut z = vec![0f32; L + 4 * R]; let mut x = vec![0f32; SY * N];
    let read = |y: &[f32], x: &mut [f32], blocks: &mut Blocks, cell: &mut dyn FnMut(usize, f32, f32)| {
        for s in 0..SY { let b = &y[2 * R + s * M..][..M]; let x = &mut x[s * N..(s + 1) * N]; x.copy_from_slice(&b[GAP / 2..GAP / 2 + N]); for j in 0..GAP { x[(j + N - GAP / 2) % N] = up[j] * b[j] + (1.0 - up[j]) * b[j + N]; } }
        blocks.tones(x, |k, p, q| cell(k, p, q)); };
    let mut want = vec![(0f32, 0f32); CELLS]; read(&y, &mut x, blocks, &mut |k, p, q| want[k] = (p, q));
    // `z` through the filter, onto `y`
    let pass = |z: &[f32], y: &mut [f32]| { let n = L + 2 * R; let mut o = vec![0f32; n]; for (o, &v) in o.iter_mut().zip(&z[R..]) { *o = h[0] * v; } for k in 1..=R { let (a, b) = (&z[R - k..][..n], &z[R + k..][..n]); let h = h[k]; for i in 0..n { o[i] += h * (a[i] + b[i]); } } for (y, o) in y[R..].iter_mut().zip(&o) { *y += o; } };
    std::mem::swap(&mut y, &mut z); pass(&z, &mut y); let mut lack = vec![(0f32, 0f32); CELLS]; let mut more = vec![0f32; L];
    for _ in 0..ROUNDS {
        read(&y, &mut x, blocks, &mut |k, p, q| lack[k] = (2.0 / N as f32 * (want[k].0 - p), 2.0 / N as f32 * (want[k].1 - q)));
        blocks.sound(|k| lack[k], &mut x); for s in 0..SY { for t in 0..M { more[s * M + t] = x[s * N + (t + GAP / 2 + N - GAP) % N]; } } soften(&mut more); z[2 * R..2 * R + L].copy_from_slice(&more); pass(&z, &mut y);
    }
    let top = y.iter().fold(0f32, |m, v| m.max(v.abs())); if top > PEAK { for v in y.iter_mut() { *v *= PEAK / top; } }
    out[HEAD..HEAD + L].fill(0.0); for (o, v) in out[HEAD - R..HEAD + L + R].iter_mut().zip(&y[R..]) { *o += v; }
}
/// `values`: two for every cell. Pilots are filled in here.
pub fn packet(blocks: &mut Blocks, f: &Format, values: &[f32], out: &mut [f32]) {
    out.fill(0.0); out[..HEAD].copy_from_slice(&f.head); let body = &mut out[HEAD..HEAD + SY * (GAP + N)];
    for s in 0..SY { let mut x = [0f32; N];
        for b in 0..NB { let k = s * NB + b; let (re, im) = if f.pilot[k] { (PILOT, 0.0) } else { (values[2 * k], values[2 * k + 1]) }; let (c, d) = (re * f.turn_re[k] - im * f.turn_im[k], re * f.turn_im[k] + im * f.turn_re[k]);
            for (x, (p, q)) in x.iter_mut().zip(f.cos[b * N..(b + 1) * N].iter().zip(&f.sin[b * N..(b + 1) * N])) { *x += c * p - d * q; } }
        let o = &mut body[s * (GAP + N)..(s + 1) * (GAP + N)]; for t in 0..N { o[GAP + t] = x[t] * (2.0 / N as f32); } for t in 0..GAP { o[t] = o[N + t]; } }
    let n = body.len() as f32; let mean = body.iter().sum::<f32>() / n; let spread = (body.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / n).sqrt(); tame(body, 0.98 * QUIETER * PEAK * spread / LOUD); soften(body);
    let peak = body.iter().fold(0f32, |m, x| m.max(x.abs())); let g = (LOUD / spread).min(PEAK / peak); for x in body.iter_mut() { *x *= g; }
    band(blocks, out);
    let mut p = TAIL_MARK; for (run, v) in [(4, MARK), (8, -MARK), (6, MARK), (6, -MARK)] { for m in p..p + run { for (j, r) in round().iter().enumerate() { out[m + j - ROUND / 2] += v * r; } } p += run; }
}
