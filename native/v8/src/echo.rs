//! Taking an echo back out: a chorus, a room, a doubled track.
//!
//! An echo longer than the gap between blocks lays each block over the next, and no look at single blocks undoes
//! that. But it is only a later, weaker copy of sound that is there already: found by comparing the packet's
//! sound with itself, its delay may drift inside the packet, and then taken off sample by sample, each from what
//! has been cleaned before it. Only the packet's own sound is used.
use crate::format::*;

/// shortest and longest delay looked for, samples (0.4 to 21 ms)
const SHORT: usize = 18;
const LONG: usize = 1000;
const PART: usize = 272;             // the drift is followed from part to part
const PARTS: usize = 14;
const TAPS: usize = 5;               // the copy may be duller than the sound itself
const DRIFT: isize = 14;             // most drift, in quarter samples a part
/// no echo under this strength: the packet's own pattern gives as much
const LEAST: f32 = 0.125;
/// the header repeats itself, so only what follows it is compared
const BODY: usize = HEAD + 16;
const REACH: usize = 12;             // samples a value between two samples is made from

fn dot(a: &[f32], b: &[f32]) -> f32 { let mut s = [0f32; 16]; let (x, y) = (a.chunks_exact(16), b.chunks_exact(16)); let rest: f32 = x.remainder().iter().zip(y.remainder()).map(|(a, b)| a * b).sum(); for (a, b) in x.zip(y) { for j in 0..16 { s[j] += a[j] * b[j]; } } s.iter().sum::<f32>() + rest }
/// Windowed sinc: weights for a place `f` (0..1) between the middle two samples.
fn curve(f: f32) -> [f32; REACH] {
    const M: usize = REACH / 2 - 1; let mut w = [0f32; REACH]; if f < 1e-4 { w[M] = 1.0; return w; } let s = (std::f32::consts::PI * f).sin() / std::f32::consts::PI; let mut n = 0.0;
    for (j, w) in w.iter_mut().enumerate() { let d = f - (j as f32 - M as f32); let c = (std::f32::consts::PI * d / REACH as f32).cos(); *w = if (j + M) % 2 == 0 { s } else { -s } / d * c * c; n += *w; } for w in w.iter_mut() { *w /= n; } w
}
/// The delay at sample `t`: a gently bent line. In samples.
fn delay(p: &[f32; 3], t: usize) -> f32 { let u = t as f32 / PART as f32 - 0.5 * PARTS as f32; p[0] + u * (p[1] + u * p[2]) }

/// `y`: the packet's sound, one packet long or a little more; what lies in `from..to` is compared. -> the same without its strongest echo, if it has one.
pub fn remove(y: &[f32], from: usize, to: usize) -> Option<Vec<f32>> {
    let (lo, n) = (from, to.min(PARTS * PART).min(y.len())); if n < lo + 8 * PART { return None; } let parts = n / PART; let mut x = y.to_vec();
        // how alike each part and the sound a while before it are
        let lags = LONG + 2; let mut c = vec![0f32; parts * lags]; let mut power = 1e-12f32;
        for s in 0..parts { let a = (s * PART).max(lo); let end = (s + 1) * PART; if a >= end { continue; } power += dot(&y[a..end], &y[a..end]); for d in SHORT - 2..lags { let from = a.max(d); if from + 32 > end { continue; } c[s * lags + d] = dot(&y[from..end], &x[from - d..end - d]); } }
        let mut best = (0f32, 0f32, 0f32); let mut sum = vec![0f32; lags];
        for v in -DRIFT..=DRIFT { let v = v as f32 * 0.25; sum.fill(0.0);
            for s in 0..parts { let o = (s as f32 + 0.5 - 0.5 * PARTS as f32) * v; let k = o.floor(); let f = o - k; let k = k as isize; let row = &c[s * lags..(s + 1) * lags]; let lo = (SHORT as isize).max(SHORT as isize - k) as usize; let hi = (LONG as isize).min(LONG as isize - k) as usize; if lo >= hi { continue; }
                let from = (lo as isize + k) as usize; for ((o, a), b) in sum[lo..hi].iter_mut().zip(&row[from..from + hi - lo]).zip(&row[from + 1..from + 1 + hi - lo]) { *o += a + f * (b - a); } }
            for (d, &z) in sum.iter().enumerate().take(LONG).skip(SHORT) { if z.abs() > best.0.abs() { best = (z, d as f32, v); } } }
        if best.0.abs() < LEAST * power { return None; }
        // each part's own best delay near that line, then a smooth curve through them
        let mut line = [best.1, best.2, 0.0]; let sign = best.0.signum();
        for _ in 0..2 { let mut m = [[0f64; 4]; 3];
            for s in 0..parts { let u = s as f32 + 0.5 - 0.5 * PARTS as f32; let want = delay(&line, s * PART + PART / 2); let k = want.round() as isize; if k < SHORT as isize || k + 2 >= lags as isize { continue; } let at = |j: isize| sign * c[s * lags + (k + j) as usize];
                let Some(j) = (-1..=1).max_by(|a, b| at(*a).total_cmp(&at(*b))) else { continue }; let z = at(j); if z <= 0.0 || k + j < SHORT as isize - 1 { continue; } let (l, r) = (at(j - 1), at(j + 1)); let q = l - 2.0 * z + r; let e = if q < 0.0 { (0.5 * (l - r) / q).clamp(-0.6, 0.6) } else { 0.0 };
                let p = [1.0, u as f64, (u * u) as f64]; let w = (z / power * parts as f32).min(1.0) as f64; let d = ((k + j) as f32 + e) as f64; for i in 0..3 { for h in 0..3 { m[i][h] += w * p[i] * p[h]; } m[i][3] += w * p[i] * d; } }
            m[0][0] += 1e-9; m[1][1] += 1e-3; m[2][2] += 1.0; if let Some(p) = solve(m) { line = [p[0] as f32, p[1] as f32, p[2] as f32]; } }
        // where every sample's copy lies
        let from: Vec<(isize, [f32; REACH])> = (0..y.len()).map(|t| { let q = t as f32 - delay(&line, t).clamp(SHORT as f32 - 2.0, LONG as f32 + 4.0); let k = q.floor(); (k as isize, curve(q - k)) }).collect();
        let half = TAPS as isize / 2; let copy = |x: &[f32], t: usize| -> [f32; TAPS] { let (k, w) = &from[t]; std::array::from_fn(|j| { let at = k + j as isize - half - (REACH as isize / 2 - 1); if at < 0 { return 0.0; } x[at as usize..at as usize + REACH].iter().zip(w).map(|(a, b)| a * b).sum() }) };
                for _ in 0..4 { let mut m = [[0f64; TAPS + 1]; TAPS]; for t in lo..n { let c = copy(&x, t); for i in 0..TAPS { for j in 0..=i { m[i][j] += (c[i] * c[j]) as f64; } m[i][TAPS] += (c[i] * y[t]) as f64; } }
            for i in 0..TAPS { for j in i + 1..TAPS { m[i][j] = m[j][i]; } } for (i, r) in m.iter_mut().enumerate() { r[i] = r[i] * 1.01 + 1e-9; }
            let Some(g) = solve(m) else { return None }; let mut gains = g.map(|g| g as f32); let all: f32 = gains.iter().map(|g| g.abs()).sum(); if all > 0.95 { for g in gains.iter_mut() { *g *= 0.95 / all; } }
            for t in 0..y.len() { let c = copy(&x, t); x[t] = y[t] - c.iter().zip(&gains).map(|(a, b)| a * b).sum::<f32>(); } }
    Some(x)
}
fn solve<const K: usize, const M: usize>(mut m: [[f64; M]; K]) -> Option<[f64; K]> {
    for i in 0..K { if m[i][i].abs() < 1e-12 { return None; } for r in i + 1..K { let q = m[r][i] / m[i][i]; for c in i..M { m[r][c] -= q * m[i][c]; } } }
    let mut x = [0f64; K]; for i in (0..K).rev() { let mut v = m[i][M - 1]; for c in i + 1..K { v -= m[i][c] * x[c]; } x[i] = v / m[i][i]; } Some(x)
}
/// A copy of the stretch of `audio` that holds the packet, without its echoes, and where it starts. `later`: the
/// later copy is the stronger one, so the weaker comes before it; the same thing, backwards in time.
pub fn clean(audio: &[f64], start: f64, scale: f64, later: bool) -> Option<(Vec<f64>, usize)> {
    let a = start.max(0.0) as usize; let more = if later { LONG as f64 } else { 64.0 }; let b = ((start + (PACKET as f64 + more) * scale) as usize).min(audio.len()); if b < a + 1024 { return None; }
    let mut y: Vec<f32> = audio[a..b].iter().map(|&x| x as f32).collect(); if later { y.reverse(); }
    let body = (BODY as f64 * scale) as usize; let (lo, hi) = if later { (y.len().saturating_sub(((TAIL_MARK - 80) as f64 * scale) as usize), y.len() - body.min(y.len())) } else { (body, y.len()) };
    let mut any = false; for _ in 0..3 { match remove(&y, lo, hi) { Some(x) => { y = x; any = true; } None => break } } if later { y.reverse(); }
    any.then(|| (y.into_iter().map(|x| x as f64).collect(), a))
}
