//! Bytes to sound: one packet of 3,920 samples.
use crate::block::{Block, NV};
use crate::format::*;
use crate::receive::crc;

/// the end mark's level. Not as loud as the header: a hot tape then bends it, and the timing read from it.
const MARK: f32 = 0.55;

pub struct Tx { f: Format, codes: [Vec<Block>; 2] }
impl Tx {
    pub fn new() -> Tx { Tx { f: Format::new(), codes: codes() } }
    /// data of one side -> level number (0..31) of every value; the checks are added here
    fn levels(&self, side: usize, data: &[u8]) -> Vec<u8> {
        let mut p = 0; let mut o = vec![0u8; NV]; let mut bits = vec![0u8; NV];
        for (j, c) in self.codes[side].iter().enumerate() {
            let n = c.bytes - 2; let mut by = data[p..p + n].to_vec(); p += n; let k = crc(&by, (j + 8 * side) as u8).to_be_bytes(); by.extend_from_slice(&k);
            c.encode(&by, &mut bits); for (o, b) in o.iter_mut().zip(&bits) { *o = *o << 1 | b; }
        }
        for l in o.iter_mut() { *l ^= *l >> 1; *l ^= *l >> 2; *l ^= *l >> 4; } o      // neighbouring levels differ in one bit
    }
    pub fn packet(&self, main: &[u8], quiet: &[u8], out: &mut [f32]) {
        let f = &self.f; let (a, b) = (self.levels(0, main), self.levels(1, quiet)); let value = |i: usize| f.levels[a[i] as usize] + QUIET * f.levels[b[i] as usize];
        let (mut re, mut im) = (vec![0f32; CELLS], vec![0f32; CELLS]);
        for k in 0..CELLS { if f.pilot[k] { re[k] = PILOT; } } for (i, &k) in f.data.iter().enumerate() { re[k as usize] = value(2 * i); im[k as usize] = value(2 * i + 1); }
        out.fill(0.0); out[..HEAD].copy_from_slice(&f.head); let body = &mut out[HEAD..HEAD + SY * (GAP + N)];
        for s in 0..SY { let mut x = [0f32; N];
            for b in 0..NB { let k = s * NB + b; let (c, d) = (re[k] * f.turn_re[k] - im[k] * f.turn_im[k], re[k] * f.turn_im[k] + im[k] * f.turn_re[k]);
                for (x, (p, q)) in x.iter_mut().zip(f.cos[b * N..(b + 1) * N].iter().zip(&f.sin[b * N..(b + 1) * N])) { *x += c * p - d * q; } }
            let o = &mut body[s * (GAP + N)..(s + 1) * (GAP + N)]; for t in 0..N { o[GAP + t] = x[t] * (2.0 / N as f32); } for t in 0..GAP { o[t] = o[N + t]; } }
        let n = body.len() as f32; let mean = body.iter().sum::<f32>() / n; let spread = (body.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / n).sqrt(); let peak = body.iter().fold(0f32, |m, x| m.max(x.abs()));
        let g = (0.2 / spread).min(0.7 / peak); for x in body.iter_mut() { *x *= g; }
        let mut p = TAIL_MARK; for (run, v) in [(4, MARK), (8, -MARK), (6, MARK), (6, -MARK)] { out[p..p + run].fill(v); p += run; }
    }
}
