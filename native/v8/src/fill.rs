//! Fills what a picture's coder leaves empty. Its quality comes in coarse steps: the next finer one is a third larger and
//! seldom fits. `fill` takes that finer step all the same, and leaves the blocks alone where the change shows least.
use crate::av1::Planes;

/// Side of a block, brightness.
const SIDE: usize = 16;
/// An error in a busy place hides: it counts by 1 / (how busy the place is + CALM), 10 bit steps squared.
const CALM: f32 = 600.0;

pub struct Fill<'a> { full: &'a Planes, from: &'a Planes, weight: Vec<f32>, order: Vec<usize>, share: Vec<f32> }
impl<'a> Fill<'a> {
    /// `full`: what the picture should be. `from`: what the coder starts from.
    pub fn new(full: &'a Planes, from: &'a Planes) -> Fill<'a> {
        let (h, w) = (full.h, full.w); let mut weight = vec![0f32; (h / 8) * (w / 8)];
        for (k, o) in weight.iter_mut().enumerate() { let (y, x) = (k / (w / 8) * 8, k % (w / 8) * 8); let (mut a, mut b) = (0u32, 0u64);
            for r in full.data[y * w..(y + 8) * w].chunks_exact(w) { for &v in &r[x..x + 8] { a += v as u32; b += v as u64 * v as u64; } }
            let a = a as f32 / 64.0; *o = 1.0 / ((b as f32 / 64.0 - a * a).max(0.0) + CALM); }
        let mut f = Fill { full, from, weight, order: vec![], share: vec![] }; let need = f.shows(from); let mut order: Vec<usize> = (0..need.len()).collect(); order.sort_by(|a, b| need[*a].total_cmp(&need[*b])); let mut left: f32 = need.iter().map(|x| x.sqrt()).sum(); let all = left.max(1e-9); f.share = order.iter().map(|&k| { let s = left / all; left -= need[k].sqrt(); s }).collect(); f.order = order; f
    }
    /// How many blocks to leave alone so that about this share of the bytes is left.
    pub fn leave(&self, share: f32) -> usize { self.share.partition_point(|&s| s > share) }
    pub fn blocks(&self) -> usize { self.order.len() }
    /// How much the error of `p` shows in every block.
    pub fn shows(&self, p: &Planes) -> Vec<f32> {
        let (h, w) = (self.full.h, self.full.w); let wide = w.div_ceil(SIDE); let mut o = vec![0f32; h.div_ceil(SIDE) * wide];
        for (k, q) in self.weight.iter().enumerate() { let (y, x) = (k / (w / 8), k % (w / 8)); let sum = |at: usize, line: usize, n: usize| -> f32 { let mut e = 0i64; for r in 0..n { let i = at + r * line; for (a, b) in p.data[i..i + n].iter().zip(&self.full.data[i..i + n]) { let d = *a as i64 - *b as i64; e += d * d; } } e as f32 };
            let light = sum(y * 8 * w + x * 8, w, 8); let (n, c) = (h * w, h * w / 4); let at = n + y * 4 * (w / 2) + x * 4; let colour = sum(at, w / 2, 4) + sum(at + c, w / 2, 4); o[y / 2 * wide + x / 2] += q * (light + colour); }
        o
    }
    /// The picture with its `n` least needed blocks as they were.
    pub fn held(&self, n: usize) -> Planes {
        let mut o = self.full.clone(); let (h, w) = (o.h, o.w); let wide = w.div_ceil(SIDE);
        let mut copy = |at: usize, line: usize, y: usize, x: usize, s: usize, high: usize| for r in y..(y + s).min(high) { let (a, b) = (at + r * line + x, at + r * line + (x + s).min(line)); o.data[a..b].copy_from_slice(&self.from.data[a..b]); };
        for &k in &self.order[..n] { let (y, x) = (k / wide * SIDE, k % wide * SIDE); copy(0, w, y, x, SIDE, h); for c in 0..2 { copy(h * w + c * (h * w / 4), w / 2, y / 2, x / 2, SIDE / 2, h / 2); } } o
    }
}
