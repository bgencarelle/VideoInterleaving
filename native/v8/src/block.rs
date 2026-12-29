//! Error correction in blocks of 39 bits, so one step works on many bits at once.
pub const Z: usize = 39; const ZP: usize = 40;
/// most columns a code may have
const MOST: usize = 290;
pub struct Rng(u64);
impl Rng { pub fn new(s: u64) -> Self { Rng(s.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1) } pub fn next(&mut self) -> u64 { let mut x = self.0; x ^= x << 13; x ^= x >> 7; x ^= x << 17; self.0 = x; x.wrapping_mul(0x2545_F491_4F6C_DD1D) } pub fn below(&mut self, n: usize) -> usize { ((self.next() >> 33) as usize) % n } }
pub struct Block { pub bytes: usize, pub n: usize, cols: usize, pub kb: usize, pub rows: Vec<Vec<(usize, usize)>>, pub perm: Vec<u32>, pub wh: Vec<u8> }
impl Block {
    /// Both ends build the same code from its size, its columns of 39 bits and a seed.
    pub fn new(bytes: usize, cols: usize, seed: u64) -> Block {
        assert!(cols <= MOST); let n = Z * cols; let kb = (8 * bytes + Z - 1) / Z; let mb = cols - kb; let mut g = Rng::new(seed); let mut rows: Vec<Vec<(usize, usize)>> = vec![vec![]; mb]; let mid = mb / 2;
        // parity: one column of three, then a double diagonal
        let mut colrows: Vec<Vec<(usize, usize)>> = vec![vec![(0, 1), (mid, 0), (mb - 1, 1)]]; for i in 1..mb { colrows.push(vec![(i - 1, 0), (i, 0)]); }
        let mut used = vec![vec![[false; Z]; mb]; mb]; let mut deg = vec![0usize; mb];
        let mark = |used: &mut Vec<Vec<[bool; Z]>>, c: &[(usize, usize)]| { for a in c { for b in c { if a.0 != b.0 { used[a.0][b.0][(a.1 + Z - b.1) % Z] = true; } } } };
        for c in &colrows { mark(&mut used, c); for r in c { deg[r.0] += 1; } }
        let heavy = (kb as f32 * 0.22).round() as usize; let mut info = vec![];
        for c in 0..kb { let w = if c < heavy { 8.min(mb) } else { 3 }; let mut best: Option<(usize, Vec<(usize, usize)>)> = None;
            for _ in 0..400 { let mut o: Vec<(usize, usize)> = vec![]; let mut order: Vec<(usize, u64)> = (0..mb).map(|r| (r, g.next())).collect(); order.sort_by_key(|&(r, x)| (deg[r], x));
                let mut clash = 0; for &(r, _) in order.iter().take(w) { let mut pick = (usize::MAX, 0); for _ in 0..24 { let s = g.below(Z); let k = o.iter().filter(|x| used[r][x.0][(s + Z - x.1) % Z]).count(); if k < pick.0 { pick = (k, s); } if k == 0 { break; } } clash += pick.0; o.push((r, pick.1)); }
                if best.as_ref().map_or(true, |b| clash < b.0) { best = Some((clash, o)); } if clash == 0 { break; } }
            let o = best.unwrap().1; mark(&mut used, &o); for r in &o { deg[r.0] += 1; } info.push(o); }
        for (c, o) in info.iter().chain(colrows.iter()).enumerate() { for &(r, s) in o { rows[r].push((c, s)); } }
        let mut perm: Vec<u32> = (0..n as u32).collect(); for i in (1..n).rev() { perm.swap(i, g.below(i + 1)); } let wh = (0..8 * bytes).map(|_| (g.next() >> 40 & 1) as u8).collect();
        Block { bytes, n, cols, kb, rows, perm, wh }
    }
    /// bytes -> n bits
    pub fn encode(&self, by: &[u8], out: &mut [u8]) {
        let mut x = vec![0u8; self.n]; for i in 0..8 * self.bytes { x[i] = (by[i / 8] >> (7 - i % 8) & 1) ^ self.wh[i]; } let (kb, mb) = (self.kb, self.cols - self.kb);
        let mut la = vec![[0u8; Z]; mb]; for r in 0..mb { for &(c, s) in &self.rows[r] { if c < kb { for z in 0..Z { la[r][z] ^= x[c * Z + (z + s) % Z]; } } } }
        let mut p0 = [0u8; Z]; for r in 0..mb { for z in 0..Z { p0[z] ^= la[r][z]; } } x[kb * Z..(kb + 1) * Z].copy_from_slice(&p0); let mut p = [0u8; Z]; let mid = mb / 2;
        for r in 0..mb - 1 { for z in 0..Z { let mut v = la[r][z] ^ p[z]; if r == 0 { v ^= p0[(z + 1) % Z]; } if r == mid { v ^= p0[z]; } p[z] = v; } x[(kb + 1 + r) * Z..(kb + 2 + r) * Z].copy_from_slice(&p); }
        for i in 0..self.n { out[i] = x[self.perm[i] as usize]; }
    }
    /// certainty per bit in, corrected bits out (sign of q). True when every check holds.
    pub fn decode(&self, llr: &[f32], w: &mut Work, tries: usize) -> bool {
        let q = &mut w.q; for i in 0..self.n { let p = self.perm[i] as usize; q[p / Z][p % Z] = llr[i]; } for i in 8 * self.bytes..self.kb * Z { q[i / Z][i % Z] = 25.0; }
        let ne: usize = self.rows.iter().map(|r| r.len()).sum(); for r in w.r[..ne].iter_mut() { *r = [0.0; ZP]; }
        for _ in 0..tries { let mut e = 0; let mut bad = 0u32;
            for row in &self.rows { let n = row.len(); let (mut m1, mut m2, mut at) = ([f32::MAX; ZP], [f32::MAX; ZP], [0u32; ZP]); let mut sg = [0u32; ZP]; let mut bf = [0u32; ZP];
                for (i, &(c, s)) in row.iter().enumerate() { let t = &mut w.t[i]; let k = Z - s; t[..k].copy_from_slice(&q[c][s..Z]); t[k..Z].copy_from_slice(&q[c][..s]); let r = &w.r[e + i];
                    for z in 0..ZP { bf[z] ^= t[z].to_bits(); let x = t[z] - r[z]; t[z] = x; sg[z] ^= x.to_bits(); let a = x.abs(); let l = a < m1[z]; m2[z] = if l { m1[z] } else { m2[z].min(a) }; at[z] = if l { i as u32 } else { at[z] }; m1[z] = m1[z].min(a); } }
                for z in 0..Z { bad |= bf[z] >> 31; }
                for (i, &(c, s)) in row.iter().enumerate() { let r = &mut w.r[e + i]; let t = &mut w.t[i];
                    for z in 0..ZP { let m = 0.8 * if at[z] == i as u32 { m2[z] } else { m1[z] }; let v = f32::from_bits(m.to_bits() | ((sg[z] ^ t[z].to_bits()) & 0x8000_0000)); r[z] = v; t[z] += v; }
                    let k = Z - s; q[c][s..Z].copy_from_slice(&t[..k]); q[c][..s].copy_from_slice(&t[k..Z]); }
                e += n; }
            if bad == 0 { return true; } }
        false
    }
}
pub struct Work { pub q: Vec<[f32; ZP]>, r: Vec<[f32; ZP]>, t: Vec<[f32; ZP]> }
impl Work { pub fn new() -> Work { Work { q: vec![[0.0; ZP]; MOST], r: vec![[0.0; ZP]; 1600], t: vec![[0.0; ZP]; 64] } } #[inline(always)] pub fn bit(&self, i: usize) -> bool { self.q[i / Z][i % Z] < 0.0 } }
