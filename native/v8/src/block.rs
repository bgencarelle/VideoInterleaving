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
    /// How well these bits agree with this code's checks: around 0 for another code's bits, far above for its own, long
    /// before they can be corrected.
    pub fn agrees(&self, llr: &[f32], w: &mut Work) -> f32 {
        let q = &mut w.q; for (&p, &x) in self.perm.iter().zip(llr) { let (c, z) = (p as usize / Z, p as usize % Z); q[c][z] = x; q[c][z + Z] = x; }
        for i in 8 * self.bytes..self.kb * Z { q[i / Z][i % Z] = 25.0; q[i / Z][i % Z + Z] = 25.0; }
        let (mut sum, mut all) = (0f32, 1e-9f32);
        for row in &self.rows { let (mut least, mut sign) = ([25f32; Z], [0u32; Z]);
            for &(c, s) in row { let q: &[f32; Z] = q[c][s..s + Z].try_into().unwrap(); for z in 0..Z { least[z] = least[z].min(q[z].abs()); sign[z] ^= q[z].to_bits(); } }
            for z in 0..Z { sum += f32::from_bits(least[z].to_bits() | sign[z] & 0x8000_0000); all += least[z] * least[z]; } }
        sum / all.sqrt()
    }
    /// certainty per bit in, corrected bits out (sign of q). True when every check holds.
    pub fn decode(&self, llr: &[f32], w: &mut Work, tries: usize) -> bool {
        let q = &mut w.q; let mut put = |p: usize, x: f32| { let q = &mut q[p / Z]; let z = p % Z; q[z] = x; q[z + Z] = x; q[z + 2 * Z] = x; }; for i in 0..self.n { put(self.perm[i] as usize, llr[i]); } for i in 8 * self.bytes..self.kb * Z { put(i, 25.0); }
        let ne: usize = self.rows.iter().map(|r| r.len()).sum(); for r in w.r[..ne].iter_mut() { *r = [0.0; ZP]; }
        for _ in 0..tries { let mut e = 0; let mut bad = 0u32;
            for row in &self.rows { let n = row.len(); let (mut m1, mut m2) = ([f32::MAX; ZP], [f32::MAX; ZP]); let mut sg = [0u32; ZP]; let mut bf = [0u32; ZP];
                for ((&(c, s), t), r) in row.iter().zip(w.t.iter_mut()).zip(&w.r[e..e + n]) { let q: &[f32; ZP] = q[c][Z + s..Z + s + ZP].try_into().unwrap();
                    for z in 0..ZP { bf[z] ^= q[z].to_bits(); let x = q[z] - r[z]; t[z] = x; sg[z] ^= x.to_bits(); let a = x.abs(); m2[z] = m2[z].min(a.max(m1[z])); m1[z] = m1[z].min(a); } }
                for z in 0..Z { bad |= bf[z] >> 31; }
                for ((&(c, s), t), r) in row.iter().zip(w.t.iter_mut()).zip(&mut w.r[e..e + n]) {
                    for z in 0..ZP { let m = 0.8 * if t[z].abs() == m1[z] { m2[z] } else { m1[z] }; let v = f32::from_bits(m.to_bits() | ((sg[z] ^ t[z].to_bits()) & 0x8000_0000)); r[z] = v; t[z] += v; }
                    let q = &mut q[c]; q[s..s + ZP].copy_from_slice(t); q[s + Z..s + Z + ZP].copy_from_slice(t); q[s + 2 * Z..s + 2 * Z + ZP].copy_from_slice(t); }
                e += n; }
            if bad == 0 { return true; } }
        false
    }
}
/// `q`: every column three times in a row, so that a turned one can be read and written in one piece. The fortieth
/// lane is always the same as the first.
pub struct Work { q: Vec<[f32; 4 * Z + 1]>, r: Vec<[f32; ZP]>, t: Vec<[f32; ZP]> }
impl Work { pub fn new() -> Work { Work { q: vec![[0.0; 4 * Z + 1]; MOST], r: vec![[0.0; ZP]; 1600], t: vec![[0.0; ZP]; 64] } } #[inline(always)] pub fn sure(&self, i: usize) -> f32 { self.q[i / Z][Z + i % Z] } #[inline(always)] pub fn bit(&self, i: usize) -> bool { self.sure(i) < 0.0 } }
