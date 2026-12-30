//! What a V8 packet is made of. Sender and receiver both read it from here.
//!
//! 3,920 samples at 48 kHz, one channel: 288 of header (the pulse word, ID 6), 13 blocks of 256
//! samples with a 16 sample gap before each, 96 of tail with the end marker. Every block holds the
//! tones 375 Hz to 18 kHz (2..=96 of 256). Some cells are known in advance (pilots), a few hold the details
//! (layout.rs), and all others the picture's bits (grids.rs).
use std::f64::consts::PI;

pub const PACKET: usize = 3920;
pub const HEAD: usize = 288;
pub const TAIL_MARK: usize = 3896;
pub const SY: usize = 13;
pub const NB: usize = 95;
pub const B0: usize = 2;
pub const N: usize = 256;
pub const GAP: usize = 16;
pub const CELLS: usize = SY * NB;
pub const PILOT: f32 = 1.4 * std::f32::consts::SQRT_2;
/// packet details, bytes
pub const META: usize = 5;

/// Coded parts of a packet (grids.rs), and which of a value's twelve bits, coarse to fine, each is made of. The five bits
/// between them are not coded: they are the numbers of the map (detail.rs).
pub const GRIDS: usize = 3;
pub const SPAN: [(usize, usize); 2] = [(0, 2), (7, 12)];
/// Bytes of picture each may hold: the base, and the finest detail. A picture is compressed once, and the smallest size
/// that holds the outcome is taken: more bytes leave a little less error correction, fewer a little more. The receiver
/// sees by itself which one it is (`Block::agrees`). Version 13 had 295 and 780: the base,
/// which every picture needs, is never less safe than it was then, the finest detail hardly ever.
/// The numbers are part of the format.
pub const SIZES: [[usize; 5]; GRIDS] = [[225, 245, 262, 278, 295], [660, 700, 740, 780, 820], [620, 680, 730, 780, 830]];
/// Bytes to aim at.
pub const AIM: [usize; GRIDS] = [278, 790, 740];

/// Turn of every tone cell, the filtered header, and the AV1 openings (see `openings`); made by make_tables.
static TABLES: &[u8] = include_bytes!("tables.bin");
fn floats(from: usize, n: usize) -> Vec<f32> { TABLES[4 * from..4 * (from + n)].chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect() }

pub fn header() -> &'static [f32] { static H: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new(); H.get_or_init(|| floats(2 * CELLS, HEAD)) }

pub struct Format {
    pub pilot: Vec<bool>, pub data: Vec<u32>, pub turn_re: Vec<f32>, pub turn_im: Vec<f32>, pub head: Vec<f32>,
    /// NB x 256
    pub cos: Vec<f32>, pub sin: Vec<f32>,
}
impl Format {
    pub fn new() -> Format {
        let mut pilot = vec![false; CELLS];
        for s in 0..SY { pilot[s * NB] = true; pilot[s * NB + NB - 1] = true; for (i, c) in (1..NB - 1).step_by(4).enumerate() { if s % 4 == i % 4 { pilot[s * NB + c] = true; } } }
        let data = (0..CELLS as u32).filter(|&k| !pilot[k as usize]).collect();
        let (mut cos, mut sin) = (vec![0f32; NB * N], vec![0f32; NB * N]);
        for b in 0..NB { for t in 0..N { let (s, c) = (2.0 * PI * (((b + B0) * t) % N) as f64 / N as f64).sin_cos(); cos[b * N + t] = c as f32; sin[b * N + t] = s as f32; } }
        Format { pilot, data, turn_re: floats(0, CELLS), turn_im: floats(CELLS, CELLS), head: header().to_vec(), cos, sin }
    }
}

/// width over height for the eight aspect codes
const ASPECT: [(usize, usize); 8] = [(1, 1), (4, 3), (3, 2), (16, 9), (1, 1), (3, 4), (2, 3), (9, 16)];
/// Kinds of picture: the base (AV1), the finest (AV1, starting from the two others), and the map's (detail.rs).
pub const KINDS: usize = 3;
pub const BASE: usize = 0;
pub const FINEST: usize = 1;
/// One more AV1 picture on top of the finest, larger: for clean lines (grids.rs, the deep bits).
pub const DEEP: usize = 2;
pub const MAP: usize = 3;
/// Short side of each kind. Busier pictures get smaller ones, so that what is there looks soft and even, like a weak
/// TV picture, and not squeezed.
pub const PLANS: [[usize; KINDS + 1]; 4] = [[64, 144, 240, 80], [48, 96, 160, 64], [40, 88, 144, 64], [32, 80, 128, 48]];
/// (height, width) of a kind's picture: multiples of 8, the map's of 16
pub fn size(aspect: usize, plan: usize, kind: usize) -> (usize, usize) {
    let (w, h) = ASPECT[aspect & 7]; let short = PLANS[plan & 3][kind]; let m = w.min(h); let of = if kind == MAP { 16 } else { 8 }; let side = |x: usize| (2 * short * x + of * m) / (2 * of * m) * of; (side(h), side(w))
}
/// What every encoder of a size writes first: (sequence header, one grey picture). Known, so never sent.
pub fn openings(aspect: usize, plan: usize, kind: usize) -> Option<(&'static [u8], &'static [u8])> {
    let mut i = 4 * (2 * CELLS + HEAD); let want = (aspect * PLANS.len() + plan) * KINDS + kind;
    for k in 0.. { let n = *TABLES.get(i)? as usize; let m = *TABLES.get(i + 1 + n)? as usize; let r = (TABLES.get(i + 1..i + 1 + n)?, TABLES.get(i + 2 + n..i + 2 + n + m)?); if k == want { return Some(r); } i += 2 + n + m; }
    None
}
