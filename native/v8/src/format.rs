//! What a V8 packet is made of. Sender and receiver both read it from here.
//!
//! 3,920 samples at 48 kHz, one channel: 288 of header (the V7 pulse word, ID 6), 13 blocks of 256
//! samples with a 16 sample gap before each, 96 of tail with the V7 end marker. Every block holds the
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

/// grids on each side (grids.rs)
pub const MB: usize = 5;
/// grids on the quiet side: a fifth would hold 21 bytes and need 4 dB better sound than all the others
pub const QUIETS: usize = 4;
/// bytes in each grid, its two check bytes included: main side, quiet side
pub const GRID_BYTES: [[usize; MB]; 2] = [[182, 138, 198, 150, 210], [215, 190, 135, 65, 0]];
/// picture stages: for poor sound, tape and MP3, a clean copy. Few, as each one more costs a tenth of the detail.
pub const STAGES: usize = 3;
const fn room(side: usize, from: usize, to: usize) -> usize { let (mut n, mut j) = (0, from); while j < to { n += GRID_BYTES[side][j] - 2; j += 1; } n }
/// bytes of each stage
pub const ROOM: [usize; STAGES] = [room(0, 0, 2), room(0, 2, 4), room(0, 4, MB) + room(1, 0, QUIETS)];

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

/// width over height for the eight V7 aspect codes
const ASPECT: [(usize, usize); 8] = [(1, 1), (4, 3), (3, 2), (16, 9), (1, 1), (3, 4), (2, 3), (9, 16)];
/// Short side of each stage. Busier pictures get smaller ones, so that a stage that is all there is looks soft
/// and even, like a weak TV picture, and not squeezed.
pub const PLANS: [[usize; STAGES]; 4] = [[64, 80, 104], [48, 64, 96], [40, 56, 80], [32, 48, 72]];
/// (height, width) of a stage's picture: multiples of 8
pub fn size(aspect: usize, plan: usize, stage: usize) -> (usize, usize) {
    let (w, h) = ASPECT[aspect & 7]; let short = PLANS[plan & 3][stage]; let m = w.min(h); let side = |x: usize| (2 * short * x + 8 * m) / (16 * m) * 8; (side(h), side(w))
}
/// What every encoder of a size writes first: (sequence header, one grey picture). Known, so never sent.
pub fn openings(aspect: usize, plan: usize, stage: usize) -> Option<(&'static [u8], &'static [u8])> {
    let mut i = 4 * (2 * CELLS + HEAD); let want = (aspect * PLANS.len() + plan) * STAGES + stage;
    for k in 0.. { let n = *TABLES.get(i)? as usize; let m = *TABLES.get(i + 1 + n)? as usize; let r = (TABLES.get(i + 1..i + 1 + n)?, TABLES.get(i + 2 + n..i + 2 + n + m)?); if k == want { return Some(r); } i += 2 + n + m; }
    None
}
