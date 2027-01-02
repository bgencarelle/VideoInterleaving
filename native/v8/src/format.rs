//! What a V8 packet is made of. Sender and receiver both read it from here.
//!
//! 3,920 samples at 48 kHz, one channel: 288 of header (the pulse word, ID 6), 13 blocks of 256
//! samples with a 16 sample gap before each, 96 of tail with the end marker. Every block holds the
//! tones 375 Hz to 18 kHz (2..=96 of 256). Some cells are known in advance (pilots), a few hold the details
//! (layout.rs), and all others the picture's bits (grids.rs).
use std::f64::consts::PI;

#[cfg(not(feature = "fast-30"))]
pub const PACKET: usize = 3920;
#[cfg(feature = "fast-30")]
pub const PACKET: usize = 1470;
pub const HEAD: usize = 288;
pub const TAIL_MARK: usize = PACKET - 32;
#[cfg(not(feature = "fast-30"))]
pub const SY: usize = 13;
#[cfg(feature = "fast-30")]
pub const SY: usize = 4;
#[cfg(not(feature = "fast-30"))]
pub const NB: usize = 95;
#[cfg(feature = "fast-30")]
pub const NB: usize = 110;
/// Where the end mark is timed.
pub const MARK_AT: f64 = (TAIL_MARK + 4) as f64;
pub const B0: usize = 2;
pub const N: usize = 256;
pub const GAP: usize = 16;
pub const CELLS: usize = SY * NB;
pub const PILOT: f32 = 1.4 * std::f32::consts::SQRT_2;
/// packet details, bytes
pub const META: usize = 5;

/// Coded parts of a packet (grids.rs): the bytes of the picture (csrc/coder.c) in order, cut into so many stretches.
pub const GRIDS: usize = 14;
/// From this part on the line is clean: every guess must be certain.
pub const CLEAR: usize = 7;
/// Bytes of every part, and how far apart the two halves of each are (below). Both were searched for together, on the noise
/// that MP3, AAC, ChowTape and plain conversion really leave in the values: every part is as full as the line it is meant for allows.
/// Were each distance half of the one before, a part's room would end where the next begins, and the first ones would stay
/// half empty however clean the line.
#[cfg(feature = "fast-30")]
pub const STRETCH: [usize; GRIDS] = [12, 16, 24, 38, 44, 32, 87, 87, 85, 83, 79, 72, 65, 56];
#[cfg(all(feature = "lighter-fifth", not(feature = "fast-30")))]
pub const STRETCH: [usize; GRIDS] = [92, 90, 98, 122, 138, 94, 250, 248, 244, 238, 226, 207, 187, 163];
#[cfg(not(feature = "lighter-fifth"))]
pub const STRETCH: [usize; GRIDS] = [92, 90, 98, 122, 166, 94, 250, 244, 240, 234, 222, 203, 183, 159];
pub const APART: [f32; GRIDS] = { let mut a = [1.56448, 0.92774, 0.66612, 0.45629, 0.18252, 0.07301, 0.02920, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; let mut j = 7; while j < GRIDS { a[j] = a[j - 1] / 2.0; j += 1; } a };
/// The mean square of all parts from j on: what they look like while they are not known.
pub const fn below(j: usize) -> f32 { let (mut s, mut i) = (0.0, GRIDS); while i > j { i -= 1; s += APART[i] * APART[i] / 4.0; } s }
/// The first part that the details' places carry too.
pub const UNDER: usize = 3;
/// Size of the picture sent, (height, width), whatever its shape: a wider one is squeezed and drawn wider again by the
/// window, a tall one lies on its side.
#[cfg(not(any(feature = "weighted-320", feature = "weighted-480", feature = "weighted-640")))]
pub const SHOWN: (usize, usize) = (180, 240);
#[cfg(feature = "weighted-320")]
pub const SHOWN: (usize, usize) = (240, 320);
#[cfg(feature = "weighted-480")]
pub const SHOWN: (usize, usize) = (360, 480);
#[cfg(feature = "weighted-640")]
pub const SHOWN: (usize, usize) = (480, 640);
/// Of all of them.
pub const ALL_STRETCHES: usize = { let (mut n, mut j) = (0, 0); while j < GRIDS { n += STRETCH[j]; j += 1; } n };

/// Turn of every tone cell and the filtered header; made by make_tables.
#[cfg(not(feature = "fast-30"))]
static TABLES: &[u8] = include_bytes!("tables.bin");
#[cfg(feature = "fast-30")]
static TABLES: &[u8] = include_bytes!("tables30.bin");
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

/// Aspect codes: 1:1, 4:3, 3:2, 16:9, (1:1), 3:4, 2:3, 9:16.
pub fn tall(aspect: usize) -> bool { aspect & 7 > 4 }
/// (height, width) of the picture of an aspect code
pub fn size(aspect: usize) -> (usize, usize) { if tall(aspect) { (SHOWN.1, SHOWN.0) } else { SHOWN } }
