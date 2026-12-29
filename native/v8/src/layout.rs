//! Which cell holds what: the packet's details in a few safe cells, picture bits everywhere else.
use crate::details;
use crate::format::*;

const CODED: usize = 3 * (8 * META + 16 + 6);
pub const DETAIL_CELLS: usize = CODED / 2;
/// two in every cell that is not a pilot; those of the details come last
pub const ALL: usize = 2262;
pub const FREE: usize = ALL - CODED;
pub struct Layout {
    pub details: Vec<u32>,           // cells of the details
    /// places (2 x cell, + 1 for the second half): free ones, then those of the details
    pub places: Vec<u32>,
}
impl Layout {
    pub fn new(f: &Format) -> Layout {
        // the details sit between 750 Hz and 5 kHz, where nothing usually goes missing
        let mut details: Vec<u32> = f.data.iter().copied().filter(|&k| { let (s, b) = (k as usize / NB, k as usize % NB + B0); (4..=27).contains(&b) && (7 * s + 5 * b) % 11 < 4 }).collect();
        assert!(details.len() >= DETAIL_CELLS); while details.len() > DETAIL_CELLS { let n = details.len(); details.remove((n * 5 / 7) % n); }
        let places: Vec<u32> = f.data.iter().filter(|k| details.binary_search(k).is_err()).chain(&details).flat_map(|&k| [2 * k, 2 * k + 1]).collect(); assert!(places.len() == ALL);
        Layout { details, places }
    }
}
/// coded bit -> place among those of the details
pub fn spread(k: usize) -> usize { k * 101 % CODED }
/// The details' coded bits by place.
pub fn coded(meta: &[u8]) -> Vec<u8> {
    let bits: Vec<u8> = (0..8 * META).map(|i| meta[i / 8] >> (7 - i % 8) & 1).collect(); let mut o = vec![0; CODED]; for (k, b) in details::encode(&bits).into_iter().enumerate() { o[spread(k)] = b; } o
}
/// A detail's value is this far from 1 in either direction, on average (squared): the finer bits on top of it.
pub const ON_TOP: f32 = 0.0616;
pub fn read_details(l: &Layout, y: &[f32], v: &[f32]) -> Option<Vec<u8>> {
    let llr: Vec<f32> = (0..CODED).map(|k| { let i = l.places[FREE + spread(k)] as usize; (y[i] / (v[i] + ON_TOP)).clamp(-20.0, 20.0) }).collect(); let b = details::decode(&llr)?;
    Some(b.chunks(8).map(|b| b.iter().fold(0u8, |a, &x| a << 1 | x)).collect())
}
