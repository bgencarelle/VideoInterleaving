//! Which cell holds what: the packet's details in one cell of every tone, the picture everywhere else.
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
        // One in every tone and spread over the blocks: any band, and any stretch of time, may go missing.
        let mut details: Vec<u32> = (1..NB - 1).map(|b| (0..SY).map(|i| ((5 * b + i) % SY * NB + b) as u32).find(|&k| !f.pilot[k as usize]).unwrap()).collect(); details.sort_unstable(); assert!(details.len() == DETAIL_CELLS);
        let tone = |k: &u32| *k as usize % NB;
        let places: Vec<u32> = { let free: Vec<u32> = f.data.iter().copied().filter(|k| details.binary_search(k).is_err()).collect(); details.sort_unstable_by_key(tone); free.iter().chain(&details).flat_map(|&k| [2 * k, 2 * k + 1]).collect() }; assert!(places.len() == ALL);
        details.sort_unstable(); Layout { details, places }
    }
}
/// The tone every value sits on.
pub fn tones() -> &'static [usize] { static T: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new(); T.get_or_init(|| Layout::new(&Format::new()).places.iter().map(|&p| p as usize / 2 % NB).collect()) }
/// How well a tone is kept from harm: 0 in the middle, which hardly anything takes away, 1 beside it, 2 at both ends.
pub fn exposed(tone: usize) -> usize { let hz = (tone + B0) as f32 * 187.5; if (900.0..=8100.0).contains(&hz) { 0 } else if (600.0..=11600.0).contains(&hz) { 1 } else { 2 } }
/// coded bit -> place among those of the details
pub fn spread(k: usize) -> usize { k * 101 % CODED }
/// The details' coded bits by place.
pub fn coded(meta: &[u8]) -> Vec<u8> {
    let bits: Vec<u8> = (0..8 * META).map(|i| meta[i / 8] >> (7 - i % 8) & 1).collect(); let mut o = vec![0; CODED]; for (k, b) in details::encode(&bits).into_iter().enumerate() { o[spread(k)] = b; } o
}
/// A detail's value is this far from 1 in either direction, on average (squared): the finer bits on top of it.
pub const ON_TOP: f32 = 0.04952;
pub fn read_details(l: &Layout, y: &[f32], v: &[f32]) -> Option<Vec<u8>> {
    let llr: Vec<f32> = (0..CODED).map(|k| { let i = l.places[FREE + spread(k)] as usize; (y[i] / (v[i] + ON_TOP)).clamp(-20.0, 20.0) }).collect(); let b = details::decode(&llr)?;
    Some(b.chunks(8).map(|b| b.iter().fold(0u8, |a, &x| a << 1 | x)).collect())
}
