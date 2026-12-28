//! V8: one picture in every 82 ms packet, for one audio channel. See docs/V8.md.
//!
//! The functions below are what Python calls (animation_modem/v8.py). None of them lets a Rust error
//! cross over: a sender or receiver that hits one says so in its return value.
pub mod av1;
mod bend;
mod block;
pub mod format;
pub mod picture;
pub mod receive;
pub mod send;
use format::*;
use picture::{Compressor, Restorer, Source, STAGES};
use std::{panic::catch_unwind, panic::AssertUnwindSafe, slice::{from_raw_parts, from_raw_parts_mut}, time::Instant};

pub const VERSION: u32 = 2;
#[no_mangle]
pub extern "C" fn v8_version() -> u32 { VERSION }

pub struct Sender { tx: send::Tx, aspects: Vec<(usize, Compressor)>, error: String }
#[no_mangle]
pub extern "C" fn v8_sender_new() -> *mut Sender { Box::into_raw(Box::new(Sender { tx: send::Tx::new(), aspects: vec![], error: String::new() })) }
/// # Safety
/// `s` comes from v8_sender_new and is not used again.
#[no_mangle]
pub unsafe extern "C" fn v8_sender_free(s: *mut Sender) { drop(Box::from_raw(s)); }
impl Sender {
    fn aspect(&mut self, a: usize) -> usize {
        self.aspects.iter().position(|x| x.0 == a).unwrap_or_else(|| { if self.aspects.len() >= 3 { self.aspects.remove(0); } self.aspects.push((a, Compressor::new(a))); self.aspects.len() - 1 })
    }
    fn packet(&mut self, rgb: &[u8], h: usize, w: usize, brightness: f32, gamma: f32, meta: &[u8], budget: f32, out: &mut [f32], info: &mut [f32]) -> Result<(), String> {
        let start = Instant::now(); let aspect = (meta[0] >> 5) as usize; let mut src = Source::new(rgb, h, w, brightness, gamma, aspect); let shrunk = start.elapsed().as_secs_f32() * 1e3;
        let k = self.aspect(aspect); let c = self.aspects[k].1.picture(&mut src, start, budget)?; let squeezed = start.elapsed().as_secs_f32() * 1e3;
        let mut main = vec![0u8; SIDE[0]]; main[..META].copy_from_slice(meta); main[0] = meta[0] & !12 | (c.plan as u8) << 2;
        main[META..META + c.stages[0].len()].copy_from_slice(&c.stages[0]); let p = META + ROOM[0]; main[p..p + c.stages[1].len()].copy_from_slice(&c.stages[1]);
        let mut quiet = vec![0u8; SIDE[1]]; quiet[..c.stages[2].len()].copy_from_slice(&c.stages[2]);
        self.tx.packet(&main, &quiet, out);
        let all = start.elapsed().as_secs_f32() * 1e3; info.copy_from_slice(&[c.plan as f32, c.stages[0].len() as f32, c.stages[1].len() as f32, c.stages[2].len() as f32, c.tries as f32, shrunk, squeezed - shrunk, all]); Ok(())
    }
}
/// Get ready for pictures of this aspect code. 0, or -1 (see v8_sender_error).
/// # Safety
/// `s` comes from v8_sender_new.
#[no_mangle]
pub unsafe extern "C" fn v8_sender_open(s: *mut Sender, aspect: u32) -> i32 {
    let s = &mut *s; let k = s.aspect(aspect as usize & 7); match s.aspects[k].1.open() { Ok(()) => 0, Err(e) => { s.error = e; -1 } }
}
/// One picture to one packet. rgb: h x w x 3 bytes. meta: 5 bytes. budget: milliseconds it should take at
/// most. out: 3,920 samples. info: plan, bytes of the three stages, tries, ms shrinking, compressing, all.
/// # Safety
/// Every pointer covers what is said above.
#[no_mangle]
pub unsafe extern "C" fn v8_send(s: *mut Sender, rgb: *const u8, h: usize, w: usize, brightness: f32, gamma: f32, meta: *const u8, budget: f32, out: *mut f32, info: *mut f32) -> i32 {
    let s = &mut *s; if h < 8 || w < 8 { s.error = "the picture is too small".into(); return -1; }
    let r = catch_unwind(AssertUnwindSafe(|| s.packet(from_raw_parts(rgb, 3 * h * w), h, w, brightness, gamma, from_raw_parts(meta, META), budget, from_raw_parts_mut(out, PACKET), from_raw_parts_mut(info, 8))));
    match r { Ok(Ok(())) => 0, Ok(Err(e)) => { s.error = e; -1 } Err(_) => { s.error = "internal error".into(); s.aspects.clear(); -1 } }
}
/// Copies the last error, cut to `room` bytes. -> its length
/// # Safety
/// `out` has `room` bytes.
#[no_mangle]
pub unsafe extern "C" fn v8_sender_error(s: *const Sender, out: *mut u8, room: usize) -> usize { let e = (*s).error.as_bytes(); let n = e.len().min(room); std::ptr::copy_nonoverlapping(e.as_ptr(), out, n); n }

pub struct Receiver { rx: receive::Rx, pictures: Restorer }
#[no_mangle]
pub extern "C" fn v8_receiver_new() -> *mut Receiver { Box::into_raw(Box::new(Receiver { rx: receive::Rx::new(), pictures: Restorer::default() })) }
/// # Safety
/// `r` comes from v8_receiver_new and is not used again.
#[no_mangle]
pub unsafe extern "C" fn v8_receiver_free(r: *mut Receiver) { drop(Box::from_raw(r)); }
/// Samples a receiver's planes can take, three together.
#[no_mangle]
pub extern "C" fn v8_most_pixels() -> usize { (0..8).map(|a| { let (h, w) = size(a, 0, STAGES - 1); h * w * 3 / 2 }).max().unwrap() }
/// One packet of sound to one picture. start, scale: where the header was found, in samples of `audio`, and
/// how many of them make one 48 kHz sample. planes: brightness then two half-size colour planes, -1..1.
/// info: height, width, stages used, main grids, quiet grids, plan, start and scale x 1000 off (ppm).
/// -> 0: no picture could be read. 1..3: the picture, from that many stages.
/// # Safety
/// `planes` has v8_most_pixels() floats, `meta` 5 bytes, `info` 8 numbers.
#[no_mangle]
pub unsafe extern "C" fn v8_receive(r: *mut Receiver, audio: *const f64, n: usize, start: f64, scale: f64, looks: usize, meta: *mut u8, planes: *mut f32, info: *mut f64) -> i32 {
    let r = &mut *r; let (audio, info) = (from_raw_parts(audio, n), from_raw_parts_mut(info, 8)); info.fill(0.0);
    if n < 512 || !start.is_finite() || !scale.is_finite() || scale <= 0.0 { return 0; }
    let got = catch_unwind(AssertUnwindSafe(|| {
        let (p0, sc, up) = receive::end_marker(audio, start, scale); let mut data = Vec::with_capacity(2048); let grids = r.rx.packet(audio, p0, sc, up, &mut data, looks);
        info[3] = grids[0] as f64; info[4] = grids[1] as f64; info[6] = p0; info[7] = sc;
        if grids[0] < 2 { return None; }
        from_raw_parts_mut(meta, META).copy_from_slice(&data[..META]); let mut stages = vec![&data[META..META + ROOM[0]]];
        if grids[0] == MB { stages.push(&data[META + ROOM[0]..SIDE[0]]); if grids[1] == MB { stages.push(&data[SIDE[0]..SIDE[0] + SIDE[1]]); } }
        for s in stages.iter_mut() { let n = s.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1); *s = &s[..n]; }
        r.pictures.picture((data[0] >> 5) as usize, (data[0] >> 2 & 3) as usize, &stages).map(|x| (x.0, x.1, data[0] >> 2 & 3))
    }));
    match got {
        Ok(Some((k, p, plan))) => { info[0] = p.h as f64; info[1] = p.w as f64; info[2] = k as f64; info[5] = plan as f64; let n = p.h * p.w; let full = 1023.0; for (i, (o, x)) in from_raw_parts_mut(planes, p.data.len()).iter_mut().zip(&p.data).enumerate() { *o = if i < n { (*x as f32 / picture::LUMA).min(full) } else { *x as f32 } * (2.0 / full) - 1.0; } k as i32 }
        Ok(None) => 0,
        Err(_) => { r.pictures = Restorer::default(); 0 }
    }
}

/// For make_tables only: what this libaom writes first for a stage. -> bytes: length, header, length, grey picture
/// # Safety
/// `out` has 512 bytes.
#[no_mangle]
pub unsafe extern "C" fn v8_opening(aspect: usize, plan: usize, stage: usize, out: *mut u8) -> usize {
    let (h, w) = size(aspect, plan, stage); let role = match stage { 0 => av1::Role::First, 1 => av1::Role::Later { careful: true }, _ => av1::Role::Later { careful: false } };
    let Some(e) = av1::Encoder::open(h, w, role) else { return 0 }; let mut b = vec![e.seq.len() as u8]; b.extend(&e.seq); b.push(e.grey.len() as u8); b.extend(&e.grey);
    if e.seq.len() > 255 || e.grey.len() > 255 { return 0; } std::ptr::copy_nonoverlapping(b.as_ptr(), out, b.len()); b.len()
}
