//! V8: one picture in every 82 ms packet, for one audio channel. See docs/V8.md.
//!
//! The functions below are what Python calls (animation_modem/v8.py). None of them lets a Rust error
//! cross over: a sender or receiver that hits one says so in its return value.
mod bend;
mod block;
pub mod details;
pub mod format;
pub mod echo;
pub mod fast;
mod fft;
mod find;
mod grids;
#[cfg(feature = "placement-study")]
mod placement;
pub mod layout;
pub mod picture;
pub mod pictures;
pub mod receive;
pub mod send;
use format::*;
use grids::{Grids, REACH};
use layout::Layout;
use picture::Source;
use pictures::Shown;
use std::{panic::catch_unwind, panic::AssertUnwindSafe, slice::{from_raw_parts, from_raw_parts_mut}, time::Instant};

#[cfg(not(any(feature = "weighted-320", feature = "weighted-480", feature = "weighted-640")))]
pub const VERSION: u32 = 22;
#[cfg(all(feature = "weighted-320", not(feature = "fast-30")))]
pub const VERSION: u32 = 23;
#[cfg(feature = "fast-30")]
pub const VERSION: u32 = 26;
#[cfg(feature = "weighted-480")]
pub const VERSION: u32 = 24;
#[cfg(feature = "weighted-640")]
pub const VERSION: u32 = 25;
#[no_mangle]
pub extern "C" fn v8_version() -> u32 { VERSION }

pub struct Sender { blocks: fft::Blocks, f: Format, l: Layout, grids: Grids, error: String, keep: bool, shown: Option<Shown> }
#[no_mangle]
pub extern "C" fn v8_sender_new() -> *mut Sender { let f = Format::new(); let l = Layout::new(&f); Box::into_raw(Box::new(Sender { blocks: fft::Blocks::new(), f, l, grids: Grids::new(), error: String::new(), keep: false, shown: None })) }
/// # Safety
/// `s` comes from v8_sender_new and is not used again.
#[no_mangle]
pub unsafe extern "C" fn v8_sender_free(s: *mut Sender) { drop(Box::from_raw(s)); }
impl Sender {
    fn packet(&mut self, src: &Source, meta: &[u8], out: &mut [f32], took: &mut f32) {
        let start = Instant::now(); let (bytes, shown) = pictures::compress(src, (meta[0] >> 5) as usize, self.keep); self.shown = shown;
        let mut values = vec![0f32; 2 * CELLS]; for (&p, x) in self.l.places.iter().zip(self.grids.values(&bytes, &layout::coded(meta))) { values[p as usize] = x; }
        send::packet(&mut self.blocks, &self.f, &values, out); *took = start.elapsed().as_secs_f32() * 1e3;
    }
}
/// One picture to one packet. src: made for the aspect that is in meta. meta: 5 bytes. out: 3,920 samples.
/// took: ms. 0, or -1.
/// # Safety
/// Every pointer covers what is said above.
#[no_mangle]
pub unsafe extern "C" fn v8_send(s: *mut Sender, src: *const Source, meta: *const u8, out: *mut f32, took: *mut f32) -> i32 {
    let s = &mut *s;
    match catch_unwind(AssertUnwindSafe(|| s.packet(&*src, from_raw_parts(meta, META), from_raw_parts_mut(out, PACKET), &mut *took))) { Ok(()) => 0, Err(_) => { s.error = "internal error".into(); -1 } }
}
/// A source picture made ready for packets of one aspect: averaged down, toned, in YCbCr. It does not change after
/// that, so any thread may read it. Null when it cannot be made.
/// # Safety
/// rgb: h x w x 3 bytes.
#[no_mangle]
pub unsafe extern "C" fn v8_source_new(rgb: *const u8, h: usize, w: usize, brightness: f32, gamma: f32, aspect: u32) -> *mut Source {
    if h < 8 || w < 8 || !brightness.is_finite() || !gamma.is_finite() || gamma <= 0.0 { return std::ptr::null_mut(); }
    catch_unwind(AssertUnwindSafe(|| Box::into_raw(Box::new(Source::new(from_raw_parts(rgb, 3 * h * w), h, w, brightness, gamma, size(aspect as usize)))))).unwrap_or(std::ptr::null_mut())
}
/// # Safety
/// `s` comes from v8_source_new and is not used again.
#[no_mangle]
pub unsafe extern "C" fn v8_source_free(s: *mut Source) { drop(Box::from_raw(s)); }
/// The picture as V8 shrinks it, before any coding, for the sender's preview. aspect: as for v8_source_new.
/// out: brightness then two colour planes of the same size (YCbCr as in JPEG), v8_most_pixels() bytes at most. shape: height, width
/// # Safety
/// Every pointer covers what is said above.
#[no_mangle]
pub unsafe extern "C" fn v8_source_planes(src: *const Source, aspect: u32, out: *mut u8, shape: *mut u32) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        let s = size(aspect as usize); let out = from_raw_parts_mut(out, 3 * s.0 * s.1); let mut at = 0;
        for p in 0..3 { for x in (*src).plane(p, s.0, s.1) { out[at] = ((x + 1.0) * 127.5 + 0.5) as u8; at += 1; } }
        from_raw_parts_mut(shape, 2).copy_from_slice(&[s.0 as u32, s.1 as u32]);
    })).map_or(-1, |_| 0)
}
/// Copies the last error, cut to `room` bytes. -> its length
/// # Safety
/// `out` has `room` bytes.
#[no_mangle]
pub unsafe extern "C" fn v8_sender_error(s: *const Sender, out: *mut u8, room: usize) -> usize { let e = (*s).error.as_bytes(); let n = e.len().min(room); std::ptr::copy_nonoverlapping(e.as_ptr(), out, n); n }

pub struct Receiver { l: Layout, rx: receive::Rx, grids: Grids, finder: find::Finder }
#[no_mangle]
pub extern "C" fn v8_receiver_new() -> *mut Receiver { let f = Format::new(); Box::into_raw(Box::new(Receiver { l: Layout::new(&f), rx: receive::Rx::new(&f), grids: Grids::new(), finder: find::Finder::new(&f) })) }
/// # Safety
/// `r` comes from v8_receiver_new and is not used again.
#[no_mangle]
pub unsafe extern "C" fn v8_receiver_free(r: *mut Receiver) { drop(Box::from_raw(r)); }
/// Samples a receiver's planes can take, three together.
#[no_mangle]
pub extern "C" fn v8_most_pixels() -> usize { 3 * SHOWN.0 * SHOWN.1 }
/// Height << 16 | width of a picture of this aspect code when everything arrives.
#[no_mangle]
pub extern "C" fn v8_picture_size(aspect: usize) -> u32 { let (h, w) = size(aspect); (h << 16 | w) as u32 }
/// The picture of the last packet as a receiver shows it when everything arrives, for the sender's preview.
/// out, shape: as for v8_source_planes. keep: hold on to it from the next packet on (costs a little time). 0, or -1: there is none.
/// # Safety
/// `s` comes from v8_sender_new, out and shape are as large as said.
#[no_mangle]
pub unsafe extern "C" fn v8_sender_shown(s: *mut Sender, keep: i32, out: *mut u8, shape: *mut u32) -> i32 {
    let s = &mut *s; s.keep = keep != 0; let Some(x) = &s.shown else { return -1 }; if out.is_null() { return -1; } for (o, &x) in from_raw_parts_mut(out, x.data.len()).iter_mut().zip(&x.data) { *o = ((x + 1.0) * 127.5 + 0.5) as u8; }
    *shape = x.h as u32; *shape.add(1) = x.w as u32; 0
}
/// One packet of sound to one picture. start, scale: where the header was found, in samples of `audio`, and
/// how many of them make one 48 kHz sample. planes: brightness then two colour planes of the same size, -1..1.
/// info: height, width, noise next to signal (power), how many of the parts were read, start, scale.
/// planes null: only see whether the details can be read; meta is still filled in.
/// -> 1, or 0 when the details, or the first part cannot be read
/// # Safety
/// `planes` has v8_most_pixels() floats, `meta` 5 bytes, `info` 8 numbers.
#[no_mangle]
pub unsafe extern "C" fn v8_receive(r: *mut Receiver, audio: *const f64, n: usize, start: f64, scale: f64, looks: usize, meta: *mut u8, planes: *mut f32, info: *mut f64) -> i32 {
    let r = &mut *r; let (audio, info) = (from_raw_parts(audio, n), from_raw_parts_mut(info, 8)); info.fill(0.0);
    if n < 512 || !possible(n, start, scale) { return 0; } let whole = whole(audio); let audio = &whole[..];
    let got = catch_unwind(AssertUnwindSafe(|| {
        info[4] = start; info[5] = scale; let mut p = r.rx.packet(&r.l, audio, start, scale, looks)?; (info[4], info[5]) = r.rx.found; from_raw_parts_mut(meta, META).copy_from_slice(&p.meta); if planes.is_null() { return Some(()); }
        let (mut known, mut values) = read(&mut r.grids, &mut r.rx, &r.l, &mut p, looks);
        // no picture, or one with noisy detail: is there an echo to take off?
        for later in [false, true] {
            if known.got > 0 && (later || noise(&values.1) < NOISY) { break; } let Some((x, a)) = echo::clean(audio, start, scale, later) else { break };
            let Some(mut q) = r.rx.packet(&r.l, &x, start - a as f64, scale, looks) else { continue }; if q.meta != p.meta { continue; } let k = read(&mut r.grids, &mut r.rx, &r.l, &mut q, looks); if k.0.data.len() > known.data.len() || k.0.data.len() == known.data.len() && noise(&k.1.1) < noise(&values.1) { (known, values) = k; p = q; }
        }
        info[2] = noise(&values.1) as f64; if known.got == 0 { return None; }
        let x = pictures::restore((p.meta[0] >> 5) as usize, &known.data); from_raw_parts_mut(planes, x.data.len()).copy_from_slice(&x.data);
        info[0] = x.h as f64; info[1] = x.w as f64; info[3] = known.got as f64; Some(())
    }));
    matches!(got, Ok(Some(()))) as i32
}
/// Noise of the values: the middle one's, next to a signal of 1.
fn noise(v: &[f32]) -> f32 { let mut q = v.to_vec(); let n = q.len(); *q.select_nth_unstable_by(n / 2, |a, b| a.total_cmp(b)).1 }
/// With more noise than this it is worth looking for an echo.
const NOISY: f32 = 0.015;
/// A packet in the last stretch of `audio` (about two packets), found without its header. scale: the expected one.
/// found: its start and scale. -> 1 when there is one and its details can be read
/// # Safety
/// `found` has 2 numbers.
#[no_mangle]
pub unsafe extern "C" fn v8_find(r: *mut Receiver, audio: *const f64, n: usize, scale: f64, found: *mut f64) -> i32 {
    let r = &mut *r; let whole = whole(from_raw_parts(audio, n)); let audio = &whole[..]; let found = from_raw_parts_mut(found, 2);
    catch_unwind(AssertUnwindSafe(|| r.finder.find(audio, scale).into_iter().any(|(p, q)| { if !possible(n, p, q) { return false; } found[0] = p; found[1] = q; r.rx.packet(&r.l, audio, p, q, 1).is_some_and(|_| { (found[0], found[1]) = r.rx.found; true }) }) as i32)).unwrap_or(0)
}
/// Everything coded that can be read, and the values as last seen. When a part cannot be read, they are looked at again
/// with the best guess of them all serving as pilots, for as long as that helps.
fn read(grids: &mut Grids, rx: &mut receive::Rx, l: &Layout, p: &mut receive::Packet, looks: usize) -> (grids::Known, (Vec<f32>, Vec<f32>)) {
    let mut known = grids.start(&layout::coded(&p.meta)); let mut tried = false; let mut clearest: Option<(Vec<f32>, Vec<f32>)> = None; let mut first: Vec<f32> = vec![]; let (mut idle, mut last, mut more) = (0, f32::MAX, 2 * looks); let looks = if rx.torn() { 3 * looks } else { looks };
    loop {
        let before = known.got; let (mut y, mut v) = p.look(l);
        // Until the first part is read: guesses that nothing has confirmed make a value look better than it is, so none is
        // taken for more than twice as good as at first sight, or, where nothing was heard then, for much better than fair.
        if before == 0 { if first.is_empty() { first = v.clone(); } else { for (v, f) in v.iter_mut().zip(&first) { *v = v.max((0.5 * f).min(0.1)); } } }
        // and every value is as the clearest look so far had it
        if before == 0 { if let Some((a, b)) = &clearest { for i in 0..y.len() { if b[i] < v[i] { y[i] = a[i]; v[i] = b[i]; } } } clearest = Some((y.clone(), v.clone())); }
        // Keep the retry decision for this look even if the timing probe below fails.
        let retry = grids.read(&y, &v, &mut known);
        // clean enough, but the third part is not to be read: maybe only our own timing is in the way. Look once as if the line were clean.
        if known.got + 1 == CLEAR && known.settled && !tried && noise(&v) < REACH[known.got] { tried = true; let (x, open) = grids.guess(&y, &v, &known); let kept = rx.keep(p); rx.exactly(); rx.better(l, p, &x, &open); let (a, b) = p.look(l); grids.read(&a, &b, &mut known); if known.got >= CLEAR { (y, v) = (a, b); } else { rx.back(p, kept); } }
        if known.got >= CLEAR {
            // all but the last part is known now: timing and channel once more with that and with the sound read exactly
            let mut last = f32::MAX; for _ in 0..2 * GRIDS { if known.got == GRIDS { break; } let had = known.got; let (x, open) = grids.guess(&y, &v, &known); if !rx.exact { rx.exactly(); } rx.better(l, p, &x, &open); let (a, b) = p.look(l); let m = noise(&b); if m >= last { break; } let better = m < 0.9 * last; last = m; (y, v) = (a, b); grids.read(&y, &v, &mut known); if known.got == had && !better || known.got < GRIDS && m > 4.0 * REACH[known.got] { break; } }
            rx.exact = false; return (known, (y, v)); }
        if known.got == before { idle += 1; } else { idle = 0; } if idle > looks { if retry && grids.last(&y, &v, &mut known) { idle = 0; } else { return (known, (y, v)); } }
        if known.settled { let m = noise(&v); // the next part is out of reach: only worth it for as long as the noise goes down
            if m > REACH[known.got] { if more == 0 || m > 0.93 * last { if retry && grids.last(&y, &v, &mut known) { continue; } return (known, (y, v)); } last = m; more -= 1; idle = 0; } }
        let (x, open) = grids.guess(&y, &v, &known); if known.got >= 1 { known.settled = true; } rx.better(l, p, &x, &open);
    }
}
/// Can a packet begin here, at a speed there is?
fn possible(n: usize, start: f64, scale: f64) -> bool { (0.01..=64.0).contains(&scale) && start.is_finite() && start > -(format::PACKET as f64) * scale && start < n as f64 }
/// The sound without broken samples: one that is no number would spoil the whole packet.
fn whole(a: &[f64]) -> std::borrow::Cow<'_, [f64]> { if a.iter().all(|v| v.is_finite()) { a.into() } else { a.iter().map(|&v| if v.is_finite() { v } else { 0.0 }).collect::<Vec<_>>().into() } }
