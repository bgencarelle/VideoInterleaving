//! V8: one picture in every 82 ms packet, for one audio channel. See docs/V8.md.
//!
//! The functions below are what Python calls (animation_modem/v8.py). None of them lets a Rust error
//! cross over: a sender or receiver that hits one says so in its return value.
mod bend;
pub mod details;
pub mod format;
pub mod levels;
pub mod picture;
pub mod receive;
pub mod send;
use format::*;
use levels::{Layout, Zones};
use picture::{Source, Transform};
use std::{panic::catch_unwind, panic::AssertUnwindSafe, slice::{from_raw_parts, from_raw_parts_mut}, time::Instant};

pub const VERSION: u32 = 3;
#[no_mangle]
pub extern "C" fn v8_version() -> u32 { VERSION }

/// The source is taken to patterns at this many times the sent size, so that shrinking costs them nothing.
const FINE: usize = 2;
struct Shape { aspect: usize, zones: Zones, y: Transform, c: Transform }
impl Shape { fn new(aspect: usize, l: &Layout, fine: usize) -> Shape { let (h, w) = size(aspect); Shape { aspect, zones: Zones::new(aspect, l), y: Transform::new(h, w, fine), c: Transform::new(h / 2, w / 2, fine) } } }
fn shape<'a>(all: &'a mut Vec<Shape>, aspect: usize, l: &Layout, fine: usize) -> &'a Shape {
    let i = all.iter().position(|x| x.aspect == aspect).unwrap_or_else(|| { all.push(Shape::new(aspect, l, fine)); all.len() - 1 }); &all[i]
}
pub struct Sender { f: Format, l: Layout, shapes: Vec<Shape>, error: String }
#[no_mangle]
pub extern "C" fn v8_sender_new() -> *mut Sender { let f = Format::new(); let l = Layout::new(&f); Box::into_raw(Box::new(Sender { f, l, shapes: vec![], error: String::new() })) }
/// # Safety
/// `s` comes from v8_sender_new and is not used again.
#[no_mangle]
pub unsafe extern "C" fn v8_sender_free(s: *mut Sender) { drop(Box::from_raw(s)); }
impl Sender {
    fn packet(&mut self, rgb: &[u8], h: usize, w: usize, brightness: f32, gamma: f32, meta: &[u8], out: &mut [f32], info: &mut [f32]) {
        let start = Instant::now(); let aspect = (meta[0] >> 5) as usize; let s = shape(&mut self.shapes, aspect, &self.l, FINE); let (sh, sw) = (FINE * s.zones.size.0, FINE * s.zones.size.1);
        let src = Source::new(rgb, h, w, brightness, gamma, (sh, sw)); let mut c = [s.y.patterns(&src.plane(0, sh, sw)), s.c.patterns(&src.plane(1, sh / 2, sw / 2)), s.c.patterns(&src.plane(2, sh / 2, sw / 2))];
        let mut values = vec![0f32; 2 * CELLS]; let zone = levels::write(&self.l, &s.zones, &mut c, meta, &mut values); send::packet(&self.f, &values, out); info[0] = zone as f32; info[1] = start.elapsed().as_secs_f32() * 1e3;
    }
}
/// Get ready for pictures of this aspect code.
/// # Safety
/// `s` comes from v8_sender_new.
#[no_mangle]
pub unsafe extern "C" fn v8_sender_open(s: *mut Sender, aspect: u32) { let s = &mut *s; shape(&mut s.shapes, aspect as usize & 7, &s.l, FINE); }
/// One picture to one packet. rgb: h x w x 3 bytes. meta: 5 bytes. out: 3,920 samples. info: zone, ms. 0, or -1.
/// # Safety
/// Every pointer covers what is said above.
#[no_mangle]
pub unsafe extern "C" fn v8_send(s: *mut Sender, rgb: *const u8, h: usize, w: usize, brightness: f32, gamma: f32, meta: *const u8, out: *mut f32, info: *mut f32) -> i32 {
    let s = &mut *s; if h < 8 || w < 8 { s.error = "the picture is too small".into(); return -1; }
    let r = catch_unwind(AssertUnwindSafe(|| s.packet(from_raw_parts(rgb, 3 * h * w), h, w, brightness, gamma, from_raw_parts(meta, META), from_raw_parts_mut(out, PACKET), from_raw_parts_mut(info, 2))));
    if r.is_err() { s.error = "internal error".into(); s.shapes.clear(); return -1; } 0
}
/// Copies the last error, cut to `room` bytes. -> its length
/// # Safety
/// `out` has `room` bytes.
#[no_mangle]
pub unsafe extern "C" fn v8_sender_error(s: *const Sender, out: *mut u8, room: usize) -> usize { let e = (*s).error.as_bytes(); let n = e.len().min(room); std::ptr::copy_nonoverlapping(e.as_ptr(), out, n); n }

pub struct Receiver { l: Layout, rx: receive::Rx, shapes: Vec<Shape> }
#[no_mangle]
pub extern "C" fn v8_receiver_new() -> *mut Receiver { let f = Format::new(); Box::into_raw(Box::new(Receiver { l: Layout::new(&f), rx: receive::Rx::new(&f), shapes: vec![] })) }
/// # Safety
/// `r` comes from v8_receiver_new and is not used again.
#[no_mangle]
pub unsafe extern "C" fn v8_receiver_free(r: *mut Receiver) { drop(Box::from_raw(r)); }
/// Samples a receiver's planes can take, three together.
#[no_mangle]
pub extern "C" fn v8_most_pixels() -> usize { (0..8).map(|a| { let (h, w) = size(a); h * w * 3 / 2 }).max().unwrap() }
/// One packet of sound to one picture. start, scale: where the header was found, in samples of `audio`, and
/// how many of them make one 48 kHz sample. planes: brightness then two half-size colour planes, -1..1.
/// room: how far each brightness pattern (orthonormal cosine transform of the plane) may be off, infinite
/// where none was sent.
/// info: height, width, noise next to signal (power), zone, start, scale.
/// planes null: only see whether the details can be read; meta is still filled in.
/// -> 1, or 0 when the details cannot be read
/// # Safety
/// `planes` has v8_most_pixels() floats, `room` two thirds of that, `meta` 5 bytes, `info` 6 numbers.
#[no_mangle]
pub unsafe extern "C" fn v8_receive(r: *mut Receiver, audio: *const f64, n: usize, start: f64, scale: f64, looks: usize, meta: *mut u8, planes: *mut f32, room: *mut f32, info: *mut f64) -> i32 {
    let r = &mut *r; let (audio, info) = (from_raw_parts(audio, n), from_raw_parts_mut(info, 6)); info.fill(0.0);
    if n < 512 || !start.is_finite() || !scale.is_finite() || scale <= 0.0 { return 0; }
    let got = catch_unwind(AssertUnwindSafe(|| {
        info[4] = start; info[5] = scale; let p = r.rx.packet(&r.l, audio, start, scale, looks)?; (info[4], info[5]) = r.rx.found; from_raw_parts_mut(meta, META).copy_from_slice(&p.meta); if planes.is_null() { return Some(()); }
        let s = shape(&mut r.shapes, (p.meta[0] >> 5) as usize, &r.l, 1); let (h, w) = s.zones.size; let x = levels::read(&r.l, &s.zones, p.zone, &p.bands, &p.values.y, &p.values.v);
        let o = from_raw_parts_mut(planes, h * w * 3 / 2); let (y, c) = o.split_at_mut(h * w); let (u, v) = c.split_at_mut(h * w / 4); s.y.picture(&x.c[0], y); s.c.picture(&x.c[1], u); s.c.picture(&x.c[2], v);
        let k = ((h * w) as f32).sqrt() / picture::FULL; for (o, x) in from_raw_parts_mut(room, h * w).iter_mut().zip(&x.room) { *o = x * k; }
        let mut q = p.values.v; q.sort_unstable_by(|a, b| a.total_cmp(b)); info[0] = h as f64; info[1] = w as f64; info[2] = q[q.len() / 2] as f64; info[3] = p.zone as f64; Some(())
    }));
    if got.is_err() { r.shapes.clear(); } matches!(got, Ok(Some(()))) as i32
}
