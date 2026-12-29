//! V8: one picture in every 82 ms packet, for one audio channel. See docs/V8.md.
//!
//! The functions below are what Python calls (animation_modem/v8.py). None of them lets a Rust error
//! cross over: a sender or receiver that hits one says so in its return value.
pub mod av1;
mod bend;
mod block;
pub mod details;
pub mod format;
pub mod levels;
pub mod picture;
pub mod pictures;
pub mod receive;
pub mod send;
pub mod sharp;
use format::*;
use levels::{Layout, Zones};
use picture::{Source, Transform};
use pictures::{Compressor, Restorer};
use sharp::Sharp;
use std::{panic::catch_unwind, panic::AssertUnwindSafe, slice::{from_raw_parts, from_raw_parts_mut}, time::Instant};

pub const VERSION: u32 = 4;
#[no_mangle]
pub extern "C" fn v8_version() -> u32 { VERSION }

/// The source is taken to patterns at this many times the sent size, so that shrinking costs them nothing.
const FINE: usize = 2;
struct Shape { aspect: usize, zones: Zones, y: Transform, c: Transform }
impl Shape { fn new(aspect: usize, l: &Layout, fine: usize) -> Shape { let (h, w) = size(aspect); Shape { aspect, zones: Zones::new(aspect, l), y: Transform::new(h, w, fine), c: Transform::new(h / 2, w / 2, fine) } } }
fn shape<'a>(all: &'a mut Vec<Shape>, aspect: usize, l: &Layout, fine: usize) -> &'a Shape {
    let i = all.iter().position(|x| x.aspect == aspect).unwrap_or_else(|| { all.push(Shape::new(aspect, l, fine)); all.len() - 1 }); &all[i]
}
pub struct Sender { f: Format, l: Layout, sharp: Sharp, shapes: Vec<Shape>, coders: Vec<(usize, Compressor)>, error: String }
/// Aspects whose AV1 coders stay open.
const OPEN: usize = 3;
#[no_mangle]
pub extern "C" fn v8_sender_new() -> *mut Sender { let f = Format::new(); let l = Layout::new(&f); Box::into_raw(Box::new(Sender { f, l, sharp: Sharp::new(), shapes: vec![], coders: vec![], error: String::new() })) }
/// # Safety
/// `s` comes from v8_sender_new and is not used again.
#[no_mangle]
pub unsafe extern "C" fn v8_sender_free(s: *mut Sender) { drop(Box::from_raw(s)); }
impl Sender {
    fn coder(&mut self, aspect: usize) -> usize {
        self.coders.iter().position(|x| x.0 == aspect).unwrap_or_else(|| { if self.coders.len() >= OPEN { self.coders.remove(0); } self.coders.push((aspect, Compressor::new(aspect))); self.coders.len() - 1 })
    }
    fn packet(&mut self, rgb: &[u8], h: usize, w: usize, brightness: f32, gamma: f32, meta: &[u8], budget: f32, out: &mut [f32], info: &mut [f32]) -> Result<(), String> {
        let start = Instant::now(); let ms = move || start.elapsed().as_secs_f32() * 1e3; let aspect = (meta[0] >> 5) as usize; let coder = self.coder(aspect); let s = shape(&mut self.shapes, aspect, &self.l, FINE); let (sh, sw) = (FINE * s.zones.size.0, FINE * s.zones.size.1);
        let src = Source::new(rgb, h, w, brightness, gamma, (sh, sw)); let mut c = [s.y.patterns(&src.plane(0, sh, sw)), s.c.patterns(&src.plane(1, sh / 2, sw / 2)), s.c.patterns(&src.plane(2, sh / 2, sw / 2))]; let begun = ms();
        let fine = self.coders[coder].1.picture(&src, &|share| ms() > budget * share)?; let coded = ms();
        let mut data = vec![]; for (f, n) in fine.stages.iter().zip(ROOM) { let end = data.len() + n; data.extend_from_slice(f); data.resize(end, 0); }
        let mut meta = meta.to_vec(); meta[0] = meta[0] & !12 | (fine.plan as u8) << 2; let mut values = vec![0f32; 2 * CELLS]; let (zone, base) = levels::write(&self.l, &s.zones, &mut c, &meta, &mut values);
        for (&p, x) in self.l.places.iter().zip(self.sharp.values(&data, &base)) { values[p as usize] += x; }
        send::packet(&self.f, &values, out); info.copy_from_slice(&[zone as f32, fine.plan as f32, fine.stages[0].len() as f32, fine.stages[1].len() as f32, fine.stages[2].len() as f32, fine.tries as f32, coded - begun, ms()]); Ok(())
    }
}
/// Get ready for pictures of this aspect code. 0, or -1 (see v8_sender_error).
/// # Safety
/// `s` comes from v8_sender_new.
#[no_mangle]
pub unsafe extern "C" fn v8_sender_open(s: *mut Sender, aspect: u32) -> i32 {
    let s = &mut *s; let a = aspect as usize & 7; shape(&mut s.shapes, a, &s.l, FINE); let k = s.coder(a); match s.coders[k].1.open() { Ok(()) => 0, Err(e) => { s.error = e; -1 } }
}
/// One picture to one packet. rgb: h x w x 3 bytes. meta: 5 bytes. budget: milliseconds it should
/// take at most. out: 3,920 samples. info: zone, plan, bytes of the three sharp pictures, tries, ms compressing,
/// ms in all. 0, or -1.
/// # Safety
/// Every pointer covers what is said above.
#[no_mangle]
pub unsafe extern "C" fn v8_send(s: *mut Sender, rgb: *const u8, h: usize, w: usize, brightness: f32, gamma: f32, meta: *const u8, budget: f32, out: *mut f32, info: *mut f32) -> i32 {
    let s = &mut *s; if h < 8 || w < 8 { s.error = "the picture is too small".into(); return -1; }
    let r = catch_unwind(AssertUnwindSafe(|| s.packet(from_raw_parts(rgb, 3 * h * w), h, w, brightness, gamma, from_raw_parts(meta, META), budget, from_raw_parts_mut(out, PACKET), from_raw_parts_mut(info, 8))));
    match r { Ok(Ok(())) => 0, Ok(Err(e)) => { s.error = e; -1 } Err(_) => { s.error = "internal error".into(); s.shapes.clear(); s.coders.clear(); -1 } }
}
/// Copies the last error, cut to `room` bytes. -> its length
/// # Safety
/// `out` has `room` bytes.
#[no_mangle]
pub unsafe extern "C" fn v8_sender_error(s: *const Sender, out: *mut u8, room: usize) -> usize { let e = (*s).error.as_bytes(); let n = e.len().min(room); std::ptr::copy_nonoverlapping(e.as_ptr(), out, n); n }

pub struct Receiver { l: Layout, rx: receive::Rx, sharp: Sharp, shapes: Vec<Shape>, pictures: Restorer }
#[no_mangle]
pub extern "C" fn v8_receiver_new() -> *mut Receiver { let f = Format::new(); Box::into_raw(Box::new(Receiver { l: Layout::new(&f), rx: receive::Rx::new(&f), sharp: Sharp::new(), shapes: vec![], pictures: Restorer::default() })) }
/// # Safety
/// `r` comes from v8_receiver_new and is not used again.
#[no_mangle]
pub unsafe extern "C" fn v8_receiver_free(r: *mut Receiver) { drop(Box::from_raw(r)); }
/// Samples a receiver's planes can take, three together.
#[no_mangle]
pub extern "C" fn v8_most_pixels() -> usize { (0..8).flat_map(|a| [size(a), sharp_size(a, 0, 0), sharp_size(a, 0, 1), sharp_size(a, 0, 2)]).map(|(h, w)| h * w * 3 / 2).max().unwrap() }
/// One packet of sound to one picture. start, scale: where the header was found, in samples of `audio`, and
/// how many of them make one 48 kHz sample. planes: brightness then two half-size colour planes, -1..1.
/// room: how far each brightness pattern (orthonormal cosine transform of the plane) may be off, infinite
/// where none was sent.
/// info: height, width, noise next to signal (power), zone, start, scale, parts of the sharp layer read, its
/// pictures used. With 0 of them these are the levels; with 1 or 2 `room` means nothing, and the levels have
/// filled in what the small picture lacks; the third picture is shown as it is.
/// planes null: only see whether the details can be read; meta is still filled in.
/// -> 1, or 0 when the details cannot be read
/// # Safety
/// `planes` has v8_most_pixels() floats, `room` two thirds of that, `meta` 5 bytes, `info` 8 numbers.
#[no_mangle]
pub unsafe extern "C" fn v8_receive(r: *mut Receiver, audio: *const f64, n: usize, start: f64, scale: f64, looks: usize, meta: *mut u8, planes: *mut f32, room: *mut f32, info: *mut f64) -> i32 {
    let r = &mut *r; let (audio, info) = (from_raw_parts(audio, n), from_raw_parts_mut(info, 8)); info.fill(0.0);
    if n < 512 || !start.is_finite() || !scale.is_finite() || scale <= 0.0 { return 0; }
    let got = catch_unwind(AssertUnwindSafe(|| {
        info[4] = start; info[5] = scale; let mut p = r.rx.packet(&r.l, audio, start, scale, looks)?; (info[4], info[5]) = r.rx.found; from_raw_parts_mut(meta, META).copy_from_slice(&p.meta); if planes.is_null() { return Some(()); }
        let (y, v) = p.look(&r.l); let mut known = r.sharp.read(&y, &v, None);
        if (1..PARTS.len()).contains(&known.parts) { let (x, off) = r.sharp.sent(&known, &y); r.rx.better(&r.l, &mut p, &x, &off); let (y, v) = p.look(&r.l); known = r.sharp.read(&y, &v, Some(known)); }
        let mut q = p.values.v.clone(); q.sort_unstable_by(|a, b| a.total_cmp(b)); info[2] = q[q.len() / 2] as f64; info[3] = p.zone as f64; info[6] = known.parts as f64;
        let mut sharp = None; if known.parts > 0 { let mut stages = vec![]; let mut at = 0; for n in ROOM { if at + n > known.data.len() { break; } let s = &known.data[at..at + n]; at += n; stages.push(&s[..s.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1)]); }
            if let Some((k, x)) = r.pictures.picture((p.meta[0] >> 5) as usize, (p.meta[0] >> 2 & 3) as usize, &stages) { sharp = Some(x); info[7] = k as f64; } }
        let whole = |x: &av1::Planes, o: &mut [f32]| { let n = x.h * x.w; for (i, (o, x)) in o.iter_mut().zip(&x.data).enumerate() { *o = if i < n { (*x as f32 / picture::LUMA).min(1023.0) } else { *x as f32 } * (2.0 / 1023.0) - 1.0; } };
        if let Some(x) = &sharp { if info[7] as usize == ROOM.len() { info[0] = x.h as f64; info[1] = x.w as f64; whole(x, &mut from_raw_parts_mut(planes, x.data.len())[..]); return Some(()); } }
        let s = shape(&mut r.shapes, (p.meta[0] >> 5) as usize, &r.l, 1); let (h, w) = s.zones.size; let x = levels::read(&r.l, &s.zones, p.zone, &p.bands, &p.values.y, &p.values.v);
        info[0] = h as f64; info[1] = w as f64;
        if let Some(q) = &sharp {
            let o = from_raw_parts_mut(planes, h * w * 3 / 2); whole(&pictures::enlarged(q, (h, w)), o); let (y, c) = o.split_at_mut(h * w); let (u, v) = c.split_at_mut(h * w / 4);
            let lost = levels::missing(&x, &[s.y.patterns(y), s.c.patterns(u), s.c.patterns(v)]); let mut add = vec![0f32; h * w]; let unit = 1.0 / (picture::FULL * picture::FULL);
            for (k, plane) in [y, u, v].into_iter().enumerate() { let (t, w) = if k == 0 { (&s.y, w) } else { (&s.c, w / 2) }; let add = &mut add[..plane.len()]; t.picture(&lost[k].0, add); levels::mend(plane, add, lost[k].1 * unit, w); for x in plane.iter_mut() { *x = x.clamp(-1.0, 1.0); } }
            return Some(());
        }
        let o = from_raw_parts_mut(planes, h * w * 3 / 2); let (y, c) = o.split_at_mut(h * w); let (u, v) = c.split_at_mut(h * w / 4); s.y.picture(&x.c[0], y); s.c.picture(&x.c[1], u); s.c.picture(&x.c[2], v);
        let k = ((h * w) as f32).sqrt() / picture::FULL; for (o, x) in from_raw_parts_mut(room, h * w).iter_mut().zip(&x.room) { *o = x * k; }
        Some(())
    }));
    if got.is_err() { r.shapes.clear(); r.pictures = Restorer::default(); } matches!(got, Ok(Some(()))) as i32
}

/// For make_tables only: what this libaom writes first for a picture. -> bytes: length, header, length, grey picture
/// # Safety
/// `out` has 512 bytes.
#[no_mangle]
pub unsafe extern "C" fn v8_opening(aspect: usize, plan: usize, stage: usize, out: *mut u8) -> usize {
    let (h, w) = sharp_size(aspect, plan, stage); let role = if stage == 0 { av1::Role::First } else { av1::Role::Later { careful: stage == 1 } };
    let Some(e) = av1::Encoder::open(h, w, role) else { return 0 }; let mut b = vec![e.seq.len() as u8]; b.extend(&e.seq); b.push(e.grey.len() as u8); b.extend(&e.grey);
    if e.seq.len() > 255 || e.grey.len() > 255 { return 0; } std::ptr::copy_nonoverlapping(b.as_ptr(), out, b.len()); b.len()
}
