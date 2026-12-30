//! V8: one picture in every 82 ms packet, for one audio channel. See docs/V8.md.
//!
//! The functions below are what Python calls (animation_modem/v8.py). None of them lets a Rust error
//! cross over: a sender or receiver that hits one says so in its return value.
pub mod av1;
mod bend;
mod block;
pub mod detail;
pub mod details;
pub mod format;
pub mod echo;
pub mod fast;
mod fft;
mod find;
mod heads; mod grids;
pub mod layout;
pub mod picture;
pub mod pictures;
pub mod receive;
pub mod send;
use format::*;
use grids::{Grids, QUIET};
use layout::Layout;
use picture::Source;
use pictures::{Compressor, Restorer};
use std::{panic::catch_unwind, panic::AssertUnwindSafe, slice::{from_raw_parts, from_raw_parts_mut}, time::Instant};

pub const VERSION: u32 = 15;
#[no_mangle]
pub extern "C" fn v8_version() -> u32 { VERSION }

pub struct Sender { f: Format, l: Layout, grids: Grids, coders: Vec<(usize, Compressor)>, error: String, keep: bool, shown: Option<av1::Planes> }
/// Aspects whose AV1 coders stay open.
const OPEN: usize = 3;
#[no_mangle]
pub extern "C" fn v8_sender_new() -> *mut Sender { let f = Format::new(); let l = Layout::new(&f); Box::into_raw(Box::new(Sender { f, l, grids: Grids::new(), coders: vec![], error: String::new(), keep: false, shown: None })) }
/// # Safety
/// `s` comes from v8_sender_new and is not used again.
#[no_mangle]
pub unsafe extern "C" fn v8_sender_free(s: *mut Sender) { drop(Box::from_raw(s)); }
impl Sender {
    fn coder(&mut self, aspect: usize) -> usize {
        self.coders.iter().position(|x| x.0 == aspect).unwrap_or_else(|| { if self.coders.len() >= OPEN { self.coders.remove(0); } self.coders.push((aspect, Compressor::new(aspect))); self.coders.len() - 1 })
    }
    fn packet(&mut self, src: &Source, meta: &[u8], budget: f32, out: &mut [f32], info: &mut [f32]) -> Result<(), String> {
        let start = Instant::now(); let ms = move || start.elapsed().as_secs_f32() * 1e3; let coder = self.coder((meta[0] >> 5) as usize);
        self.coders[coder].1.keep = self.keep; let mut c = self.coders[coder].1.picture(src, &|share| ms() > budget * share)?;
        let mut meta = meta.to_vec(); meta[0] = meta[0] & !PLAN | (c.plan as u8) << 2; let mut values = vec![0f32; 2 * CELLS]; for (&p, x) in self.l.places.iter().zip(self.grids.values([&c.base, &c.finest, &c.deep], &c.steps, &layout::coded(&meta))) { values[p as usize] = x; }
        send::packet(&self.f, &values, out); for (o, x) in info.iter_mut().zip([c.plan as f32, c.base.len() as f32, c.finest.len() as f32, c.tries as f32, ms(), c.deep.len() as f32]) { *o = x; } self.shown = c.shown.take(); Ok(())
    }
}
/// The plan's bits in the first byte of the details.
const PLAN: u8 = 12;
/// Get ready for pictures of this aspect code. 0, or -1 (see v8_sender_error).
/// # Safety
/// `s` comes from v8_sender_new.
#[no_mangle]
pub unsafe extern "C" fn v8_sender_open(s: *mut Sender, aspect: u32) -> i32 {
    let s = &mut *s; let k = s.coder(aspect as usize & 7); match s.coders[k].1.open() { Ok(()) => 0, Err(e) => { s.error = e; -1 } }
}
/// One picture to one packet. src: made for the aspect that is in meta. meta: 5 bytes, the plan is filled in here.
/// budget: milliseconds it should take at most. out: 3,920 samples. info: plan, bytes of the base, bytes of the
/// finest detail, tries, ms in all. 0, or -1.
/// # Safety
/// Every pointer covers what is said above.
#[no_mangle]
pub unsafe extern "C" fn v8_send(s: *mut Sender, src: *const Source, meta: *const u8, budget: f32, out: *mut f32, info: *mut f32) -> i32 {
    let s = &mut *s;
    let r = catch_unwind(AssertUnwindSafe(|| s.packet(&*src, from_raw_parts(meta, META), budget, from_raw_parts_mut(out, PACKET), from_raw_parts_mut(info, 8))));
    match r { Ok(Ok(())) => 0, Ok(Err(e)) => { s.error = e; -1 } Err(_) => { s.error = "internal error".into(); s.coders.clear(); -1 } }
}
/// A source picture made ready for packets of one aspect: averaged down, toned, in YCbCr. It does not change after
/// that, so any thread may read it. Null when it cannot be made.
/// # Safety
/// rgb: h x w x 3 bytes.
#[no_mangle]
pub unsafe extern "C" fn v8_source_new(rgb: *const u8, h: usize, w: usize, brightness: f32, gamma: f32, aspect: u32) -> *mut Source {
    if h < 8 || w < 8 { return std::ptr::null_mut(); }
    catch_unwind(AssertUnwindSafe(|| Box::into_raw(Box::new(Source::new(from_raw_parts(rgb, 3 * h * w), h, w, brightness, gamma, size(aspect as usize & 7, 0, DEEP)))))).unwrap_or(std::ptr::null_mut())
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
        let s = size(aspect as usize & 7, 0, DEEP); let out = from_raw_parts_mut(out, 3 * s.0 * s.1); let mut at = 0;
        for p in 0..3 { for x in (*src).plane(p, s.0, s.1) { out[at] = ((x + 1.0) * 127.5 + 0.5) as u8; at += 1; } }
        from_raw_parts_mut(shape, 2).copy_from_slice(&[s.0 as u32, s.1 as u32]);
    })).map_or(-1, |_| 0)
}
/// Copies the last error, cut to `room` bytes. -> its length
/// # Safety
/// `out` has `room` bytes.
#[no_mangle]
pub unsafe extern "C" fn v8_sender_error(s: *const Sender, out: *mut u8, room: usize) -> usize { let e = (*s).error.as_bytes(); let n = e.len().min(room); std::ptr::copy_nonoverlapping(e.as_ptr(), out, n); n }

pub struct Receiver { l: Layout, rx: receive::Rx, grids: Grids, pictures: Restorer, finder: find::Finder }
#[no_mangle]
pub extern "C" fn v8_receiver_new() -> *mut Receiver { let f = Format::new(); Box::into_raw(Box::new(Receiver { l: Layout::new(&f), rx: receive::Rx::new(&f), grids: Grids::new(), pictures: Restorer::default(), finder: find::Finder::new(&f) })) }
/// # Safety
/// `r` comes from v8_receiver_new and is not used again.
#[no_mangle]
pub unsafe extern "C" fn v8_receiver_free(r: *mut Receiver) { drop(Box::from_raw(r)); }
/// Samples a receiver's planes can take, three together.
#[no_mangle]
pub extern "C" fn v8_most_pixels() -> usize { (0..8).map(|a| size(a, 0, DEEP)).map(|(h, w)| 3 * h * w).max().unwrap() }
/// Height << 16 | width of a picture of this aspect code when everything arrives.
#[no_mangle]
pub extern "C" fn v8_picture_size(aspect: usize) -> u32 { let (h, w) = size(aspect, 0, DEEP); (h << 16 | w) as u32 }
/// The picture of the last packet as a receiver shows it when everything arrives, for the sender's preview.
/// out, shape: as for v8_source_planes. keep: hold on to it from the next packet on (costs a little time). 0, or -1: there is none.
/// # Safety
/// `s` comes from v8_sender_new, out and shape are as large as said.
#[no_mangle]
pub unsafe extern "C" fn v8_sender_shown(s: *mut Sender, keep: i32, out: *mut u8, shape: *mut u32) -> i32 {
    let s = &mut *s; s.keep = keep != 0; let Some(x) = &s.shown else { return -1 }; if out.is_null() { return -1; } let x = pictures::whole(x);
    let n = x.h * x.w; let out = from_raw_parts_mut(out, x.data.len()); for (i, (o, &x)) in out.iter_mut().zip(&x.data).enumerate() { *o = (if i < n { (x as f32 / picture::LUMA).min(1023.0) } else { ((x as f32 - 511.5) / picture::colour(1) + 511.5).clamp(0.0, 1023.0) } * (255.0 / 1023.0) + 0.5) as u8; }
    *shape = x.h as u32; *shape.add(1) = x.w as u32; 0
}
/// One packet of sound to one picture. start, scale: where the header was found, in samples of `audio`, and
/// how many of them make one 48 kHz sample. planes: brightness then two colour planes of the same size, -1..1.
/// info: height, width, noise next to signal (power), plan, start, scale, how much of the map's numbers got through
/// (0..1), 1 when the finest detail was used, 2 when the deep one was too.
/// planes null: only see whether the details can be read; meta is still filled in.
/// -> 1, or 0 when the details, or the base cannot be read
/// # Safety
/// `planes` has v8_most_pixels() floats, `meta` 5 bytes, `info` 8 numbers.
#[no_mangle]
pub unsafe extern "C" fn v8_receive(r: *mut Receiver, audio: *const f64, n: usize, start: f64, scale: f64, looks: usize, meta: *mut u8, planes: *mut f32, info: *mut f64) -> i32 {
    let r = &mut *r; let (audio, info) = (from_raw_parts(audio, n), from_raw_parts_mut(info, 8)); info.fill(0.0);
    if n < 512 || !start.is_finite() || !scale.is_finite() || scale <= 0.0 { return 0; }
    let got = catch_unwind(AssertUnwindSafe(|| {
        info[4] = start; info[5] = scale; let mut p = r.rx.packet(&r.l, audio, start, scale, looks)?; (info[4], info[5]) = r.rx.found; from_raw_parts_mut(meta, META).copy_from_slice(&p.meta); if planes.is_null() { return Some(()); }
        let (mut known, mut values) = read(&mut r.grids, &mut r.rx, &r.l, &mut p, looks);
        // no picture, or one with noisy detail: is there an echo to take off?
        for later in [false, true] {
            if known.got > 0 && (later || noise(&values.1) < NOISY) { break; } let Some((x, a)) = echo::clean(audio, start, scale, later) else { break };
            let Some(mut q) = r.rx.packet(&r.l, &x, start - a as f64, scale, looks) else { continue }; if q.meta != p.meta { continue; } let k = read(&mut r.grids, &mut r.rx, &r.l, &mut q, looks); if k.0.got > known.got || k.0.got == known.got && noise(&k.1.1) < noise(&values.1) { (known, values) = k; p = q; }
        }
        info[2] = noise(&values.1) as f64; if known.got == 0 { return None; }
        let [base, finest, deep] = &known.data; let steps = r.grids.steps(&values.0, &values.1, &known); let plan = ((p.meta[0] & PLAN) >> 2) as usize;
        let (there, whole, x) = r.pictures.picture((p.meta[0] >> 5) as usize, plan, base, &steps, if finest.is_empty() { None } else { Some(finest) }, if deep.is_empty() { None } else { Some(deep) })?; let x = pictures::whole(&x);
        info[0] = x.h as f64; info[1] = x.w as f64; info[3] = plan as f64; info[6] = there as f64; info[7] = whole as f64; let n = x.h * x.w;
        for (i, (o, x)) in from_raw_parts_mut(planes, x.data.len()).iter_mut().zip(&x.data).enumerate() { *o = if i < n { (*x as f32 / picture::LUMA).min(1023.0) } else { ((*x as f32 - 511.5) / picture::colour(1) + 511.5).clamp(0.0, 1023.0) } * (2.0 / 1023.0) - 1.0; } Some(())
    }));
    if got.is_err() { r.pictures = Restorer::default(); } matches!(got, Ok(Some(()))) as i32
}
/// Noise of the values: the middle one's, next to a signal of 1.
fn noise(v: &[f32]) -> f32 { let mut q = v.to_vec(); let n = q.len(); *q.select_nth_unstable_by(n / 2, |a, b| a.total_cmp(b)).1 }
/// With more noise than this the finest detail is out of reach, however well the timing is known.
const NEARLY: f32 = 1e-4;
/// With more than this the deep bits are out of reach.
const CLEAN: f32 = 1e-6;
/// With more noise than this it is worth looking for an echo.
const NOISY: f32 = 0.015;
/// A packet in the last stretch of `audio` (about two packets), found without its header. scale: the expected one.
/// found: its start and scale. -> 1 when there is one and its details can be read
/// # Safety
/// `found` has 2 numbers.
#[no_mangle]
pub unsafe extern "C" fn v8_find(r: *mut Receiver, audio: *const f64, n: usize, scale: f64, found: *mut f64) -> i32 {
    let r = &mut *r; let audio = from_raw_parts(audio, n); let found = from_raw_parts_mut(found, 2);
    catch_unwind(AssertUnwindSafe(|| r.finder.find(audio, scale).into_iter().any(|(p, q)| { found[0] = p; found[1] = q; r.rx.packet(&r.l, audio, p, q, 1).is_some_and(|_| { (found[0], found[1]) = r.rx.found; true }) }) as i32)).unwrap_or(0)
}
/// Everything coded that can be read, and the values as last seen. When a part cannot be read, they are looked at again
/// with the best guess of them all serving as pilots, for as long as that helps.
fn read(grids: &mut Grids, rx: &mut receive::Rx, l: &Layout, p: &mut receive::Packet, looks: usize) -> (grids::Known, (Vec<f32>, Vec<f32>)) {
    let mut known = grids.start(&layout::coded(&p.meta)); let mut tried = false; let mut clearest: Option<(Vec<f32>, Vec<f32>)> = None; let (mut idle, mut last, mut more) = (0, f32::MAX, 2 * looks); let looks = if rx.torn() { 3 * looks } else { looks };
    loop {
        let before = known.got; let (mut y, mut v) = p.look(l);
        // until the base is read, every value as the clearest look so far had it
        if before == 0 { if let Some((a, b)) = &clearest { for i in 0..y.len() { if b[i] < v[i] { y[i] = a[i]; v[i] = b[i]; } } } clearest = Some((y.clone(), v.clone())); }
        grids.read(&y, &v, &mut known);
        // nearly clean, but the finest detail is not to be read: maybe only our own timing is in the way. Look once as if the line were clean.
        if known.got == 1 && known.settled && !tried && noise(&v) < NEARLY { tried = true; let (x, open) = grids.guess(&y, &v, &known); let kept = rx.keep(p); rx.exactly(); rx.better(l, p, &x, &open); let (a, b) = p.look(l); grids.read(&a, &b, &mut known); if known.got > 1 { (y, v) = (a, b); } else { rx.back(p, kept); } }
        if known.got >= DEEP {
            // every place is known now: timing and channel once more with that and with the sound read exactly, for the deep bits
            let mut last = f32::MAX; for _ in 0..3 { if known.got == GRIDS { break; } let (x, open) = grids.guess(&y, &v, &known); if !rx.exact { rx.exactly(); } rx.better(l, p, &x, &open); let (a, b) = p.look(l); let m = noise(&b); if m >= last { break; } last = m; (y, v) = (a, b); grids.read(&y, &v, &mut known); if m > CLEAN { break; } }
            rx.exact = false; return (known, (y, v)); }
        if known.got == before { idle += 1; } else { idle = 0; } if idle > looks { return (known, (y, v)); }
        if known.settled { let m = noise(&v); // the finest is out of reach; the map's numbers still gain by another look, as long as the noise goes down
            if m > QUIET * QUIET { if more == 0 || m > 0.93 * last { return (known, (y, v)); } last = m; more -= 1; idle = 0; } }
        let (x, open) = grids.guess(&y, &v, &known); if known.got == 1 { known.settled = true; } rx.better(l, p, &x, &open);
    }
}

/// For make_tables only: what this libaom writes first for a picture. -> bytes: length, header, length, grey picture
/// # Safety
/// `out` has 512 bytes.
#[no_mangle]
pub unsafe extern "C" fn v8_opening(aspect: usize, plan: usize, kind: usize, out: *mut u8) -> usize {
    let (h, w) = size(aspect, plan, kind);
    let Some(e) = av1::Encoder::open(h, w, pictures::role(kind)) else { return 0 }; let mut b = vec![e.seq.len() as u8]; b.extend(&e.seq); b.push(e.grey.len() as u8); b.extend(&e.grey);
    if e.seq.len() > 255 || e.grey.len() > 255 { return 0; } std::ptr::copy_nonoverlapping(b.as_ptr(), out, b.len()); b.len()
}

/// For learn_detail.py only: see Compressor::count. sums, n: 1536 numbers each, added to.
/// # Safety
/// Every pointer covers what is said above.
#[no_mangle]
pub unsafe extern "C" fn v8_detail_count(s: *mut Sender, src: *const Source, aspect: usize, plan: usize, sums: *mut f64, n: *mut f64) -> i32 {
    let s = &mut *s; let k = s.coder(aspect); s.coders[k].1.count(&*src, plan, from_raw_parts_mut(sums, detail::KINDS), from_raw_parts_mut(n, detail::KINDS)).map_or(-1, |_| 0)
}
