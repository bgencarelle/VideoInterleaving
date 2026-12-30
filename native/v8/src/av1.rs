//! AV1 frames without the parts both ends already know.
use std::os::raw::{c_int, c_void};
extern "C" {
    fn v8_enc_open(w: c_int, h: c_int, full: c_int, speed: c_int, usage: c_int, tune: c_int) -> *mut c_void;
    fn v8_enc_close(e: *mut c_void);
    fn v8_enc_frame(e: *mut c_void, y: *const u16, u: *const u16, v: *const u16, q: c_int, kind: c_int, out: *mut u8, room: c_int) -> c_int;
    fn v8_enc_reference(e: *mut c_void, y: *const u16, u: *const u16, v: *const u16) -> c_int;
    fn v8_dec_open() -> *mut c_void;
    fn v8_dec_close(d: *mut c_void);
    fn v8_dec_reference(d: *mut c_void, w: c_int, h: c_int, full: c_int, y: *const u16, u: *const u16, v: *const u16) -> c_int;
    fn v8_dec_frame(d: *mut c_void, data: *const u8, n: c_int, w: c_int, h: c_int, full: c_int, out: *mut u16) -> c_int;
}

/// Brightness and two colour planes, half as large (cut = 2) or as large (1), one after the other, 10 bits.
#[derive(Clone)]
/// `share`: how much of its range colour is coded at (picture::colour).
pub struct Planes { pub h: usize, pub w: usize, pub cut: usize, pub share: f32, pub data: Vec<u16> }
impl Planes {
    pub fn new(h: usize, w: usize, cut: usize) -> Planes { Planes { h, w, cut, share: crate::picture::colour(cut), data: vec![512; h * w + 2 * (h / cut) * (w / cut)] } }
    pub fn shape(&self, p: usize) -> (usize, usize) { if p == 0 { (self.h, self.w) } else { (self.h / self.cut, self.w / self.cut) } }
    fn start(&self, p: usize) -> usize { let n = self.h * self.w; [0, n, n + (self.h / self.cut) * (self.w / self.cut)][p] }
    pub fn plane(&self, p: usize) -> &[u16] { let (h, w) = self.shape(p); let s = self.start(p); &self.data[s..s + h * w] }
    pub fn plane_mut(&mut self, p: usize) -> &mut [u16] { let (h, w) = self.shape(p); let s = self.start(p); &mut self.data[s..s + h * w] }
}

fn leb(mut n: usize) -> Vec<u8> {
    let mut o = vec![];
    loop { let c = (n & 127) as u8; n >>= 7; o.push(c | if n > 0 { 128 } else { 0 }); if n == 0 { return o; } }
}
/// (sequence header, frame header byte + frame body without its length)
fn strip(b: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    let (mut seq, mut frame, mut i) = (vec![], vec![], 0);
    while i < b.len() {
        let kind = b[i] >> 3 & 15;
        if b[i] & 2 == 0 { return None; }
        let mut j = i + 1 + (b[i] >> 2 & 1) as usize; let (mut n, mut s) = (0usize, 0);
        loop { let c = *b.get(j)?; n |= ((c & 127) as usize) << s; s += 7; j += 1; if c & 128 == 0 { break; } }
        let body = b.get(j..j + n)?;
        if kind == 1 { seq = b[i..j + n].to_vec(); }
        if kind == 3 || kind == 6 { if !frame.is_empty() { return None; } frame.push(b[i]); frame.extend_from_slice(body); }
        i = j + n;
    }
    if frame.is_empty() { None } else { Some((seq, frame)) }
}
/// A frame the way the AV1 decoder wants it.
fn whole(frame: &[u8], seq: &[u8]) -> Vec<u8> {
    let mut o = vec![0x12, 0]; o.extend_from_slice(seq); o.push(frame[0]); o.extend(leb(frame.len() - 1)); o.extend_from_slice(&frame[1..]); o
}

pub struct Encoder { p: *mut c_void, buffer: Vec<u8>, pub seq: Vec<u8>, pub grey: Vec<u8> }
unsafe impl Send for Encoder {}
#[derive(Clone, Copy, PartialEq)]
pub enum Role { First, Later, Deep }
impl Role {
    /// Colour goes at half size in the base, where every byte counts, and at full size in the later part.
    pub fn cut(self) -> usize { if self == Role::Later { 1 } else { 2 } }
}
impl Encoder {
    pub fn open(h: usize, w: usize, role: Role) -> Option<Encoder> {
        // Plain error for the later part: judged by structure it leaves out whole letters. In this mode (real time)
        // speed 6 is as close to the picture as 5; 7 and up lose colour. The base loses visibly from 7 on.
        let (speed, usage, tune) = match role { Role::First => (6, 2, 1), Role::Later | Role::Deep => (6, 1, 0) };
        let p = unsafe { v8_enc_open(w as c_int, h as c_int, (role.cut() == 1) as c_int, speed, usage, tune) };
        if p.is_null() { return None; }
        let mut e = Encoder { p, buffer: vec![0; 1 << 18], seq: vec![], grey: vec![] };
        let grey = Planes::new(h, w, role.cut()); let (seq, frame) = e.raw(&grey, 40, 0)?; e.seq = seq; e.grey = frame;
        if role != Role::First { e.raw(&grey, 40, 1)?; }
        Some(e)
    }
    fn raw(&mut self, a: &Planes, q: i32, kind: c_int) -> Option<(Vec<u8>, Vec<u8>)> {
        let n = unsafe { v8_enc_frame(self.p, a.plane(0).as_ptr(), a.plane(1).as_ptr(), a.plane(2).as_ptr(), q, kind, self.buffer.as_mut_ptr(), self.buffer.len() as c_int) };
        if n <= 0 { None } else { strip(&self.buffer[..n as usize]) }
    }
    /// One picture at quality step q (0 best .. 63). With a reference it carries only what is missing from it.
    pub fn frame(&mut self, a: &Planes, q: i32, from: Option<&Planes>) -> Option<Vec<u8>> {
        if let Some(r) = from { if unsafe { v8_enc_reference(self.p, r.plane(0).as_ptr(), r.plane(1).as_ptr(), r.plane(2).as_ptr()) } != 0 { return None; } }
        self.raw(a, q, if from.is_some() { 2 } else { 0 }).map(|x| crate::heads::short(&x.1, from.is_some()))
    }
}
impl Drop for Encoder { fn drop(&mut self) { unsafe { v8_enc_close(self.p) } } }

pub struct Decoder { p: *mut c_void, h: usize, w: usize, cut: usize, seq: Vec<u8> }
unsafe impl Send for Decoder {}
impl Decoder {
    /// seq and grey: what every encoder of this size writes first, known to both ends (tables.bin).
    pub fn open(h: usize, w: usize, cut: usize, seq: &[u8], grey: &[u8]) -> Option<Decoder> {
        let p = unsafe { v8_dec_open() }; if p.is_null() { return None; }
        let mut d = Decoder { p, h, w, cut, seq: seq.to_vec() }; d.run(&whole(grey, seq))?; Some(d)
    }
    fn run(&mut self, b: &[u8]) -> Option<Planes> {
        let mut o = Planes::new(self.h, self.w, self.cut);
        if unsafe { v8_dec_frame(self.p, b.as_ptr(), b.len() as c_int, self.w as c_int, self.h as c_int, (self.cut == 1) as c_int, o.data.as_mut_ptr()) } == 0 { Some(o) } else { None }
    }
    pub fn frame(&mut self, f: &[u8], from: Option<&Planes>) -> Option<Planes> {
        let f = &crate::heads::long(f, from.is_some())[..]; if f.len() < 2 { return None; }
        match from {
            Some(r) => { if unsafe { v8_dec_reference(self.p, self.w as c_int, self.h as c_int, (self.cut == 1) as c_int, r.plane(0).as_ptr(), r.plane(1).as_ptr(), r.plane(2).as_ptr()) } != 0 { return None; } self.run(&whole(f, &[])) }
            None => { let seq = self.seq.clone(); self.run(&whole(f, &seq)) }
        }
    }
}
impl Drop for Decoder { fn drop(&mut self) { unsafe { v8_dec_close(self.p) } } }
