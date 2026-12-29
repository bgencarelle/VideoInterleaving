//! The picture, in three parts that all belong to the same packet: a small AV1 picture (the base), the numbers of the
//! map on top of it (detail.rs), and one more AV1 picture that starts from the two and holds the finest detail.
use crate::av1::{Decoder, Encoder, Planes, Role};
use crate::detail::{self, Map, Touches};
use crate::format::{openings, size, BASE, FINEST, KINDS, MAP, PLANS, ROOM};
use crate::picture::Source;

/// at this step or worse the base would look squeezed, and a smaller plan is used
const TOO_COARSE: i32 = 53;
/// at this step (0 best .. 63) or better a larger plan may do, which is tried every RETRY packets
const FINE: i32 = 45;
const RETRY: u32 = 8;
const FULL: f32 = 1023.0;

/// Our sharp cubic (B=0, C=1/2). Both ends must get the same numbers, so: plain f32 steps in a fixed order.
fn enlarge(a: &[u16], h: usize, w: usize, hh: usize, ww: usize, out: &mut [u16]) {
    let cubic = |f: f32| { let (g, k) = (f * f, f * f * f); [-0.5 * f + g - 0.5 * k, 1.0 - 2.5 * g + 1.5 * k, 0.5 * f + 2.0 * g - 1.5 * k, -0.5 * g + 0.5 * k] };
    let at = |i: usize, n: usize, m: usize| { let p = (i as f32 + 0.5) * n as f32 / m as f32 - 0.5; let b = p.floor(); (std::array::from_fn::<usize, 4, _>(|j| (b as isize - 1 + j as isize).clamp(0, n as isize - 1) as usize), cubic(p - b)) };
    let columns: Vec<_> = (0..ww).map(|x| at(x, w, ww)).collect(); let mut t = vec![0f32; h * ww];
    for y in 0..h { let r = &a[y * w..(y + 1) * w]; for (o, (i, q)) in t[y * ww..(y + 1) * ww].iter_mut().zip(&columns) { *o = q[0] * r[i[0]] as f32 + q[1] * r[i[1]] as f32 + q[2] * r[i[2]] as f32 + q[3] * r[i[3]] as f32; } }
    for y in 0..hh { let (i, q) = at(y, h, hh); let r = i.map(|k| &t[k * ww..(k + 1) * ww]);
        for (x, o) in out[y * ww..(y + 1) * ww].iter_mut().enumerate() { let v = q[0] * r[0][x] + q[1] * r[1][x] + q[2] * r[2][x] + q[3] * r[3][x]; *o = (v + 0.5).clamp(0.0, FULL) as u16; } }
}
fn enlarged(a: &Planes, s: (usize, usize)) -> Planes {
    let mut o = Planes::new(s.0, s.1); for p in 0..3 { let ((h, w), (hh, ww)) = (a.shape(p), o.shape(p)); enlarge(a.plane(p), h, w, hh, ww, o.plane_mut(p)); } o
}

pub fn role(kind: usize) -> Role { if kind == BASE { Role::First } else { Role::Later } }
struct Stage { encoder: Encoder, size: (usize, usize), room: usize, step: i32, busy: f32 }
/// How much there is to send: the small steps between neighbours in what is still missing.
fn busy(a: &Planes, b: Option<&Planes>) -> f32 {
    let (h, w) = (a.h, a.w); let x = a.plane(0); let d: Vec<f32> = match b { Some(b) => x.iter().zip(b.plane(0)).map(|(p, q)| *p as f32 - *q as f32).collect(), None => x.iter().map(|&p| p as f32).collect() };
    let mut s = 0f64; for y in 0..h - 1 { let (r, n) = (&d[y * w..(y + 1) * w], &d[(y + 1) * w..(y + 2) * w]); let mut t = 0f32; for i in 0..w - 1 { t += (r[i] - r[i + 1]).abs() + (r[i] - n[i]).abs(); } s += t as f64; }
    (s / ((h - 1) * (w - 1)) as f64) as f32 + 0.01
}
impl Stage {
    fn open(aspect: usize, plan: usize, kind: usize) -> Result<Stage, String> {
        let s = size(aspect, plan, kind); let role = role(kind);
        let encoder = Encoder::open(s.0, s.1, role).ok_or("libaom would not open")?;
        let known = openings(aspect, plan, kind).ok_or("tables.bin is incomplete")?;
        if encoder.seq != known.0 { return Err("this libaom version writes a different AV1 header than V8 expects; run native/v8/make_tables.py --check".into()); }
        Ok(Stage { encoder, size: s, room: ROOM[kind], step: 36, busy: 0.0 })
    }
    /// The best quality that fits, in a few tries. `late` says when time is up: then the best so far will do.
    fn fit(&mut self, a: &Planes, from: Option<&Planes>, late: &dyn Fn() -> bool, tries: &mut u32) -> Option<(i32, Vec<u8>)> {
        let b = busy(a, from); let mut q = self.step; if self.busy > 0.0 { q = (q as f32 + 16.0 * (b / self.busy).ln()).round().clamp(8.0, 62.0) as i32; } self.busy = b;
        let room = self.room as f32; let goal = (room * if from.is_some() { 0.965 } else { 0.95 }).ln(); let mut best: Option<(i32, Vec<u8>)> = None; let mut seen: Vec<(i32, f32)> = vec![];
        for t in 0..9 {
            let r = self.encoder.frame(a, q, from)?; *tries += 1; let n = r.len() as f32; seen.push((q, n));
            // the receiver drops the zeros that fill up the stage, so a frame may not end in one
            if n <= room && r.last() != Some(&0) && best.as_ref().map_or(true, |b| r.len() > b.1.len()) { best = Some((q, r)); }
            if best.as_ref().map_or(false, |b| t >= 4 || b.1.len() as f32 >= if from.is_some() { 0.93 } else { 0.86 } * room || late()) { break; }
            if from.is_some() && late() { break; }
            let over = seen.iter().filter(|s| s.1 > room).max_by_key(|s| s.0); let under = seen.iter().filter(|s| s.1 <= room).min_by_key(|s| s.0);
            let next = match (over, under) {
                // between the two nearest: a straight line in log bytes
                (Some(&(a, x)), Some(&(b, y))) => { if b - a <= 1 { break; } let (x, y) = (x.ln(), y.ln()); let mut k = ((a as f32 + (b - a) as f32 * (x - goal) / (x - y)).ceil() as i32).clamp(a + 1, b - 1);
                    if t > 1 && b - a > 4 && y < goal - 0.7 { k = k.min(a + ((b - a) / 2).max(1)); } k }
                _ if n > room => q + (((n.ln() - goal) / 0.09).ceil() as i32).max(1),
                _ => q - (((goal - n.ln()) / 0.09) as i32).clamp(1, 8),
            }.clamp(1, 63);
            if seen.iter().any(|s| s.0 == next) { break; } q = next;
        }
        self.step = best.as_ref().map_or(36, |b| b.0); best
    }
}
/// The parts of one picture, ready for a packet: the base, the step of every value (detail.rs), and the finest detail
/// (empty when there was no time for it).
pub struct Compressed { pub plan: usize, pub base: Vec<u8>, pub steps: Vec<u8>, pub finest: Vec<u8>, pub touches: Vec<f32>, pub tries: u32 }
#[derive(Default)]
struct Plan { stages: [Option<Stage>; KINDS], decoders: Decoders }
pub struct Compressor { aspect: usize, plans: [Plan; PLANS.len()], now: usize, fine: u32 }
impl Compressor {
    pub fn new(aspect: usize) -> Compressor { Compressor { aspect, plans: Default::default(), now: 0, fine: 0 } }
    /// Open everything now, so that the first pictures are not late.
    pub fn open(&mut self) -> Result<(), String> { for k in 0..PLANS.len() { for i in 0..KINDS { self.stage(k, i)?; } } Ok(()) }
    fn stage(&mut self, k: usize, i: usize) -> Result<&mut Stage, String> { let s = &mut self.plans[k].stages[i]; if s.is_none() { *s = Some(Stage::open(self.aspect, k, i)?); } Ok(s.as_mut().unwrap()) }
    /// The base, and the plan it asked for. `late(x)`: is this share of the time gone?
    fn base(&mut self, src: &Source, late: &dyn Fn(f32) -> bool, tries: &mut u32) -> Result<(usize, Vec<u8>), String> {
        const LAST: usize = PLANS.len() - 1; let mut k = self.now; if self.fine >= RETRY && k > 0 { k -= 1; self.fine = 0; }
        loop {
            let s = self.stage(k, BASE)?; let a = src.planes(s.size); let r = s.fit(&a, None, &|| late(0.4), tries); let hurry = late(0.3);
            match r {
                Some((q, f)) if q < TOO_COARSE || k == LAST || hurry => { self.fine = if q < FINE { self.fine + 1 } else { 0 }; self.now = if hurry && q >= TOO_COARSE { (k + 1).min(LAST) } else { k }; return Ok((k, f)); }
                None if k == LAST => { self.now = k; break; }
                _ => k += 1,
            }
        }
        // Noise can be too much even so: then this part, which must always arrive, is sent blurred.
        for part in [2, 4, 8] { let s = self.stage(k, BASE)?; let a = enlarged(&src.planes((s.size.0 / part / 2 * 2, s.size.1 / part / 2 * 2)), s.size); if let Some((_, f)) = s.fit(&a, None, &|| late(0.5), tries) { return Ok((k, f)); } }
        Err("the picture did not fit".into())
    }
    pub fn picture(&mut self, src: &Source, late: &dyn Fn(f32) -> bool) -> Result<Compressed, String> {
        let mut tries = 0; let (plan, base) = self.base(src, late, &mut tries)?;
        let small = self.plans[plan].decoders.picture(self.aspect, plan, BASE, &base, None).ok_or("the base did not decode")?;
        let s = size(self.aspect, plan, MAP); let big = enlarged(&small, s); let map = Map::new(&big, plan); let steps = detail::steps(&map, &src.planes(s), &big); let mut o = Compressed { plan, base, steps, finest: vec![], touches: vec![], tries };
        if late(0.7) { return Ok(o); }
        let known: Vec<_> = o.steps.iter().map(|&m| detail::sure(m)).collect(); let shown = detail::picture(&map, &big, &known).0; let s = self.stage(plan, FINEST)?; let from = enlarged(&shown, s.size);
        let full = src.planes(s.size);
        if let Some((_, f)) = s.fit(&full, Some(&from), &|| late(1.0), &mut o.tries) { if let Some(done) = self.plans[plan].decoders.picture(self.aspect, plan, FINEST, &f, Some(&shown)) { o.touches = Touches::new(&done, plan).take(&full, &done); } o.finest = f; } Ok(o)
    }
    /// For learn_detail.py: the squares of the numbers a picture of this plan would have to send.
    pub fn count(&mut self, src: &Source, plan: usize, sums: &mut [f64], n: &mut [f64]) -> Option<()> {
        let s = self.stage(plan, BASE).ok()?; let (_, f) = s.fit(&src.planes(s.size), None, &|| false, &mut 0)?; let small = self.plans[plan].decoders.picture(self.aspect, plan, BASE, &f, None)?;
        let s = size(self.aspect, plan, MAP); detail::count(&src.planes(s), &enlarged(&small, s), sums, n); Some(())
    }
    /// The same for the last touches: what a whole picture still lacks.
    pub fn count_touches(&mut self, src: &Source, plan: usize, sums: &mut [f64], n: &mut [f64]) -> Option<()> {
        let s = self.stage(plan, BASE).ok()?; let (_, f) = s.fit(&src.planes(s.size), None, &|| false, &mut 0)?; let small = self.plans[plan].decoders.picture(self.aspect, plan, BASE, &f, None)?;
        let s = size(self.aspect, plan, MAP); let big = enlarged(&small, s); let map = Map::new(&big, plan); let known: Vec<_> = detail::steps(&map, &src.planes(s), &big).iter().map(|&m| detail::sure(m)).collect(); let shown = detail::picture(&map, &big, &known).0;
        let s = self.stage(plan, FINEST).ok()?; let full = src.planes(s.size); let from = enlarged(&shown, s.size); let (_, f) = s.fit(&full, Some(&from), &|| false, &mut 0)?; let done = self.plans[plan].decoders.picture(self.aspect, plan, FINEST, &f, Some(&shown))?; detail::count_touches(&full, &done, sums, n); Some(())
    }
}
/// One decoder for every kind of AV1 picture of a plan, opened when needed.
#[derive(Default)]
struct Decoders([Option<Decoder>; KINDS]);
impl Decoders {
    fn picture(&mut self, aspect: usize, plan: usize, i: usize, f: &[u8], before: Option<&Planes>) -> Option<Planes> {
        let s = size(aspect, plan, i); let d = &mut self.0[i]; if d.is_none() { let k = openings(aspect, plan, i)?; *d = Decoder::open(s.0, s.1, k.0, k.1); }
        let from = before.map(|b| enlarged(b, s)); let r = d.as_mut()?.frame(f, from.as_ref()); if r.is_none() { *d = None; } r
    }
}
/// What was received, back to a picture.
#[derive(Default)]
pub struct Restorer { open: Vec<((usize, usize), Decoders)> }
impl Restorer {
    /// `known`: of the map's step in every value. `finest`: when it arrived. -> (how much of the map got through, was the finest used, the picture)
    pub fn picture(&mut self, aspect: usize, plan: usize, base: &[u8], known: &[detail::Step], finest: Option<&[u8]>, touches: &[f32]) -> Option<(f32, bool, Planes)> {
        let k = self.open.iter().position(|d| d.0 == (aspect, plan)).unwrap_or_else(|| { if self.open.len() >= 4 { self.open.remove(0); } self.open.push(((aspect, plan), Decoders::default())); self.open.len() - 1 }); let d = &mut self.open[k].1;
        let big = enlarged(&d.picture(aspect, plan, BASE, base, None)?, size(aspect, plan, MAP)); let (shown, there) = detail::picture(&Map::new(&big, plan), &big, known);
        if let Some(mut p) = finest.and_then(|f| d.picture(aspect, plan, FINEST, f, Some(&shown))) { Touches::new(&p, plan).put(&mut p, touches); return Some((1.0, true, p)); } Some((there, false, shown))
    }
}
