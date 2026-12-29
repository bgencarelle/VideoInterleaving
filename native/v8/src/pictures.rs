//! The picture: one to three AV1 frames, each starting from the one before, all in the same packet. A frame is used
//! only when every byte of it arrived, so what is shown is always whole: just smaller and softer on worse sound.
use crate::av1::{Decoder, Encoder, Planes, Role};
use crate::format::{openings, size, PLANS, ROOM, STAGES};
use crate::picture::Source;

/// at this step or worse the first stage would look squeezed, and a smaller plan is used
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

struct Stage { encoder: Encoder, size: (usize, usize), room: usize, step: i32, busy: f32 }
/// How much there is to send: the small steps between neighbours in what is still missing.
fn busy(a: &Planes, b: Option<&Planes>) -> f32 {
    let (h, w) = (a.h, a.w); let x = a.plane(0); let d: Vec<f32> = match b { Some(b) => x.iter().zip(b.plane(0)).map(|(p, q)| *p as f32 - *q as f32).collect(), None => x.iter().map(|&p| p as f32).collect() };
    let mut s = 0f64; for y in 0..h - 1 { let (r, n) = (&d[y * w..(y + 1) * w], &d[(y + 1) * w..(y + 2) * w]); let mut t = 0f32; for i in 0..w - 1 { t += (r[i] - r[i + 1]).abs() + (r[i] - n[i]).abs(); } s += t as f64; }
    (s / ((h - 1) * (w - 1)) as f64) as f32 + 0.01
}
impl Stage {
    fn open(aspect: usize, plan: usize, stage: usize) -> Result<Stage, String> {
        let s = size(aspect, plan, stage); let role = if stage == 0 { Role::First } else { Role::Later { careful: stage == 1 } };
        let encoder = Encoder::open(s.0, s.1, role).ok_or("libaom would not open")?;
        let known = openings(aspect, plan, stage).ok_or("tables.bin is incomplete")?;
        if encoder.seq != known.0 { return Err("this libaom version writes a different AV1 header than V8 expects; run native/v8/make_tables.py --check".into()); }
        Ok(Stage { encoder, size: s, room: ROOM[stage], step: 36, busy: 0.0 })
    }
    /// The best quality that fits, in a few tries. `late` says when time is up: then the best so far will do.
    fn fit(&mut self, a: &Planes, from: Option<&Planes>, late: &dyn Fn() -> bool, tries: &mut u32) -> Option<(i32, Vec<u8>)> {
        let b = busy(a, from); let mut q = self.step; if self.busy > 0.0 { q = (q as f32 + 16.0 * (b / self.busy).ln()).round().clamp(8.0, 62.0) as i32; } self.busy = b;
        let room = self.room as f32; let goal = (room * 0.95).ln(); let mut best: Option<(i32, Vec<u8>)> = None; let mut seen: Vec<(i32, f32)> = vec![];
        for t in 0..9 {
            let r = self.encoder.frame(a, q, from)?; *tries += 1; let n = r.len() as f32; seen.push((q, n));
            // the receiver drops the zeros that fill up the stage, so a frame may not end in one
            if n <= room && r.last() != Some(&0) && best.as_ref().map_or(true, |b| r.len() > b.1.len()) { best = Some((q, r)); }
            if best.as_ref().map_or(false, |b| t >= 4 || b.1.len() as f32 >= 0.86 * room || late()) { break; }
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


struct Plan { aspect: usize, stages: Vec<Stage>, decoders: Decoders }
/// Bytes of the pictures; empty where none fitted.
#[derive(Default)]
pub struct Compressed { pub plan: usize, pub stages: [Vec<u8>; STAGES], pub tries: u32 }
pub struct Compressor { aspect: usize, plans: [Option<Plan>; PLANS.len()], now: usize, fine: u32 }
impl Compressor {
    pub fn new(aspect: usize) -> Compressor { Compressor { aspect, plans: std::array::from_fn(|_| None), now: 0, fine: 0 } }
    /// Open everything now, so that the first pictures are not late.
    pub fn open(&mut self) -> Result<(), String> { for k in 0..PLANS.len() { self.plan(k)?; } Ok(()) }
    fn plan(&mut self, k: usize) -> Result<&mut Plan, String> {
        if self.plans[k].is_none() { let stages = (0..STAGES).map(|i| Stage::open(self.aspect, k, i)).collect::<Result<_, _>>()?; self.plans[k] = Some(Plan { aspect: self.aspect, stages, decoders: Decoders::default() }); }
        Ok(self.plans[k].as_mut().unwrap())
    }
    /// `late(x)`: is this share of the time gone?
    pub fn picture(&mut self, src: &Source, late: &dyn Fn(f32) -> bool) -> Result<Compressed, String> {
        let mut o = Compressed::default(); const LAST: usize = PLANS.len() - 1; let mut k = self.now; if self.fine >= RETRY && k > 0 { k -= 1; self.fine = 0; }
        let mut first = None;
        loop {
            let s = &mut self.plan(k)?.stages[0]; let a = src.lifted(s.size, 0); let r = s.fit(&a, None, &|| late(0.4), &mut o.tries); let hurry = late(0.3);
            match r {
                Some((q, f)) if q < TOO_COARSE || k == LAST || hurry => { self.fine = if q < FINE { self.fine + 1 } else { 0 }; self.now = if hurry && q >= TOO_COARSE { (k + 1).min(LAST) } else { k }; first = Some(f); break; }
                None if k == LAST => { self.now = k; break; }
                _ => k += 1,
            }
        }
        o.plan = k; let plan = self.plan(k)?;
        // Noise can be too much even so: then this stage, which must always arrive, is sent blurred.
        for part in [2, 4, 8] { if first.is_none() { let s = plan.stages[0].size; let a = enlarged(&src.planes((s.0 / part / 2 * 2, s.1 / part / 2 * 2)), s); first = plan.stages[0].fit(&a, None, &|| late(0.5), &mut o.tries).map(|x| x.1); } }
        o.stages[0] = first.ok_or("the picture did not fit")?; let mut before = plan.decoders.picture(plan.aspect, k, 0, &o.stages[0], None).ok_or("a stage did not decode")?;
        for i in 1..STAGES {
            let part = [0.0, 0.7, 1.0][i]; if late(part) { break; }
            let s = plan.stages[i].size; let from = enlarged(&before, s); let Some((_, f)) = plan.stages[i].fit(&src.lifted(s, i), Some(&from), &|| late(part), &mut o.tries) else { break };
            if i + 1 < STAGES { let Some(p) = plan.decoders.picture(plan.aspect, k, i, &f, Some(&before)) else { break }; before = p; } o.stages[i] = f;
        }
        Ok(o)
    }
}
/// One decoder for every picture of a plan, opened when needed.
#[derive(Default)]
struct Decoders([Option<Decoder>; STAGES]);
impl Decoders {
    fn picture(&mut self, aspect: usize, plan: usize, i: usize, f: &[u8], before: Option<&Planes>) -> Option<Planes> {
        let s = size(aspect, plan, i); let d = &mut self.0[i]; if d.is_none() { let k = openings(aspect, plan, i)?; *d = Decoder::open(s.0, s.1, k.0, k.1); }
        let from = before.map(|b| enlarged(b, s)); let r = d.as_mut()?.frame(f, from.as_ref()); if r.is_none() { *d = None; } r
    }
}
/// Received bytes back to a picture.
#[derive(Default)]
pub struct Restorer { open: Vec<((usize, usize), Decoders)> }
impl Restorer {
    /// -> how many of the pictures were used, and the last of them
    pub fn picture(&mut self, aspect: usize, plan: usize, stages: &[&[u8]]) -> Option<(usize, Planes)> {
        let k = self.open.iter().position(|d| d.0 == (aspect, plan)).unwrap_or_else(|| { if self.open.len() >= 4 { self.open.remove(0); } self.open.push(((aspect, plan), Decoders::default())); self.open.len() - 1 });
        let mut o: Option<(usize, Planes)> = None; for (i, f) in stages.iter().enumerate() { match self.open[k].1.picture(aspect, plan, i, f, o.as_ref().map(|x| &x.1)) { Some(p) => o = Some((i + 1, p)), None => break } } o
    }
}
