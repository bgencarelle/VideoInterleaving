//! Pictures: shrinking the source, and one to three compressed stages, each starting from the one before.
use crate::av1::{Decoder, Encoder, Planes, Role};
use crate::format::{openings, size, PLANS, ROOM};
use std::time::Instant;

pub const STAGES: usize = 3;
/// 0 best .. 63: at this step or worse the first stage would look squeezed, and a smaller plan is used
const TOO_COARSE: i32 = 47;
/// at this step or better a larger plan may do, which is tried every RETRY packets
const FINE: i32 = 40;
const RETRY: u32 = 8;
/// Brightness is coded at this share of its range, so that colour gets a finer step than brightness: at an
/// equal step small coloured things come out grey in places.
pub const LUMA: f32 = 0.5;
const FULL: f32 = 1023.0;

// ---------------------------------------------------------------- shrinking
/// The source, averaged down to a little over what the largest stage needs: red, green, blue in 0..255.
struct Rough { h: usize, w: usize, high: f64, wide: f64, c: [Vec<f32>; 3] }
fn rough(rgb: &[u8], h: usize, w: usize, tone: &[f32; 256], need: (usize, usize)) -> Rough {
    let f = (h / (2 * need.0)).min(w / (2 * need.1)).max(1); let (oh, ow) = (h.div_ceil(f), w.div_ceil(f));
    let mut c = [vec![0f32; oh * ow], vec![0f32; oh * ow], vec![0f32; oh * ow]]; let plain = (0..256).all(|i| tone[i] == i as f32);
    for y in 0..oh {
        let (a, b) = (y * f, ((y + 1) * f).min(h)); let mut sum = [vec![0f32; ow], vec![0f32; ow], vec![0f32; ow]];
        for r in a..b { let row = &rgb[3 * w * r..3 * w * (r + 1)];
            for (x, px) in row.chunks(3 * f).enumerate() {
                if plain { let mut s = [0u32; 3]; for p in px.chunks_exact(3) { s[0] += p[0] as u32; s[1] += p[1] as u32; s[2] += p[2] as u32; } for k in 0..3 { sum[k][x] += s[k] as f32; } }
                else { let mut s = [0f32; 3]; for p in px.chunks_exact(3) { for k in 0..3 { s[k] += tone[p[k] as usize]; } } for k in 0..3 { sum[k][x] += s[k]; } } } }
        for x in 0..ow { let n = ((b - a) * (((x + 1) * f).min(w) - x * f)) as f32; for k in 0..3 { c[k][y * ow + x] = sum[k][x] / n; } }
    }
    Rough { h: oh, w: ow, high: h as f64 / f as f64, wide: w as f64 / f as f64, c }
}
/// Shrinking weights from `len` samples (true length `span`) to `out`: (first sample, weights). A cubic (B=0,
/// C=1/2): as sharp as Lanczos on these small pictures, with half its halo.
fn shrink(len: usize, span: f64, out: usize) -> Vec<(usize, Vec<f32>)> {
    let step = span / out as f64; let wide = step.max(1.0); let cubic = |x: f64| if x < 1.0 { (1.5 * x - 2.5) * x * x + 1.0 } else if x < 2.0 { ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0 } else { 0.0 };
    (0..out).map(|i| { let mid = (i as f64 + 0.5) * step; let a = (mid - 2.0 * wide).floor().max(0.0) as usize; let b = ((mid + 2.0 * wide).ceil() as usize).clamp(a + 1, len);
        let w: Vec<f64> = (a..b).map(|j| cubic(((j as f64 + 0.5 - mid) / wide).abs())).collect(); let n: f64 = w.iter().sum();
        (a, w.iter().map(|x| (x / n) as f32).collect()) }).collect()
}
fn resize(a: &[f32], w: usize, down: &[(usize, Vec<f32>)], across: &[(usize, Vec<f32>)], out: &mut [f32]) {
    let mut row = vec![0f32; w];
    for ((from, ws), o) in down.iter().zip(out.chunks_exact_mut(across.len())) {
        row.fill(0.0); for (k, &q) in ws.iter().enumerate() { for (r, x) in row.iter_mut().zip(&a[(from + k) * w..(from + k + 1) * w]) { *r += q * x; } }
        for ((from, ws), o) in across.iter().zip(o) { *o = ws.iter().zip(&row[*from..]).map(|(q, x)| q * x).sum(); } }
}
/// The three stage pictures of a plan (or fewer), in 10 bit YCbCr (BT.601, full range).
pub struct Source { rough: Rough, sizes: Vec<((usize, usize), Planes)> }
impl Source {
    pub fn new(rgb: &[u8], h: usize, w: usize, brightness: f32, gamma: f32, aspect: usize) -> Source {
        let mut tone = [0f32; 256]; for (i, t) in tone.iter_mut().enumerate() { let mut x = (i as f32 * brightness).clamp(0.0, 255.0); if gamma != 1.0 { x = (x / 255.0).powf(1.0 / gamma) * 255.0; } *t = x; }
        let mut r = rough(rgb, h, w, &tone, size(aspect, 0, STAGES - 1));
        for i in 0..r.h * r.w { let (a, b, c) = (r.c[0][i], r.c[1][i], r.c[2][i]); r.c[0][i] = 0.299 * a + 0.587 * b + 0.114 * c; r.c[1][i] = 128.0 - 0.168736 * a - 0.331264 * b + 0.5 * c; r.c[2][i] = 128.0 + 0.5 * a - 0.418688 * b - 0.081312 * c; }
        Source { rough: r, sizes: vec![] }
    }
    pub fn at(&mut self, s: (usize, usize)) -> Planes {
        if let Some(x) = self.sizes.iter().find(|x| x.0 == s) { return x.1.clone(); }
        let r = &self.rough; let mut o = Planes::new(s.0, s.1); let mut t = vec![0f32; s.0 * s.1];
        for p in 0..3 { let (h, w) = o.shape(p); let t = &mut t[..h * w];
            resize(&r.c[p], r.w, &shrink(r.h, r.high, h), &shrink(r.w, r.wide, w), t); let k = FULL / 255.0 * if p == 0 { LUMA } else { 1.0 };
            for (o, x) in o.plane_mut(p).iter_mut().zip(t.iter()) { *o = (x * k + 0.5).clamp(0.0, FULL) as u16; } }
        self.sizes.push((s, o.clone())); o
    }
}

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

// ---------------------------------------------------------------- one stage
struct Stage { encoder: Encoder, size: (usize, usize), room: usize, step: i32, busy: f32 }
/// How much there is to send: the small steps between neighbours in what is still missing.
fn busy(a: &Planes, b: Option<&Planes>) -> f32 {
    let (h, w) = (a.h, a.w); let x = a.plane(0); let d: Vec<f32> = match b { Some(b) => x.iter().zip(b.plane(0)).map(|(p, q)| *p as f32 - *q as f32).collect(), None => x.iter().map(|&p| p as f32).collect() };
    let mut s = 0f64; for y in 0..h - 1 { let (r, n) = (&d[y * w..(y + 1) * w], &d[(y + 1) * w..(y + 2) * w]); let mut t = 0f32; for i in 0..w - 1 { t += (r[i] - r[i + 1]).abs() + (r[i] - n[i]).abs(); } s += t as f64; }
    (s / ((h - 1) * (w - 1)) as f64) as f32 + 0.01
}
impl Stage {
    fn open(aspect: usize, plan: usize, stage: usize) -> Result<Stage, String> {
        let s = size(aspect, plan, stage); let role = match stage { 0 => Role::First, 1 => Role::Later { careful: true }, _ => Role::Later { careful: false } };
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

// ---------------------------------------------------------------- a whole picture
struct Plan { stages: Vec<Stage>, decoder: PlanDecoder }
struct PlanDecoder { aspect: usize, plan: usize, stages: [Option<Decoder>; STAGES] }
impl PlanDecoder {
    fn new(aspect: usize, plan: usize) -> PlanDecoder { PlanDecoder { aspect, plan, stages: [None, None, None] } }
    fn stage(&mut self, i: usize, f: &[u8], before: Option<&Planes>) -> Option<Planes> {
        let s = size(self.aspect, self.plan, i);
        if self.stages[i].is_none() { let k = openings(self.aspect, self.plan, i)?; self.stages[i] = Decoder::open(s.0, s.1, k.0, k.1); }
        let from = before.map(|b| enlarged(b, s)); let r = self.stages[i].as_mut()?.frame(f, from.as_ref()); if r.is_none() { self.stages[i] = None; } r
    }
}
#[derive(Default, Clone)]
pub struct Compressed { pub plan: usize, pub stages: [Vec<u8>; STAGES], pub tries: u32 }
pub struct Compressor { aspect: usize, plans: [Option<Plan>; PLANS.len()], now: usize, fine: u32 }
impl Compressor {
    pub fn new(aspect: usize) -> Compressor { Compressor { aspect, plans: std::array::from_fn(|_| None), now: 0, fine: 0 } }
    /// Open everything now, so that the first pictures are not late.
    pub fn open(&mut self) -> Result<(), String> { for k in 0..PLANS.len() { self.plan(k)?; } Ok(()) }
    fn plan(&mut self, k: usize) -> Result<&mut Plan, String> {
        if self.plans[k].is_none() { let stages = (0..STAGES).map(|i| Stage::open(self.aspect, k, i)).collect::<Result<_, _>>()?; self.plans[k] = Some(Plan { stages, decoder: PlanDecoder::new(self.aspect, k) }); }
        Ok(self.plans[k].as_mut().unwrap())
    }
    pub fn picture(&mut self, src: &mut Source, start: Instant, budget: f32) -> Result<Compressed, String> {
        let mut o = Compressed::default(); let late = |part: f32| move || start.elapsed().as_secs_f32() * 1e3 > budget * part;
        const LAST: usize = PLANS.len() - 1; let mut first = None; let mut k = self.now; let up = self.fine >= RETRY && k > 0; if up { k -= 1; self.fine = 0; }
        let mut a;
        loop {
            let s = &mut self.plan(k)?.stages[0]; a = src.at(s.size); let r = s.fit(&a, None, &late(0.5), &mut o.tries); let hurry = late(0.4)();
            match r {
                Some((q, f)) if q < TOO_COARSE || k == LAST || hurry => { self.fine = if q < FINE { self.fine + 1 } else { 0 }; first = Some(f); if !(hurry && q >= TOO_COARSE) { self.now = k; } else { self.now = (k + 1).min(LAST); } break; }
                None if k == LAST => { self.now = k; break; }
                _ => k += 1,
            }
        }
        o.plan = k;
        if first.is_none() {
            let s = &mut self.plan(k)?.stages[0];
            // Noise can be too much even so: then send it blurred, for this stage must always arrive.
            for k in [2usize, 4, 8] { if first.is_some() { break; } let mut b = Planes::new(a.h, a.w);
                for p in 0..3 { let (h, w) = a.shape(p); let (sh, sw) = ((h / k).max(1), (w / k).max(1)); let mut t = vec![0u16; sh * sw];
                    for y in 0..sh { for x in 0..sw { let mut n = 0u32; for j in 0..k { for i in 0..k { n += a.plane(p)[(y * k + j).min(h - 1) * w + (x * k + i).min(w - 1)] as u32; } } t[y * sw + x] = (n / (k * k) as u32) as u16; } }
                    enlarge(&t, sh, sw, h, w, b.plane_mut(p)); }
                a = b; first = s.fit(&a, None, &late(0.6), &mut o.tries).map(|x| x.1); }
        }
        o.stages[0] = first.ok_or("the picture did not fit")?; let k = o.plan; let plan = self.plan(k)?;
        let mut before = plan.decoder.stage(0, &o.stages[0], None).ok_or("a stage did not decode")?;
        for i in 1..STAGES {
            let part = [0.0, 0.8, 1.0][i]; if late(part)() { break; }
            let s = plan.stages[i].size; let from = enlarged(&before, s); let a = src.at(s);
            let Some((_, f)) = plan.stages[i].fit(&a, Some(&from), &late(part), &mut o.tries) else { break };
            if i + 1 < STAGES { before = plan.decoder.stage(i, &f, Some(&before)).ok_or("a stage did not decode")?; } o.stages[i] = f;
        }
        Ok(o)
    }
}
/// Received stages back to a picture: as far as they go.
#[derive(Default)]
pub struct Restorer { open: Vec<PlanDecoder> }
impl Restorer {
    pub fn picture(&mut self, aspect: usize, plan: usize, stages: &[&[u8]]) -> Option<(usize, Planes)> {
        let k = self.open.iter().position(|d| d.aspect == aspect && d.plan == plan).unwrap_or_else(|| { if self.open.len() >= 4 { self.open.remove(0); } self.open.push(PlanDecoder::new(aspect, plan)); self.open.len() - 1 });
        let mut o: Option<(usize, Planes)> = None;
        for (i, f) in stages.iter().enumerate() { match self.open[k].stage(i, f, o.as_ref().map(|x| &x.1)) { Some(p) => o = Some((i + 1, p)), None => break } }
        o
    }
}
