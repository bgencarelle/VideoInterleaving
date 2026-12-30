//! The picture, in three parts that all belong to the same packet: a small AV1 picture (the base), the numbers of the
//! map on top of it (detail.rs), and one more AV1 picture that starts from the two and holds the finest detail.
use crate::av1::{Decoder, Encoder, Planes, Role};
use crate::detail::{self, Map, Touches};
use crate::format::{openings, size, AIM, BASE, FINEST, KINDS, MAP, PLANS, SIZES};
use crate::picture::{colour, Source};

/// A smaller plan is only for a picture whose base does not fit at all, like noise: hard pictures are mostly sharp ones,
/// and lose more by being small than by being coarse. The larger one is tried again after so many packets.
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
pub fn enlarged(a: &Planes, s: (usize, usize), cut: usize) -> Planes {
    let mut o = Planes::new(s.0, s.1, cut); for p in 0..3 { let ((h, w), (hh, ww)) = (a.shape(p), o.shape(p)); enlarge(a.plane(p), h, w, hh, ww, o.plane_mut(p)); }
    let k = colour(cut) / colour(a.cut); if k != 1.0 { let n = o.h * o.w; for x in &mut o.data[n..] { *x = ((*x as f32 - 511.5) * k + 512.0) as u16; } } o
}

/// The same picture with colour at full size.
pub fn whole(a: &Planes) -> Planes { if a.cut == 1 { a.clone() } else { enlarged(a, (a.h, a.w), 1) } }

pub fn role(kind: usize) -> Role { if kind == BASE { Role::First } else { Role::Later } }
struct Stage { encoder: Encoder, size: (usize, usize), sizes: &'static [usize], aim: usize }
/// The rounding step of AV1 at every quality step, for 10 bits (AC, as in the AV1 standard).
const ROUNDING: [f32; 64] = [0.5, 2.0, 3.375, 5.0, 6.875, 8.875, 11.0, 13.125, 15.25, 17.5, 19.75, 22.125, 24.375, 26.625, 28.875, 31.125, 33.375, 35.5, 37.75, 39.875, 42.125, 44.25, 46.375, 48.5, 51.125, 55.125, 59.25, 63.25, 67.375, 71.375, 75.5, 81.5, 87.5, 93.625, 99.625, 107.125, 115.25, 123.25, 132.25, 142.25, 152.25, 164.25, 176.375, 189.875, 203.875, 219.875, 236.875, 254.875, 274.875, 296.375, 319.375, 344.375, 371.375, 400.375, 431.875, 466.375, 503.5, 543.5, 586.5, 633.5, 684.5, 739.5, 814.0, 914.0];
/// Foretells how many bytes a picture takes at a quality step, so that most pictures are coded once. What is to be sent
/// as numbers (squares of 8 x 8, a cosine transform): the bytes go by how many of them the rounding leaves. Learned from
/// 490 frames of films, 97 of an animation and 30 of test pictures; off by 5% for films, up to 10% for animation. (A quick pass
/// of the coder itself foretells it no better.)
struct Foretold { numbers: Vec<f32>, later: bool }
impl Foretold {
    fn new(a: &Planes, from: Option<&Planes>) -> Foretold {
        let mut numbers = Vec::with_capacity(a.data.len());
        for p in 0..3 { let (h, w) = a.shape(p); let (x, b) = (a.plane(p), from.map(|f| f.plane(p)));
            for y in (0..h / 8 * 8).step_by(8) { for c in (0..w / 8 * 8).step_by(8) { let mut s = [0f32; 64];
                for i in 0..8 { let k = (y + i) * w + c; let x = &x[k..k + 8]; let o = &mut s[8 * i..8 * i + 8]; match b { Some(b) => { let b = &b[k..k + 8]; for j in 0..8 { o[j] = x[j] as f32 - b[j] as f32; } } None => for j in 0..8 { o[j] = x[j] as f32 - 512.0; } } }
                numbers.extend(detail::forward(&s).map(f32::abs)); } } }
        Foretold { numbers, later: from.is_some() }
    }
    /// ln of the bytes at step q
    fn bytes(&self, q: i32) -> f32 {
        let g = 1.0 / ROUNDING[q as usize]; let (mut few, mut many, mut sum) = ([0f32; 8], [0f32; 8], [0f32; 8]); let (x, y) = if self.later { (0.35, 1.0) } else { (0.6, 9e9) };
        for v in self.numbers.chunks_exact(8) { for j in 0..8 { let z = v[j] * g; few[j] += if z > x { 1.0 } else { 0.0 }; many[j] += if z > y { 1.0 } else { 0.0 }; sum[j] += z.min(1.0); } }
        let ln = |x: [f32; 8]| (x.iter().sum::<f32>() + 1.0).ln();
        if self.later { 0.7648 * ln(few) + 0.2829 * ln(many) - 1.2442 } else { 0.3439 * ln(few) + 0.7216 * ln(sum) - 0.3298 * (self.numbers.len() as f32).ln() + 1.4529 }
    }
    /// The finest step between `lo` and `hi` that takes no more than `goal` (ln); `hi` if there is none.
    fn step(&self, goal: f32, mut lo: i32, mut hi: i32) -> i32 { while lo < hi { let m = (lo + hi) / 2; if self.bytes(m) <= goal { hi = m; } else { lo = m + 1; } } lo }
}
/// Finer than this step nothing is seen: an empty picture stays small, and that is no waste.
const FINE: i32 = 5;
impl Stage {
    fn open(aspect: usize, plan: usize, kind: usize) -> Result<Stage, String> {
        let s = size(aspect, plan, kind); let role = role(kind);
        let encoder = Encoder::open(s.0, s.1, role).ok_or("libaom would not open")?;
        let known = openings(aspect, plan, kind).ok_or("tables.bin is incomplete")?;
        if encoder.seq != known.0 { return Err("this libaom version writes a different AV1 header than V8 expects; run native/v8/make_tables.py --check".into()); }
        Ok(Stage { encoder, size: s, sizes: &SIZES[kind], aim: AIM[kind] })
    }
    /// Compressed once, at the quality foretold to give the bytes to aim at; the error correction takes what comes out
    /// (SIZES). Again only when that is beyond the largest size, or a waste of the smallest. `late`: time is up.
    fn fit(&mut self, a: &Planes, from: Option<&Planes>, late: &dyn Fn() -> bool, tries: &mut u32) -> Option<(i32, Vec<u8>)> {
        let told = Foretold::new(a, from); let goal = (self.aim as f32).ln(); let (few, most) = (self.sizes[0] * 9 / 10, self.sizes[self.sizes.len() - 1]);
        // `off`: by how much this picture took more than foretold.
        let mut off = 0.0; let (mut lo, mut hi) = (1, 63); let mut best: Option<(i32, Vec<u8>)> = None; let mut q = told.step(goal - off, FINE, 63);
        for t in 0..9 {
            let r = self.encoder.frame(a, q, from)?; *tries += 1; let n = r.len(); off = (n as f32).ln() - told.bytes(q);
            // the receiver drops the zeros that fill up the stage, so a frame may not end in one
            let fits = n <= most && r.last() != Some(&0); if fits { hi = q - 1; if best.as_ref().map_or(true, |b| n > b.1.len()) { best = Some((q, r)); } if n >= few || q <= FINE { break; } } else { lo = q + 1; }
            if lo > hi || (best.is_some() || from.is_some()) && (t >= 2 || late()) { break; }
            q = told.step(goal - off, lo.max(FINE.min(hi)), hi);
        }
        best
    }
}
/// The parts of one picture, ready for a packet: the base, the step of every value (detail.rs), and the finest detail
/// (empty when there was no time for it).
pub struct Compressed { pub plan: usize, pub base: Vec<u8>, pub steps: Vec<u8>, pub finest: Vec<u8>, pub touches: Vec<f32>, pub tries: u32,
    /// what a receiver makes of it when everything arrives (kept only when asked for)
    pub shown: Option<Planes> }
#[derive(Default)]
struct Plan { stages: [Option<Stage>; KINDS], decoders: Decoders }
pub struct Compressor { aspect: usize, plans: [Plan; PLANS.len()], now: usize, fine: u32, pub keep: bool }
impl Compressor {
    pub fn new(aspect: usize) -> Compressor { Compressor { aspect, plans: Default::default(), now: 0, fine: 0, keep: false } }
    /// Open everything now, so that the first pictures are not late.
    pub fn open(&mut self) -> Result<(), String> { for k in 0..PLANS.len() { for i in 0..KINDS { self.stage(k, i)?; } } Ok(()) }
    fn stage(&mut self, k: usize, i: usize) -> Result<&mut Stage, String> { let s = &mut self.plans[k].stages[i]; if s.is_none() { *s = Some(Stage::open(self.aspect, k, i)?); } Ok(s.as_mut().unwrap()) }
    /// The base, the plan it asked for, and the ideal picture (picture.rs) of that plan, which all parts are to come near to. `late(x)`: is this share of the time gone?
    fn base(&mut self, src: &Source, late: &dyn Fn(f32) -> bool, tries: &mut u32) -> Result<(usize, Vec<u8>, Source), String> {
        const LAST: usize = PLANS.len() - 1; let mut k = self.now; if self.fine >= RETRY && k > 0 { k -= 1; self.fine = 0; }
        let aspect = self.aspect;
        let ideal = loop {
            let ideal = src.ideal(size(aspect, k, FINEST)); let s = self.stage(k, BASE)?; let a = ideal.planes(s.size, 2); let r = s.fit(&a, None, &|| late(0.4), tries);
            match r {
                Some((_, f)) => { self.fine += 1; self.now = k; return Ok((k, f, ideal)); }
                None if k == LAST => { self.now = k; break ideal; }
                None => { self.fine = 0; k += 1; }
            }
        };
        // Noise can be too much even so: then this part, which must always arrive, is sent blurred.
        for part in [2, 4, 8] { let s = self.stage(k, BASE)?; let a = enlarged(&ideal.planes((s.size.0 / part / 2 * 2, s.size.1 / part / 2 * 2), 2), s.size, 2); if let Some((_, f)) = s.fit(&a, None, &|| late(0.5), tries) { return Ok((k, f, ideal)); } }
        Err("the picture did not fit".into())
    }
    pub fn picture(&mut self, src: &Source, late: &dyn Fn(f32) -> bool) -> Result<Compressed, String> {
        let mut tries = 0; let keep = self.keep; let (plan, base, ideal) = self.base(src, late, &mut tries)?;
        let small = self.plans[plan].decoders.picture(self.aspect, plan, BASE, &base, None).ok_or("the base did not decode")?;
        let s = size(self.aspect, plan, MAP); let big = enlarged(&small, s, 2); let map = Map::new(&big, plan); let steps = detail::steps(&map, &ideal.planes(s, 2), &big); let mut o = Compressed { plan, base, steps, finest: vec![], touches: vec![], tries, shown: None };
        let hurry = late(0.7); if hurry && !keep { return Ok(o); }
        let known: Vec<_> = o.steps.iter().map(|&m| detail::sure(m)).collect(); let shown = detail::picture(&map, &big, &known).0; if hurry { o.shown = Some(shown); return Ok(o); } let s = self.stage(plan, FINEST)?; let from = enlarged(&shown, s.size, 1);
        let full = ideal.planes(s.size, 1);
        if let Some((_, f)) = s.fit(&full, Some(&from), &|| late(1.0), &mut o.tries) { if let Some(done) = self.plans[plan].decoders.picture(self.aspect, plan, FINEST, &f, Some(&shown)) {
            let t = Touches::new(&done, plan); o.touches = t.take(&full, &done); if keep { let mut done = done; t.put(&mut done, &o.touches); o.shown = Some(done); } } o.finest = f; } if keep && o.shown.is_none() { o.shown = Some(shown); } Ok(o)
    }
    /// For learn_detail.py: the squares of the numbers a picture of this plan would have to send.
    pub fn count(&mut self, src: &Source, plan: usize, sums: &mut [f64], n: &mut [f64]) -> Option<()> {
        let src = &src.ideal(size(self.aspect, plan, FINEST));
        let s = self.stage(plan, BASE).ok()?; let (_, f) = s.fit(&src.planes(s.size, 2), None, &|| false, &mut 0)?; let small = self.plans[plan].decoders.picture(self.aspect, plan, BASE, &f, None)?;
        let s = size(self.aspect, plan, MAP); detail::count(&src.planes(s, 2), &enlarged(&small, s, 2), sums, n); Some(())
    }
    /// The same for the last touches: what a whole picture still lacks.
    pub fn count_touches(&mut self, src: &Source, plan: usize, sums: &mut [f64], n: &mut [f64]) -> Option<()> {
        let src = &src.ideal(size(self.aspect, plan, FINEST));
        let s = self.stage(plan, BASE).ok()?; let (_, f) = s.fit(&src.planes(s.size, 2), None, &|| false, &mut 0)?; let small = self.plans[plan].decoders.picture(self.aspect, plan, BASE, &f, None)?;
        let s = size(self.aspect, plan, MAP); let big = enlarged(&small, s, 2); let map = Map::new(&big, plan); let known: Vec<_> = detail::steps(&map, &src.planes(s, 2), &big).iter().map(|&m| detail::sure(m)).collect(); let shown = detail::picture(&map, &big, &known).0;
        let s = self.stage(plan, FINEST).ok()?; let full = src.planes(s.size, 1); let from = enlarged(&shown, s.size, 1); let (_, f) = s.fit(&full, Some(&from), &|| false, &mut 0)?; let done = self.plans[plan].decoders.picture(self.aspect, plan, FINEST, &f, Some(&shown))?; detail::count_touches(&full, &done, sums, n); Some(())
    }
}
/// One decoder for every kind of AV1 picture of a plan, opened when needed.
#[derive(Default)]
struct Decoders([Option<Decoder>; KINDS]);
impl Decoders {
    fn picture(&mut self, aspect: usize, plan: usize, i: usize, f: &[u8], before: Option<&Planes>) -> Option<Planes> {
        let s = size(aspect, plan, i); let d = &mut self.0[i]; if d.is_none() { let k = openings(aspect, plan, i)?; *d = Decoder::open(s.0, s.1, role(i).cut(), k.0, k.1); }
        let from = before.map(|b| enlarged(b, s, role(i).cut())); let r = d.as_mut()?.frame(f, from.as_ref()); if r.is_none() { *d = None; } r
    }
}
/// What was received, back to a picture.
#[derive(Default)]
pub struct Restorer { open: Vec<((usize, usize), Decoders)> }
impl Restorer {
    /// `known`: of the map's step in every value. `finest`: when it arrived. -> (how much of the map got through, was the finest used, the picture)
    pub fn picture(&mut self, aspect: usize, plan: usize, base: &[u8], known: &[detail::Step], finest: Option<&[u8]>, touches: &[f32]) -> Option<(f32, bool, Planes)> {
        let k = self.open.iter().position(|d| d.0 == (aspect, plan)).unwrap_or_else(|| { if self.open.len() >= 4 { self.open.remove(0); } self.open.push(((aspect, plan), Decoders::default())); self.open.len() - 1 }); let d = &mut self.open[k].1;
        let big = enlarged(&d.picture(aspect, plan, BASE, base, None)?, size(aspect, plan, MAP), 2); let (shown, there) = detail::picture(&Map::new(&big, plan), &big, known);
        if let Some(mut p) = finest.and_then(|f| d.picture(aspect, plan, FINEST, f, Some(&shown))) { Touches::new(&p, plan).put(&mut p, touches); return Some((1.0, true, p)); } Some((there, false, shown))
    }
}
