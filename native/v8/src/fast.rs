//! e^x and ln x for eight numbers at once, good to a few parts in ten million.
pub const W: usize = 8;
pub type Eight = [f32; W];
/// e^x, for x up to 0. Under -80 it stays at e^-80.
#[inline(always)]
pub fn exp(x: &Eight) -> Eight {
    const ROUND: f32 = 12_582_912.0; let mut o = [0f32; W];
    for j in 0..W { let x = x[j].max(-80.0) * std::f32::consts::LOG2_E; let t = x + ROUND; let f = x - (t - ROUND);
        let p = 1.0 + f * (0.693_147_2 + f * (0.240_226_5 + f * (0.055_504_11 + f * (0.009_618_129 + f * (0.001_333_355_8 + f * 0.000_154_035_3)))));
        o[j] = f32::from_bits(t.to_bits().wrapping_sub(ROUND.to_bits()).wrapping_add(127) << 23) * p; } o
}
/// ln x, for x above 0.
#[inline(always)]
pub fn ln(x: &Eight) -> Eight {
    let mut o = [0f32; W];
    for j in 0..W { let b = x[j].to_bits().wrapping_sub(0x3f35_04f3); let e = (b as i32 >> 23) as f32; let m = f32::from_bits((b & 0x007f_ffff).wrapping_add(0x3f35_04f3)); let s = (m - 1.0) / (m + 1.0); let q = s * s;
        o[j] = e * std::f32::consts::LN_2 + 2.0 * s * (1.0 + q * (1.0 / 3.0 + q * (0.2 + q * (1.0 / 7.0 + q * (1.0 / 9.0))))); } o
}
#[inline(always)]
pub fn sum(x: &Eight) -> f32 { (x[0] + x[4] + (x[2] + x[6])) + (x[1] + x[5] + (x[3] + x[7])) }
#[inline(always)]
pub fn eight(x: &[f32], from: usize) -> &Eight { x[from..from + W].try_into().unwrap() }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn as_good_as_the_library() {
        for i in 0..2000 { let x = -(i as f32) * 0.0397; let e = exp(&[x; W])[3]; assert!((e / x.exp() - 1.0).abs() < 1e-5, "{x} {e}"); }
        for i in 1..3000 { let x = (i as f32 * 0.0191 - 27.0).exp(); let l = ln(&[x; W])[5]; assert!((l - x.ln()).abs() < 3e-6 * (1.0 + x.ln().abs()), "{x} {l}"); }
    }
}
