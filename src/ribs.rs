//! Ribs and gullies that run straight down steep faces, as rockfalls and avalanches
//! leave them. They only depend on the place and on the way the ground falls there, so
//! regions that never see each other draw the same.

use std::f64::consts::PI;

/// Slope where they begin, and where they are whole.
const FROM: f64 = 0.38;
const WHOLE: f64 = 0.75;
/// Height of a rib above its gullies, for its width and the slope.
const HIGH: f64 = 0.3;

/// Two numbers from 0 to 1 for a cell of a lattice.
pub(crate) fn luck(seed: u64, i: i64, j: i64) -> (f64, f64) {
    let mut v = seed ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    v ^= (j as u64)
        .wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        .rotate_left(31);
    v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    v ^= v >> 31;
    let part = |v: u64| (v & 0xFFFF_FFFF) as f64 / 4294967296.0;
    (part(v), part(v >> 32))
}

/// What ribs `wide` metres apart add to the ground at a place in metres, where it rises
/// by `east` and `north` for each metre. `slope` is that of the steeper sides around: on
/// a crest it is not zero, so that gullies cut notches into it. The mean is about 0.
pub fn at(seed: u64, wide: f64, (x, y): (f64, f64), [east, north, slope]: [f64; 3]) -> f64 {
    let part = crate::grid::ramp((slope - FROM) / (WHOLE - FROM));
    if part <= 0.0 {
        return 0.0;
    }
    // Waves across the slope, each around a point of its own. Where they do not agree,
    // ribs join.
    let way = east.hypot(north).max(1e-9);
    let (u, v) = (-north / way, east / way);
    let (i, j) = ((x / wide).floor(), (y / wide).floor());
    let (mut along, mut across, mut all, mut deep) = (0.0, 0.0, 0.0, 0.0);
    for (a, b) in (-1..=1).flat_map(|a| (-1..=1).map(move |b| (a, b))) {
        let (i, j) = (i as i64 + a, j as i64 + b);
        let (s, t) = luck(seed, i, j);
        let (dx, dy) = (x / wide - i as f64 - s, y / wide - j as f64 - t);
        let near = (1.0 - (dx * dx + dy * dy)).max(0.0).powi(2);
        // The same on both sides of a crest, where the way down turns around.
        let phase = 2.0 * PI * (dx * u + dy * v);
        along += near * phase.cos();
        across += near * phase.sin();
        all += near;
        // Some cut deep and some hardly: all alike, they looked like a curtain.
        let own = luck(seed ^ 0xDEE9, i, j).0;
        deep += near * (0.25 + 2.2 * own * own);
    }
    let agree = along.hypot(across);
    if agree < 1e-9 {
        return 0.0;
    }
    // Sharp above, round below.
    let turn = ((1.0 - along / agree) / 2.0).max(0.0).sqrt();
    let sure = (2.0 * agree / all).min(1.0);
    HIGH * wide * slope.min(1.0) * part * sure * (deep / all) * (2.0 / PI - turn)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// They follow the slope: along it the ground changes far less than across.
    #[test]
    fn ribs_run_down_the_slope() {
        let fall = [0.8, 0.0, 0.8];
        let (mut along, mut across, mut sum) = (0.0, 0.0, 0.0);
        for k in 0..4000 {
            let (x, y) = (37.0 * (k % 80) as f64, 53.0 * (k / 80) as f64);
            let here = at(5, 400.0, (x, y), fall);
            along += (at(5, 400.0, (x + 40.0, y), fall) - here).abs();
            across += (at(5, 400.0, (x, y + 40.0), fall) - here).abs();
            sum += here;
        }
        assert!(across > 2.0 * along, "{across} across, {along} along");
        assert!((sum / 4000.0).abs() < 12.0, "mean {}", sum / 4000.0);
        assert_eq!(at(5, 400.0, (10.0, 20.0), [0.2, 0.2, 0.3]), 0.0);
    }
}
