//! Plants that hold the ground during the simulation. Their cover goes from 0 on
//! bare ground to 1 under a closed forest. At one half it changes nothing: more
//! plants keep slopes round, fewer let the rain cut them into gullies.

use crate::grid::ramp;
use crate::zones;

/// Cover that the climate allows, and what it does to the ground, both from 0 to 1.
/// `rain` in metres a year, `temp` the mean at the ground.
pub fn cover(rain: f64, temp: f64, lat: f64) -> (f64, f64) {
    let potential = zones::evaporation(rain, temp).0.max(0.05);
    let water = ramp((rain / potential - 0.08) / 0.82);
    // Trees need a warm season. Below it only grass and moss grow, and frost holds
    // the bare ground.
    let warm = ramp((temp + zones::swing(lat) - 1.0) / 12.0);
    (water * warm, 0.5 + warm * (water - 0.5))
}

/// What roots leave of the power of a stream of `flow` m3/s. A large river digs
/// under them. Rain falls less often on bare ground, but runs off all at once.
pub fn hold(cover: f64, flow: f64) -> f64 {
    const DEEP: f64 = 4.0;
    let bare = 0.5 - cover;
    let force = if bare > 0.0 { 2.6 } else { 0.8 };
    (force * bare / (1.0 + flow / DEEP)).exp()
}

/// Steepness that roots add to the slopes where soil holds.
pub fn grip(cover: f64) -> f64 {
    0.14 * (cover - 0.5)
}

/// How much faster soil creeps where roots and animals stir it.
pub fn creep(cover: f64) -> f64 {
    0.4 + 1.2 * cover
}

/// How much faster rock rots under wet soil.
pub fn rot(cover: f64) -> f64 {
    0.7 + 0.6 * cover
}

/// How much more mud stays on a plain with plants.
pub fn trap(cover: f64) -> f64 {
    0.75 + 0.5 * cover
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forests_grow_where_it_is_warm_and_wet() {
        assert!(cover(2.2, 26.0, 3.0).0 > 0.95 && cover(0.9, 11.0, 48.0).0 > 0.8);
        assert!(cover(0.1, 26.0, 25.0).0 < 0.05);
        let savanna = cover(0.8, 26.0, 14.0).0;
        assert!((0.2..0.8).contains(&savanna), "{savanna}");
        // Frozen ground is bare, yet no softer than usual.
        let (cover, roots) = cover(0.6, -14.0, 70.0);
        assert!(cover < 0.1 && (roots - 0.5).abs() < 0.1);
    }

    #[test]
    fn half_a_cover_changes_nothing() {
        assert_eq!((hold(0.5, 0.1), grip(0.5), creep(0.5)), (1.0, 0.0, 1.0));
        assert_eq!((rot(0.5), trap(0.5)), (1.0, 1.0));
        assert!(hold(1.0, 0.1) < 0.75 && hold(0.0, 0.1) > 3.0);
        assert!(hold(1.0, 500.0) > 0.98);
    }
}
