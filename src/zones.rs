//! Climate by latitude: warmth, rain belts and winds. A compressed planet with
//! the equator near the southern edge. Artistic presets, not a climate model.
//! Degrees, Celsius, metres of water per year.

use crate::grid::Grid;

/// Latitudes of the southern and northern edges of the map. The rainforests grow
/// on both sides of the equator.
pub const LATITUDES: (f64, f64) = (-7.0, 72.8);
/// Land north of this stays under ice, about the last 80 km.
pub const CAP: f64 = 67.5;
pub const LAPSE: f64 = 0.0065;
/// Peaks here stand about half as high as real ones. Air in the tropics cools
/// faster above HIGH, so that their summits can keep snow, as Kilimanjaro did.
const HIGH: f64 = 1500.0;
const TROPICAL_LAPSE: f64 = 0.014;
/// Degrees by which the rain belts follow the sun.
pub const SHIFT: f64 = 8.0;
/// Rain over evaporation below which a land is a desert.
pub const DESERT: f64 = 0.24;

/// Degrees that the middle latitudes gain over an even scale.
const TEMPERATE: f64 = 4.0;

/// Latitude of each cell, positive on both sides of the equator. Bent, so that
/// biomes do not end on ruled lines.
pub fn latitude(seed: u64, grid: &Grid) -> Vec<f64> {
    let (south, north) = LATITUDES;
    let side = (grid.rows - 2 * grid.pad) as f64 * grid.h;
    let (broad, fine) = (
        grid.noise(seed, 150, 210000.0),
        grid.noise(seed, 151, 65000.0),
    );
    grid.each(|i, j| {
        let c = i * grid.cols + j;
        let flat = south + (north - south) * (grid.y(i) / side).clamp(0.0, 1.0);
        // Temperate lands begin further south than on an even scale. The equator
        // and the ice cap stay in place.
        let flat = flat + TEMPERATE * bump(flat, 38.0, 14.0);
        (flat + 4.5 * broad[c] + 1.8 * fine[c]).abs()
    })
}

/// Annual mean at sea level. `cold` is 1 at the peak of a glaciation.
pub fn sea_level(lat: f64, cold: f64) -> f64 {
    27.0 - 0.0058 * lat * lat - cold * (3.0 + 7.0 * (lat / 60.0).clamp(0.0, 1.0))
}

/// Extra cooling of tropical heights, on top of the ordinary lapse rate.
pub fn relief_cooling(z: f64, lat: f64) -> f64 {
    TROPICAL_LAPSE * ((44.0 - lat) / 14.0).clamp(0.0, 1.0) * (z - HIGH).max(0.0)
}

pub fn at_ground(sea: f64, z: f64, lat: f64) -> f64 {
    sea - LAPSE * z.max(0.0) - relief_cooling(z, lat)
}

/// Half the difference between the summer and winter means.
pub fn swing(lat: f64) -> f64 {
    1.0 + 0.15 * lat
}

/// Mean warmth that the land gains far from open water, which has the influence
/// `calm` from 0 to 1. Lost instead towards the poles.
pub fn inland_warmth(lat: f64, calm: f64) -> f64 {
    let warm = 3.5 * ((42.0 - lat) / 14.0).clamp(-0.5, 1.0);
    warm * (lat / 25.0).clamp(0.2, 1.0) * (1.0 - calm)
}

/// What the influence of open water makes of `swing`.
pub fn steadied(calm: f64) -> f64 {
    1.3 - 0.45 * calm
}

pub fn bump(lat: f64, centre: f64, width: f64) -> f64 {
    (-((lat - centre) / width).powi(2)).exp()
}

/// Readiness of the air to rain. Rising at the equator, sinking near 25.
pub fn belts(lat: f64) -> f64 {
    (0.75 + 2.1 * bump(lat, 0.0, 11.0) - 0.92 * bump(lat, 26.0, 10.0)
        + 0.45 * bump(lat, 52.0, 13.0))
    .max(0.04)
}

/// Shares of air moving east, north, west and south.
pub fn winds(lat: f64) -> [f64; 4] {
    const SIDE: f64 = 0.16;
    // Trade winds blow west, mid-latitude winds blow east.
    let west = 1.0 / (1.0 + ((lat - 29.0) / 3.5).exp());
    let main = 1.0 - 4.0 * SIDE;
    [SIDE + main * (1.0 - west), SIDE, SIDE + main * west, SIDE]
}

/// What the air could take in a year, and what plants and soil do lose. The
/// loss is near total where the air is hot and dry.
pub fn evaporation(rain: f64, temp: f64) -> (f64, f64) {
    let potential = 0.055 * (temp + 5.0).max(0.0);
    (potential, -rain * (-potential / rain.max(1e-6)).exp_m1())
}

/// Whether a hot desert lies there outside of a glaciation.
pub fn hot_desert(z: f64, rain: f64, lat: f64) -> bool {
    let temp = at_ground(sea_level(lat, 0.0), z, lat);
    temp > 17.0 && rain < DESERT * evaporation(rain, temp).0.max(0.05)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn climate_follows_latitude() {
        assert!(sea_level(0.0, 0.0) > 25.0 && sea_level(72.0, 0.0) < -2.0);
        assert!(sea_level(50.0, 1.0) < sea_level(50.0, 0.0) - 8.0);
        assert!(belts(0.0) > 2.5 && belts(26.0) < 0.3 && belts(52.0) > 1.0);
        assert!(winds(10.0)[2] > 0.4 && winds(50.0)[0] > 0.4);
        assert!((winds(29.0).iter().sum::<f64>() - 1.0).abs() < 1e-12);
        // A tropical summit freezes, the same height further north is no colder
        // than its latitude and altitude make it.
        assert!(at_ground(27.0, 2900.0, 5.0) < 0.0);
        assert_eq!(relief_cooling(2900.0, 50.0), 0.0);
    }
}
