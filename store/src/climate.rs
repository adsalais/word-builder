//! Warmth by latitude, for the generator that finds the biomes and for the game that makes the
//! weather over them: both must agree on where it freezes. A compressed planet with the equator
//! near the southern edge. Artistic presets, not a climate model. Degrees, Celsius, metres.

/// Latitudes of the southern and northern edges of the map. The rainforests grow
/// on both sides of the equator.
pub const LATITUDES: (f64, f64) = (-7.0, 72.8);
pub const LAPSE: f64 = 0.0065;
/// Peaks here stand about half as high as real ones. Air in the tropics cools
/// faster above HIGH, so that their summits can keep snow, as Kilimanjaro did.
pub const HIGH: f64 = 1500.0;
const TROPICAL_LAPSE: f64 = 0.014;
/// Degrees that the middle latitudes gain over an even scale.
const TEMPERATE: f64 = 4.0;

pub fn bump(lat: f64, centre: f64, width: f64) -> f64 {
    (-((lat - centre) / width).powi(2)).exp()
}

/// Latitude at a share of the way from the southern edge to the northern one, before the
/// generator bends it: under 0 south of the equator.
pub fn latitude(share: f64) -> f64 {
    let (south, north) = LATITUDES;
    let flat = south + (north - south) * share.clamp(0.0, 1.0);
    // Temperate lands begin further south than on an even scale. The equator
    // and the ice cap stay in place.
    flat + TEMPERATE * bump(flat, 38.0, 14.0)
}

/// Annual mean at sea level. `cold` is 1 at the peak of a glaciation.
pub fn sea_level(lat: f64, cold: f64) -> f64 {
    27.0 - 0.0058 * lat * lat - cold * (3.0 + 7.0 * (lat / 60.0).clamp(0.0, 1.0))
}

/// How much faster than `LAPSE` the air cools above `HIGH`, in degrees for each metre.
pub fn cools_faster(lat: f64) -> f64 {
    TROPICAL_LAPSE * ((44.0 - lat) / 14.0).clamp(0.0, 1.0)
}

/// Extra cooling of tropical heights, on top of the ordinary lapse rate.
pub fn relief_cooling(z: f64, lat: f64) -> f64 {
    cools_faster(lat) * (z - HIGH).max(0.0)
}

pub fn at_ground(sea: f64, z: f64, lat: f64) -> f64 {
    sea - LAPSE * z.max(0.0) - relief_cooling(z, lat)
}

/// Half the difference between the summer and winter means.
pub fn swing(lat: f64) -> f64 {
    1.0 + 0.15 * lat
}
