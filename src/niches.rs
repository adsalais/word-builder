//! Places that the climate alone does not tell apart, where rarer biomes live: coasts
//! with fog, fresh lava, soft rock that rain cuts into badlands, and lakes without
//! outlet.

use crate::beaches::smooth;
use crate::flood::basins;
use crate::geology::{BASIN, FOLDED, LOWLAND, PLATFORM, SHIELD, VOLCANIC};
use crate::grid::{Grid, each, ramp};
use crate::noise::Noise;
use crate::rivers::Flow;
use crate::zones;

/// What the water of a lake holds.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub enum Water {
    #[default]
    Fresh,
    /// Without outlet, in dry air.
    Salt,
    /// The one salt lake that is a natural wonder.
    Pink,
}

/// What a cell of the simulation offers. From 0 to 1, except the lava.
#[derive(Clone, Copy, Default)]
pub struct Niche {
    /// Fog from the sea. It lies on the western coasts, where cold water rises.
    pub fog: f64,
    /// Rare groves of giant trees in that fog.
    pub grove: f64,
    /// Lava of the last few thousand years, in metres.
    pub lava: f64,
    /// Bare and soft ground, all gullies.
    pub gullies: f64,
    /// Shore of a salt lake.
    pub brine: f64,
    /// Hard rock at the shore, where kelp holds.
    pub rocky: f64,
}

impl Niche {
    pub fn values(&self) -> [f64; 6] {
        [
            self.fog,
            self.grove,
            self.lava,
            self.gullies,
            self.brine,
            self.rocky,
        ]
    }

    pub fn from([fog, grove, lava, gullies, brine, rocky]: [f64; 6]) -> Self {
        Niche {
            fog,
            grove,
            lava,
            gullies,
            brine,
            rocky,
        }
    }
}

/// The country at the end of the simulation.
pub struct Land<'a> {
    pub seed: u64,
    pub grid: &'a Grid,
    pub kind: &'a [u8],
    pub z: &'a [f64],
    pub flow: &'a Flow,
    /// Lakes deep enough to be drawn.
    pub pool: &'a [bool],
    /// Mean at the ground, and rain in metres a year.
    pub temp: &'a [f64],
    pub rain: &'a [f64],
    pub maritime: &'a [f64],
    pub lava: &'a [f64],
    /// Ground of tablelands, dunes and wonders, which has its own relief.
    pub taken: &'a [bool],
}

/// Rain over what the air could take.
pub fn wetness(rain: f64, temp: f64) -> f64 {
    rain / zones::evaporation(rain, temp).0.max(0.05)
}

/// Lakes that lose their water to dry air only. Their salt stays.
pub fn salt_lakes(land: &Land) -> Vec<bool> {
    let mut salt = vec![false; land.z.len()];
    for lake in basins(land.grid, land.pool) {
        let count = lake.len() as f64;
        let mean = |v: &[f64]| lake.iter().map(|&c| v[c]).sum::<f64>() / count;
        let (rain, temp) = (mean(land.rain), mean(land.temp));
        let closed = lake.iter().any(|&c| land.flow.next(c).is_none());
        if closed && temp > 5.0 && wetness(rain, temp) < 0.6 {
            lake.into_iter().for_each(|c| salt[c] = true);
        }
    }
    salt
}

/// How well badlands would suit a dryness: rain must fall, but feed few plants.
fn parched(wet: f64) -> f64 {
    ramp((wet - 0.1) / 0.1) * ramp((0.62 - wet) / 0.16)
}

impl Niche {
    /// The niches of all cells, and the salt lakes.
    pub fn all(land: &Land) -> (Vec<Niche>, Vec<bool>) {
        /// Share of the land under badlands, where soft and dry country allows.
        const BAD: f64 = 0.013;
        let Land {
            seed,
            grid,
            kind,
            z,
            temp,
            rain,
            maritime,
            ..
        } = *land;
        let n = grid.cells();
        let g = |key, width| grid.noise(seed, key, width);
        let sea = &land.flow.routes.sea;
        let is = |v: bool| if v { 1.0 } else { 0.0 };

        let hard = |c: usize| is([SHIELD, VOLCANIC, FOLDED, BASIN].contains(&kind[c]));
        let rocky = smooth(grid, hard, 2000.0, 3000.0);

        // The share of land around grows to the east on a western coast.
        let wide = 16000.0;
        let ashore = smooth(grid, |c| is(!sea[c]), 2000.0, wide);
        let facing = each(n, |c| {
            let step = (4000.0 / grid.h).max(1.0) as isize;
            let (i, j) = (c / grid.cols, c % grid.cols);
            let at = |x| grid.near(i, j, (0, x)).map_or(0.0, |k| ashore[k] as f64);
            // 1 on a straight coast that runs north.
            (at(step) - at(-step)) / (2.0 * step as f64 * grid.h) * 2.5 * wide
        });
        let groves = g(310, 48000.0);
        let frays = g(321, 11000.0);

        let salt = salt_lakes(land);
        let brine = smooth(grid, |c| is(salt[c]), 2000.0, 3500.0);
        let water = smooth(grid, |c| is(land.pool[c]), 2000.0, 3500.0);

        // Badlands take the best places, or a world could go without them.
        let [broad, fine] = [g(311, 42000.0), g(312, 12000.0)];
        let slope = grid.gradient(z);
        let steep = smooth(
            grid,
            |c| slope[c].0.hypot(slope[c].1).min(0.1),
            2000.0,
            5000.0,
        );
        let suits = each(n, |c| {
            if sea[c] || land.pool[c] || land.taken[c] || temp[c] < 6.0 {
                return 0.0;
            }
            let soft = match kind[c] {
                LOWLAND => 1.0,
                PLATFORM => 0.55,
                FOLDED => 0.45,
                BASIN => 0.35,
                _ => 0.0,
            };
            // Water needs a slope to cut into.
            let slope = 0.35 + 0.65 * ramp(steep[c] as f64 / 0.025);
            let luck = (0.65 + 0.6 * broad[c] + 0.3 * fine[c]).max(0.0);
            soft * slope * luck * parched(wetness(rain[c], temp[c]))
        });
        let ground = grid.core().filter(|&c| !sea[c]).count();
        let mut order: Vec<f64> = grid.core().map(|c| suits[c]).filter(|v| *v > 0.1).collect();
        order.sort_unstable_by(|a, b| b.total_cmp(a));
        let most = (BAD * ground as f64) as usize;
        let least = order.get(most).copied().unwrap_or(0.1);

        let all = each(n, |c| {
            let near = ramp((maritime[c] - 0.45) / 0.3);
            let fog = near * ramp((facing[c] + 0.6 * frays[c] - 0.2) / 0.4);
            Niche {
                fog,
                grove: fog * ramp((groves[c] - 0.1) / 0.25),
                lava: land.lava[c],
                gullies: ramp(0.5 + 4.0 * (suits[c] - least)) * is(suits[c] > 0.0),
                brine: if brine[c] > 0.02 {
                    (brine[c] / water[c].max(0.02)).min(1.0) as f64
                } else {
                    0.0
                },
                rocky: rocky[c] as f64,
            }
        });
        (all, salt)
    }
}

/// What the rain has left of badlands, above their floor: sharp ridges between the
/// ravines, and hills with flat tops where a harder bed held. So soft that they would
/// be gone after the erosion of the fine relief, they come last.
pub fn remnants(seed: u64) -> impl Fn(f64, f64) -> f64 + Sync {
    let [large, small, crest, fork] = [(313, 2600.0), (314, 900.0), (319, 1500.0), (320, 800.0)]
        .map(|(key, w)| Noise::new(seed, key, w));
    move |x, y| {
        let v = large.at(x, y) + 0.4 * small.at(x, y);
        let table = 65.0 * ramp((v - 0.2) / 0.16) + 40.0 * ramp((v - 0.6) / 0.14);
        let sharp = |v: f64, wide: f64| (1.0 - v.abs() / wide).max(0.0);
        let ridge = 62.0 * sharp(crest.at(x, y), 0.4) + 30.0 * sharp(fork.at(x, y), 0.4);
        table.max(ridge * (0.7 + 0.6 * large.at(x, y)).clamp(0.2, 1.2))
    }
}

/// How much faster the streams cut badlands. Small ones run only after a storm, but
/// nothing holds the ground.
pub fn gully(part: f64, flow: f64) -> f64 {
    1.0 + 2.6 * part / (1.0 + flow / 4.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn badlands_need_some_rain_but_not_much() {
        assert_eq!(parched(0.05), 0.0);
        assert_eq!(parched(0.35), 1.0);
        assert_eq!(parched(0.8), 0.0);
        assert!(gully(1.0, 0.1) > 3.0 && gully(1.0, 400.0) < 1.1);
        assert_eq!(gully(0.0, 1.0), 1.0);
    }

    #[test]
    fn only_a_lake_without_outlet_in_dry_air_is_salt() {
        let grid = Grid {
            rows: 24,
            cols: 24,
            h: 1000.0,
            pad: 0,
        };
        // A bowl in a plateau above the sea.
        let z = grid.each(|i, j| {
            if grid.is_edge(i, j) {
                return -50.0;
            }
            let far = (i as f64 - 12.0).hypot(j as f64 - 12.0);
            300.0 - 20.0 * (6.0 - far).max(0.0)
        });
        let n = grid.cells();
        let made = |loss: f64, rain: f64| {
            let flow = Flow::balanced(&grid, &z, &vec![0.1; n], |_| loss);
            let pool = flow.routes.lake.clone();
            assert!(pool.iter().any(|&v| v));
            let land = Land {
                seed: 1,
                grid: &grid,
                kind: &vec![SHIELD; n],
                z: &z,
                flow: &flow,
                pool: &pool,
                temp: &vec![20.0; n],
                rain: &vec![rain; n],
                maritime: &vec![0.2; n],
                lava: &vec![0.0; n],
                taken: &vec![false; n],
            };
            salt_lakes(&land).iter().any(|&v| v)
        };
        assert!(made(1.0, 0.2));
        assert!(!made(1.0, 1.5));
        assert!(!made(0.0, 0.2));
    }
}
