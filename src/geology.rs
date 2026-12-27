//! The rocks of each region, fixed before the first epoch. Six kinds of country
//! share the land, each with its own beds: erosion then gives each its own relief
//! and its own coast. Metres.

use crate::continent::{Continent, old_belts};
use crate::grid::{Grid, each, ramp};
use crate::rock::*;
use crate::tables::Tables;
use std::f64::consts::PI;

/// Kinds of country, as saved in the atlas.
/// Old granite and gneiss.
pub const SHIELD: u8 = 0;
/// Beds folded by old and new collisions, hard and soft side by side.
pub const FOLDED: u8 = 1;
/// Flat limestone and chalk.
pub const PLATFORM: u8 = 2;
/// Flat red sandstone.
pub const BASIN: u8 = 3;
/// Flows of lava and beds of ash, far older than the volcanoes of today.
pub const VOLCANIC: u8 = 4;
/// Soft marl, shale and mudstone.
pub const LOWLAND: u8 = 5;

type Beds = &'static [(u8, f64)];

/// Beds from the top down, with their thickness. The series repeats.
const SERIES: [Beds; 6] = [
    &[],
    &[
        (LIMESTONE, 230.0),
        (MARL, 170.0),
        (SANDSTONE, 190.0),
        (SHALE, 160.0),
        (QUARTZITE, 90.0),
        (SLATE, 240.0),
        (DOLOMITE, 170.0),
        (MARL, 110.0),
        (CONGLOMERATE, 80.0),
        (MUDSTONE, 160.0),
    ],
    &[
        (CHALK, 170.0),
        (MARL, 45.0),
        (LIMESTONE, 210.0),
        (MARL, 70.0),
        (DOLOMITE, 110.0),
        (LIMESTONE, 140.0),
    ],
    &[
        (SANDSTONE, 130.0),
        (SHALE, 45.0),
        (CLIFF, 140.0),
        (MUDSTONE, 80.0),
        (SANDSTONE, 110.0),
        (CONGLOMERATE, 60.0),
        (MARL, 70.0),
    ],
    &[
        (BASALT, 150.0),
        (TUFF, 45.0),
        (RHYOLITE, 170.0),
        (TUFF, 60.0),
        (ANDESITE, 130.0),
        (BASALT, 110.0),
        (TUFF, 35.0),
    ],
    &[
        (MARL, 130.0),
        (SHALE, 90.0),
        (SANDSTONE, 35.0),
        (MUDSTONE, 140.0),
        (MARL, 90.0),
        (LIMESTONE, 25.0),
    ],
];

/// Roots of the highest folds, baked and squeezed.
const ROOTS: Beds = &[
    (SCHIST, 330.0),
    (MARBLE, 110.0),
    (GNEISS, 380.0),
    (QUARTZITE, 80.0),
    (SCHIST, 210.0),
    (SLATE, 160.0),
];

/// Flows of lava are thicker than the series tells, by the inverse of this.
const THICK: f64 = 0.6;

/// Bed of a series at a depth under its top.
fn bed(series: Beds, depth: f64) -> u8 {
    let whole: f64 = series.iter().map(|b| b.1).sum();
    let mut depth = depth.rem_euclid(whole);
    for &(rock, thick) in series {
        if depth < thick {
            return rock;
        }
        depth -= thick;
    }
    series[0].0
}

/// Rock of a country, `depth` metres under the level that its beds had at the
/// start. `root` tells that high folds stood there.
pub fn rock(kind: u8, depth: f64, warp: f64, root: bool) -> u8 {
    match kind {
        // Bodies of granite in gneiss, with belts of schist. They go straight down.
        SHIELD => match warp {
            v if v > 60.0 => GRANITE,
            v if v > -330.0 => GNEISS,
            v if v > -480.0 => SCHIST,
            v if v > -530.0 => QUARTZITE,
            v if v > -580.0 => MARBLE,
            _ => GRANITE,
        },
        // Steep beds: their bands run across hills and valleys.
        FOLDED => {
            let series = if root { ROOTS } else { SERIES[FOLDED as usize] };
            bed(series, 0.3 * (0.3 * depth + warp))
        }
        VOLCANIC => bed(SERIES[VOLCANIC as usize], THICK * (depth + warp)),
        kind => bed(SERIES[kind as usize], depth + warp),
    }
}

/// Height of worn ground over flat beds, where even ground would lie at `z`. Hard
/// beds stand as cliffs, and the soft ones above them are stripped to flats. `top` is
/// the level from which the beds count, as in `rock`.
pub fn stair(kind: u8, z: f64, top: f64) -> f64 {
    let series = SERIES[kind as usize];
    let thick = if kind == VOLCANIC { THICK } else { 1.0 };
    let whole: f64 = series.iter().map(|b| b.1).sum();
    let depth = thick * (top - z);
    let mut roof = whole * (depth / whole).floor();
    for &(rock, deep) in series {
        if depth < roof + deep {
            let t = (depth - roof) / deep;
            let worn = if KINDS[rock as usize].strength > 0.5 {
                // Little ground lies on the cliff itself.
                if t < 0.5 {
                    4.0 * t.powi(3)
                } else {
                    1.0 - 4.0 * (1.0 - t).powi(3)
                }
            } else {
                1.0 - (1.0 - t).powi(3)
            };
            return top - (roof + deep * (0.15 * t + 0.85 * worn)) / thick;
        }
        roof += deep;
    }
    z
}

/// Rock that young sand becomes in a country. Its rivers carry its own debris.
pub fn young(kind: u8, rock: u8) -> u8 {
    match (kind, rock) {
        (PLATFORM | LOWLAND, SANDSTONE) => MARL,
        (_, rock) => rock,
    }
}

/// What a country leaves of the power of a stream of `flow` m3/s. Rain sinks into
/// limestone and into the deep, rotten soil over granite, so only larger rivers cut
/// them.
pub fn streams(kind: u8, flow: f64) -> f64 {
    let least = match kind {
        PLATFORM => 0.12,
        SHIELD => 0.4,
        LOWLAND => 0.7,
        _ => return 1.0,
    };
    least + (1.0 - least) * ramp(flow / 5.0)
}

/// How fast slopes lose their edges: granite rots into round forms, and marl flows
/// when it is wet. A share of the drop to a side in one pass.
pub fn rounding(kind: u8) -> f64 {
    match kind {
        SHIELD => 0.09,
        LOWLAND => 0.16,
        PLATFORM => 0.03,
        _ => 0.0,
    }
}

/// How steep the hills of a country are, 1 for most: beds of sandstone stand up, soft ground
/// does not.
pub fn hills(kind: u8) -> f64 {
    match kind {
        BASIN | FOLDED => 1.15,
        LOWLAND => 0.65,
        PLATFORM => 0.85,
        _ => 1.0,
    }
}

/// Whether a coast of this country falls steeply into the sea.
pub fn steep(kind: u8) -> bool {
    [SHIELD, FOLDED, VOLCANIC].contains(&kind)
}

pub struct Geology {
    pub kind: Vec<u8>,
    /// How much higher or lower the beds lie than at the same depth elsewhere.
    pub warp: Vec<f64>,
}

impl Geology {
    /// `high` is 1 in the highlands of the cold coasts.
    pub fn new(
        seed: u64,
        grid: &Grid,
        continent: &Continent,
        tables: &Tables,
        high: &[f64],
    ) -> Self {
        let n = grid.cells();
        let g = |key, width| grid.noise(seed, key, width);
        let height = &continent.height;
        let (old, across) = old_belts(seed, grid);
        // Each kind has its regions, with ragged borders.
        let ragged = [g(260, 34000.0), g(261, 11000.0)];
        let luck = |k: u64| {
            let (broad, fine) = (g(262 + 2 * k, 150000.0), g(263 + 2 * k, 60000.0));
            each(n, |c| {
                let sign = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
                broad[c] + 0.45 * fine[c] + sign * (0.16 * ragged[0][c] + 0.09 * ragged[1][c])
            })
        };
        let near = |c: usize, reach: f64| {
            let b = &continent.boundary[c];
            b.convergence.clamp(0.0, 1.0) * (-(b.offset / reach).powi(2)).exp()
        };
        let low = |c: usize| ramp((350.0 - height[c]) / 500.0);
        type Taste<'a> = Box<dyn Fn(usize) -> f64 + Sync + Send + 'a>;
        // In the order in which they choose their land, with the share they take.
        let wishes: [(u8, f64, Taste); 5] = [
            (
                VOLCANIC,
                0.09,
                Box::new(|c| {
                    let arc = continent.boundary[c].arc;
                    1.2 * near(c, 40000.0) + if arc { 0.6 } else { 0.0 } - 3.0 * tables.part[c]
                }),
            ),
            (
                FOLDED,
                0.27,
                Box::new(|c| 1.6 * old[c].max(near(c, 60000.0)) - 3.0 * tables.part[c]),
            ),
            (
                BASIN,
                0.17,
                Box::new(|c| 4.0 * tables.part[c] + 0.1 * (1.0 - low(c))),
            ),
            (SHIELD, 0.21, Box::new(|c| 1.5 * high[c] - 0.8 * low(c))),
            (PLATFORM, 0.14, Box::new(|c| 0.5 * low(c))),
        ];
        let mut kind = vec![LOWLAND; n];
        let mut free = vec![true; n];
        let land: Vec<usize> = grid.core().filter(|&c| height[c] > -60.0).collect();
        for (k, (name, share, taste)) in wishes.iter().enumerate() {
            let luck = luck(k as u64);
            let score = each(n, |c| luck[c] + taste(c));
            let mut order: Vec<f64> = land
                .iter()
                .filter(|&&c| free[c])
                .map(|&c| score[c])
                .collect();
            let most = ((share * land.len() as f64) as usize).min(order.len().max(1) - 1);
            order.sort_unstable_by(|a, b| b.total_cmp(a));
            let least = order.get(most).copied().unwrap_or(0.0);
            for c in 0..n {
                if free[c] && score[c] > least {
                    kind[c] = *name;
                    free[c] = false;
                }
            }
        }

        let bends = [g(280, 45000.0), g(281, 15000.0), g(282, 27000.0)];
        let bodies = [g(283, 38000.0), g(284, 13000.0)];
        let warp = each(n, |c| match kind[c] {
            SHIELD => 900.0 * bodies[0][c] + 380.0 * bodies[1][c],
            // Folds rise and die out along their length.
            FOLDED => {
                760.0 * (2.0 * PI * across[c] / 19000.0).sin()
                    + 640.0 * bends[2][c]
                    + 190.0 * bends[1][c]
            }
            // Flat beds, tilted by a few metres in a kilometre.
            _ => 0.007 * across[c] + 230.0 * bends[0][c] + 80.0 * bends[1][c],
        });
        Geology { kind, warp }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::{Settings, World};

    #[test]
    fn beds_follow_each_other_and_repeat() {
        let series = SERIES[PLATFORM as usize];
        let whole: f64 = series.iter().map(|b| b.1).sum();
        assert_eq!(bed(series, 10.0), CHALK);
        assert_eq!(bed(series, 200.0), MARL);
        assert_eq!(bed(series, 200.0 - whole), MARL);
        assert_eq!(rock(FOLDED, 0.0, 1200.0, true), MARBLE);
        assert_eq!(rock(SHIELD, 350.0, 500.0, false), GRANITE);
        assert_eq!(young(LOWLAND, SANDSTONE), MARL);
    }

    #[test]
    fn worn_beds_make_steps_that_never_fold_back() {
        for kind in [PLATFORM, BASIN, VOLCANIC] {
            let heights: Vec<f64> = (0..900).map(|k| stair(kind, k as f64, 250.0)).collect();
            let rise: Vec<f64> = heights.windows(2).map(|v| v[1] - v[0]).collect();
            assert!(rise.iter().all(|&v| v >= 0.0));
            assert!(rise.iter().any(|&v| v < 0.2) && rise.iter().any(|&v| v > 2.0));
            assert!(
                heights
                    .iter()
                    .enumerate()
                    .all(|(k, v)| (v - k as f64).abs() < 160.0)
            );
        }
    }

    #[test]
    fn every_world_holds_every_kind_of_country() {
        for seed in [7, 42] {
            let world = World::new(&Settings {
                cell: 19,
                ..Settings::new(seed)
            });
            let land: Vec<usize> = world.grid.core().filter(|&c| world.z[c] > 0.0).collect();
            for kind in 0..6 {
                let count = land.iter().filter(|&&c| world.geology.kind[c] == kind);
                let share = count.count() as f64 / land.len() as f64;
                assert!((0.04..0.35).contains(&share), "{seed} {kind}: {share}");
            }
        }
    }
}
