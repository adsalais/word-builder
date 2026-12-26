//! The relief that each kind of country had before the first epoch. Its beds were
//! worn long before the run: hard ones stand as ridges and steps, soft ones lie as
//! valleys and flats. The epochs then go on carving it. Metres.

use crate::beaches::smooth;
use crate::continent::Continent;
use crate::geology::{self, BASIN, FOLDED, Geology, PLATFORM, SHIELD, VOLCANIC};
use crate::grid::{Grid, each, ramp, update};
use crate::noise::Noise;
use crate::random::Random;
use crate::rock::KINDS;

/// Share of the old folds that each country keeps.
const FOLDS: [f64; 6] = [0.35, 1.0, 0.2, 0.3, 0.4, 0.15];

/// Give each country its own relief. `free` is 0 where the ground belongs to
/// another story: tablelands, fjords and volcanic islands.
pub fn shape(
    seed: u64,
    grid: &Grid,
    geology: &Geology,
    continent: &mut Continent,
    free: impl Fn(usize) -> f64 + Sync + Send,
) {
    let n = grid.cells();
    let g = |key, width| grid.noise(seed, key, width);
    let kind = &geology.kind;
    // Countries pass into each other over a few kilometres.
    let parts: Vec<Vec<f32>> = (0..6)
        .map(|k| smooth(grid, |c| (kind[c] == k) as u8 as f64, 2000.0, 3500.0))
        .collect();
    let (height, folds) = (&continent.height, &continent.old_folds);
    let wide = smooth(grid, |c| height[c], 2000.0, 9000.0);
    // How hard the bed at the surface is, for the ridges of the folds.
    let hard = {
        let strength = |c: usize| {
            let root = folds[c].abs() > 200.0 || height[c] > 1050.0;
            let depth = -0.28 * folds[c] - height[c];
            let rock = geology::rock(FOLDED, depth, geology.warp[c], root);
            KINDS[rock as usize].strength
        };
        smooth(grid, strength, 1000.0, 1100.0)
    };
    let hills = [g(290, 9500.0), g(291, 4300.0)];
    let gaps = g(292, 21000.0);
    let broad = g(293, 38000.0);
    let cones = cones(seed, grid, kind);
    let made = each(n, |c| {
        let (z, fold) = (height[c], folds[c]);
        let part = ramp((z - 5.0) / 150.0) * free(c);
        if part == 0.0 {
            return (z, fold);
        }
        let base = z - fold;
        let wide = wide[c] as f64;
        let small = hills[0][c] + 0.5 * hills[1][c];
        // Beds count from here downwards.
        let top = geology.warp[c] - 0.28 * fold;
        let relief = |k: u8| match k {
            // Worn, rounded hills on a wide floor.
            SHIELD => 0.65 * wide + 0.35 * base + 125.0 * small,
            // A ridge on each hard bed. The gaps let rivers through.
            FOLDED => {
                let gap = (0.75 + 0.8 * gaps[c]).clamp(0.15, 1.3);
                z + 560.0 * gap * (hard[c] as f64 - 0.55)
            }
            // High and level, for the rivers to cut into.
            PLATFORM => {
                let level = 0.8 * wide + 0.2 * base + 130.0 + 200.0 * broad[c];
                geology::stair(k, level + 25.0 * small, top)
            }
            BASIN => geology::stair(k, base + 45.0 * small, top),
            VOLCANIC => geology::stair(k, base + 110.0 + 40.0 * small, top) + cones[c],
            // Wide and gentle plains. Much lower than the land around, they would be
            // the bed of one huge lake.
            _ => wide - 110.0 * ramp(wide / 400.0) + 0.1 * (base - wide) + 18.0 * small,
        };
        let (mut to, mut kept) = (0.0, 0.0);
        for k in 0..6u8 {
            let share = parts[k as usize][c] as f64;
            if share > 0.002 {
                to += share * relief(k);
                kept += share * FOLDS[k as usize];
            } else {
                to += share * z;
                kept += share;
            }
        }
        // The shore stays where it is.
        let new = (z + part * (to - z)).max(z.min(8.0));
        (new, fold * (1.0 + part * (kept - 1.0)))
    });
    (continent.height, continent.old_folds) = made.into_iter().unzip();
}

/// Old volcanoes of the volcanic country, worn but still standing.
fn cones(seed: u64, grid: &Grid, kind: &[u8]) -> Vec<f64> {
    /// One place for a cone in each square of this side.
    const SIDE: f64 = 19000.0;
    let squares = |n: usize| ((n - 2 * grid.pad) as f64 * grid.h / SIDE) as i64 + 1;
    let across = squares(grid.cols);
    let list: Vec<[f64; 4]> = (0..squares(grid.rows) * across)
        .map(|k| {
            let mut random = Random::new(&[seed, 294, k as u64]);
            let x = ((k % across) as f64 + random.unit()) * SIDE;
            let y = ((k / across) as f64 + random.unit()) * SIDE;
            let size = random.unit();
            [x, y, 3800.0 + 5200.0 * size, 260.0 + 620.0 * size]
        })
        .collect();
    let bend = [grid.noise(seed, 295, 6000.0), grid.noise(seed, 296, 2600.0)];
    each(grid.cells(), |c| {
        if kind[c] != VOLCANIC {
            return 0.0;
        }
        let (x, y) = grid.place(c);
        let (i, j) = ((y / SIDE).floor() as i64, (x / SIDE).floor() as i64);
        let near = (i - 1..=i + 1).flat_map(|i| (j - 1..=j + 1).map(move |j| (i, j)));
        near.filter(|&(i, j)| i >= 0 && (0..across).contains(&j))
            .filter_map(|(i, j)| list.get((i * across + j) as usize))
            .map(|&[east, north, wide, high]| {
                let far = (x - east).hypot(y - north);
                let far = far * (1.0 + 0.22 * bend[0][c] + 0.1 * bend[1][c]) / wide;
                high * (1.0 - far).max(0.0).powf(1.35)
            })
            .fold(0.0, f64::max)
    })
}

/// Slopes lose their edges, by the share in `soft` of the drop to each side. No
/// ground is lost: what leaves a cell reaches the next.
pub fn round(grid: &Grid, z: &mut [f64], stock: &mut [f64], soft: &[f32]) {
    for _ in 0..2 {
        let gain = each(z.len(), |c| {
            if soft[c] == 0.0 {
                return 0.0;
            }
            let (i, j) = (c / grid.cols, c % grid.cols);
            [(1, 0), (0, 1), (-1, 0), (0, -1)]
                .into_iter()
                .filter_map(|side| grid.near(i, j, side))
                .map(|k| soft[c].min(soft[k]) as f64 * (z[k] - z[c]))
                .sum()
        });
        update(z, |c, v| *v += gain[c]);
        update(stock, |c, v| *v = (*v + gain[c]).max(0.0));
    }
}

/// What the fine relief tells of a place.
pub struct Spot {
    /// How much of the country around is old shield, from 0 to 1.
    pub shield: f64,
    /// Latitude in degrees.
    pub lat: f64,
}

/// What stands on the old shields.
#[derive(Clone, Copy, PartialEq)]
pub enum Mark {
    /// Bare domes of granite, where it is warm.
    Dome,
    /// Hollows that old ice sheets dug, where it is cold. They hold lakes.
    Hollow,
}

/// Cells of all the domes or hollows, and their new heights. `free` tells where no
/// river, lake or sea stands in the way.
pub fn marks(
    mark: Mark,
    seed: u64,
    grid: &Grid,
    z: &[f64],
    spot: impl Fn(usize) -> Spot + Sync + Send,
    free: impl Fn(usize) -> bool + Sync + Send,
) -> Vec<(u32, f64)> {
    /// Side of the squares that hold at most one hollow, or one dome.
    const LAKES: f64 = 8500.0;
    const DOMES: f64 = 2600.0;
    let crowds = [297, 298].map(|key| Noise::new(seed, key, 42000.0));
    let bend = [(299, 1700.0), (300, 700.0)].map(|(key, w)| Noise::new(seed, key, w));
    let side = |n: usize| (n - 2 * grid.pad) as f64 * grid.h;
    let cold = mark == Mark::Hollow;
    let (key, square) = if cold { (301, LAKES) } else { (302, DOMES) };
    let (east, north) = (side(grid.cols), side(grid.rows));
    let (across, up) = ((east / square) as usize, (north / square) as usize);
    let found = each(across * up, |k| {
        let mut random = Random::new(&[seed, key, k as u64]);
        let x = ((k % across) as f64 + random.uniform(0.2, 0.8)) * square;
        let y = ((k / across) as f64 + random.uniform(0.2, 0.8)) * square;
        let (size, luck) = (random.unit(), random.unit());
        let index = |v: f64| (v / grid.h) as usize + grid.pad;
        let c = index(y) * grid.cols + index(x);
        let Spot { shield, lat } = spot(c);
        let place = if cold {
            ramp((lat - 44.0) / 6.0)
        } else {
            ramp((34.0 - lat) / 5.0)
        };
        let crowd = ramp(0.3 + 1.5 * crowds[!cold as usize].at(x, y));
        if z[c] < 15.0 || luck > 0.85 * shield * place * crowd {
            return Vec::new();
        }
        let wide = if cold {
            800.0 + 1300.0 * size.powi(2)
        } else {
            380.0 + 820.0 * size.powi(2)
        };
        let reach = (1.5 * wide / grid.h) as isize;
        let sides = (-reach..=reach).flat_map(|a| (-reach..=reach).map(move |b| (a, b)));
        let turn = std::f64::consts::PI * random.unit();
        let long = random.uniform(1.0, 1.7);
        let cells: Vec<(usize, f64)> = sides
            .filter_map(|to| grid.near(c / grid.cols, c % grid.cols, to))
            .filter_map(|k| {
                let (a, b) = grid.place(k);
                let (a, b) = (a - x, b - y);
                let along = (a * turn.cos() + b * turn.sin()) / long.sqrt();
                let cross = (b * turn.cos() - a * turn.sin()) * long.sqrt();
                let edge = 1.0 + 0.3 * bend[0].at(a + x, b + y) + 0.12 * bend[1].at(a + x, b + y);
                let far = along.hypot(cross) * edge / wide;
                (far < 1.0).then_some((k, far))
            })
            .collect();
        if cells.is_empty() || !cells.iter().all(|&(k, _)| free(k) && z[k] > 3.0) {
            return Vec::new();
        }
        let heights = cells.iter().map(|&(k, _)| z[k]);
        let low = heights.clone().fold(f64::INFINITY, f64::min);
        if cold && heights.fold(0.0, f64::max) - low > 45.0 {
            // Ice deepens hollows on even ground, not on a hillside.
            return Vec::new();
        }
        let tall = (0.2 + 0.12 * luck) * wide;
        cells
            .into_iter()
            .map(|(k, far)| {
                let body = 1.0 - far * far;
                let height = if cold {
                    z[k].min(low - 0.5) - (6.0 + 20.0 * size) * body
                } else {
                    // Steep sides and a round top.
                    z[k] + tall * body.sqrt()
                };
                (k as u32, height)
            })
            .collect::<Vec<_>>()
    });
    // Where two overlap, the later one stands.
    found.into_iter().flatten().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const GRID: Grid = Grid {
        rows: 120,
        cols: 120,
        h: 250.0,
        pad: 0,
    };

    #[test]
    fn rounding_moves_ground_and_loses_none() {
        let mut z = GRID.each(|i, j| {
            if (i / 7 + j / 5) % 2 == 0 {
                100.0
            } else {
                160.0
            }
        });
        let before = z.clone();
        let mut stock = vec![0.0; z.len()];
        let soft: Vec<f32> = GRID.each(|i, _| if i < 60 { 0.16 } else { 0.0 });
        round(&GRID, &mut z, &mut stock, &soft);
        let sum = |v: &[f64]| v.iter().sum::<f64>();
        assert!((sum(&z) - sum(&before)).abs() < 1e-6);
        assert!(z[10 * 120 + 5] != before[10 * 120 + 5]);
        assert_eq!(z[90 * 120..], before[90 * 120..]);
    }

    #[test]
    fn warm_shields_have_domes_and_cold_ones_hollows() {
        let z = vec![200.0; GRID.cells()];
        let made = |lat: f64, shield: f64| {
            let new = (1..6).flat_map(|seed| {
                let spot = |_: usize| Spot { shield, lat };
                let make = |mark| marks(mark, seed, &GRID, &z, spot, |_| true);
                [make(Mark::Dome), make(Mark::Hollow)].concat()
            });
            let new: Vec<f64> = new.map(|v| v.1).collect();
            let up = new.iter().filter(|&&v| v > 200.0).count();
            (up, new.len() - up)
        };
        assert!(made(10.0, 1.0).0 > 50 && made(10.0, 1.0).1 == 0);
        assert!(made(60.0, 1.0).1 > 50 && made(60.0, 1.0).0 == 0);
        assert_eq!(made(10.0, 0.0), (0, 0));
        assert_eq!(made(39.5, 1.0), (0, 0));
    }
}
