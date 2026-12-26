//! Sand seas: where the wind gathers the sand of the deserts, and the dunes it
//! builds there. Lengths in metres.

use crate::flood::basins;
use crate::grid::{Grid, each, ramp, update};
use crate::life::Life;
use crate::noise::Noise;
use crate::random::Random;
use crate::relief::{Lens, Relief};
use crate::rivers::Flow;
use crate::world::YEAR;
use crate::zones;
use std::f64::consts::TAU;

/// The dunes of a place, as saved in the atlas, 0 without sand: crescents on bare
/// ground, sand mountains that stand apart, or massifs of them. The relief only
/// holds the mountains. The local terrain adds the smaller dunes, down to a few
/// metres, with the same shapes.
pub const CRESCENTS: u8 = 1;
pub const APART: u8 = 2;
pub const MASSIFS: u8 = 3;

/// Share of the desert that sand covers.
const SHARE: f64 = 0.17;
/// Smallest sand sea, inland and on a coast, in square kilometres. They are rare.
const LEAST: f64 = 250.0;
const COASTAL: f64 = 100.0;
/// Steadiness of the wind under which it builds massifs, from 0 to 1.
const STEADY: f64 = 0.45;

pub struct Sea {
    /// Centre: east and north.
    pub at: [f64; 2],
    /// In square kilometres.
    pub area: f64,
    /// Where the wind blows to, of length 1.
    pub wind: [f64; 2],
    /// `APART` or `MASSIFS`. Its thin edges carry crescents.
    pub style: u8,
}

#[derive(Default)]
pub struct Sands {
    pub seas: Vec<Sea>,
    /// How much sand lies in each cell, from 0 to 1.
    pub part: Vec<f64>,
    /// Which sea that is, counted from 1, up to a cell around it.
    which: Vec<u16>,
}

/// What the wind and the sand meet.
pub struct Desert<'a> {
    pub seed: u64,
    pub grid: &'a Grid,
    pub dry: &'a [bool],
    pub z: &'a [f64],
    pub flow: &'a Flow,
    pub sediment: &'a [f64],
    /// Bottoms of the lakes that dry up.
    pub bed: &'a [bool],
    /// Share of each cell in a tableland.
    pub tables: &'a [f64],
    pub wind: &'a [[f64; 2]],
}

/// Main wind of each cell: where it blows to, east and north. Its length says how
/// steady it is, up to 1.
pub fn winds(seed: u64, grid: &Grid, lat: &[f64]) -> Vec<[f64; 2]> {
    let turn = grid.noise(seed, 180, 190000.0);
    each(lat.len(), |c| {
        // Trade winds blow to the south-west, those of the middle latitudes to the
        // north-east. Where they meet, none lasts.
        let [east, _, west, _] = zones::winds(lat[c]);
        let along = (east - west) / 0.36;
        let angle = 0.45 + 0.9 * turn[c];
        [along * angle.cos(), along * angle.sin()]
    })
}

impl Sands {
    pub fn new(desert: &Desert) -> Self {
        let Desert {
            seed,
            grid,
            dry,
            z,
            flow,
            sediment,
            bed,
            tables,
            wind,
        } = *desert;
        let n = grid.cells();
        let none = || Sands {
            seas: Vec::new(),
            part: vec![0.0; n],
            which: vec![0; n],
        };
        let total = dry.iter().filter(|&&dry| dry).count();
        if total == 0 {
            return none();
        }
        let sea = &flow.routes.sea;
        // Rivers, dry lakes and crumbling cliffs give the sand. So do some beaches,
        // and the dunes reach the sea there.
        let coast = grid.noise(seed, 187, 80000.0);
        let source = each(n, |c| {
            if !dry[c] {
                return 0.0;
            }
            let river = (flow.q[c] / YEAR).min(60.0);
            let beach = grid.sides(c).any(|(_, k)| sea[k]);
            0.15 + if river > 1.0 { 0.5 * river.sqrt() } else { 0.0 }
                + if bed[c] { 1.5 } else { 0.0 }
                + if beach {
                    9.0 * ramp(3.0 * coast[c])
                } else {
                    0.0
                }
                + 1.2 * tables[c]
                + 0.8 * ramp(sediment[c] / 30.0)
        });
        // The wind takes it along.
        const STEP: f64 = 2000.0;
        const KEPT: f64 = 0.93;
        let mut load = source.clone();
        for _ in 0..24 {
            load = each(n, |c| {
                let (i, j) = (c / grid.cols, c % grid.cols);
                let step = STEP / grid.h;
                let from = (
                    j as f64 + 0.5 - wind[c][0] * step,
                    i as f64 + 0.5 - wind[c][1] * step,
                );
                if dry[c] {
                    source[c] + KEPT * grid.between(|k| [load[k]], from)[0]
                } else {
                    0.0
                }
            });
        }
        // It rests on flat low ground.
        let block = (8000.0 / grid.h) as usize;
        let around = grid.coarser(block).average(block, |c| z[c].max(0.0));
        let around = grid.refine(block, &around);
        let patch = [(181, 34000.0), (182, 11000.0)].map(|(key, w)| grid.noise(seed, key, w));
        let mut score = grid.each(|i, j| {
            let c = i * grid.cols + j;
            let (north, east) = grid.slopes(z, i, j);
            let flat = 1.0 / (1.0 + (north.hypot(east) / 0.02).powi(2));
            let low = ((around[c] - z[c]) / 60.0).clamp(-0.7, 0.7);
            load[c] * flat * (1.0 + low) * (1.3 * patch[0][c] + 0.7 * patch[1][c]).exp()
        });
        for _ in 0..2 * grid.detail() {
            score = each(n, |c| {
                if dry[c] {
                    0.5 * score[c] + 0.5 * grid.ring(&score, c) / 8.0
                } else {
                    0.0
                }
            });
        }
        // Each world is played alone, so each desert has its share of sand.
        let mut ranks: Vec<f64> = (0..n).filter(|&c| dry[c]).map(|c| score[c]).collect();
        let rank = ((1.0 - SHARE) * (total - 1) as f64) as usize;
        let least = *ranks.select_nth_unstable_by(rank, f64::total_cmp).1;
        let mut part = each(n, |c| {
            ((score[c] / least.max(1e-9) - 1.0) / 1.5).clamp(0.0, 1.0)
        });
        let mut which = vec![0u16; n];
        let mut seas = Vec::new();
        for group in basins(grid, &each(n, |c| part[c] > 0.0)) {
            let area = group.len() as f64 * grid.h * grid.h / 1e6;
            let coastal = group.iter().any(|&c| grid.sides(c).any(|(_, k)| sea[k]));
            if area < if coastal { COASTAL } else { LEAST } {
                group.iter().for_each(|&c| part[c] = 0.0);
                continue;
            }
            let mean = |f: &dyn Fn(usize) -> f64| {
                group.iter().map(|&c| f(c)).sum::<f64>() / group.len() as f64
            };
            let blow = [mean(&|c| wind[c][0]), mean(&|c| wind[c][1])];
            let steady = blow[0].hypot(blow[1]);
            for &c in &group {
                which[c] = seas.len() as u16 + 1;
            }
            seas.push((
                steady,
                Sea {
                    at: [mean(&|c| grid.place(c).0), mean(&|c| grid.place(c).1)],
                    area,
                    wind: blow.map(|v| v / steady.max(1e-9)),
                    style: if steady < STEADY { MASSIFS } else { APART },
                },
            ));
        }
        // A world with two seas or more shows both kinds of dunes.
        for (style, sign) in [(MASSIFS, 1.0), (APART, -1.0)] {
            if seas.len() > 1
                && seas.iter().all(|(_, sea)| sea.style != style)
                && let Some((_, sea)) = seas
                    .iter_mut()
                    .filter(|(_, sea)| sea.area > 300.0)
                    .min_by(|a, b| (sign * a.0).total_cmp(&(sign * b.0)))
            {
                sea.style = style;
            }
        }
        let inside = which.clone();
        update(&mut which, |c, v| {
            if *v == 0 {
                *v = grid.sides(c).map(|(_, k)| inside[k]).max().unwrap_or(0);
            }
        });
        Sands {
            seas: seas.into_iter().map(|(_, sea)| sea).collect(),
            part,
            which,
        }
    }

    /// Mean depth of the sand in a cell of the simulation.
    pub fn depth(&self, c: usize) -> f64 {
        let part = self.part[c];
        // Mean over height of the sand mountains.
        let mean = match self.kind(c) {
            0 => return 0.0,
            MASSIFS => 0.17,
            _ => 0.05,
        };
        floor(part) + mean * height(part) * ramp((part - EDGE + 0.05) / 0.2)
    }

    pub fn kind(&self, c: usize) -> u8 {
        match self.part[c] {
            0.0 => 0,
            v if v < EDGE => CRESCENTS,
            _ => self.seas[self.which[c] as usize - 1].style,
        }
    }
}

/// Amount of sand from which it covers all the ground.
const EDGE: f64 = 0.32;

/// Depth of the sand between the mountains, and height of the mountains.
fn floor(part: f64) -> f64 {
    3.0 * ramp(part / 0.1) + 15.0 * part
}

fn height(part: f64) -> f64 {
    100.0 + 90.0 * part
}

/// The shapes of the dunes, for a place `along` and `across` the wind.
struct Shapes {
    seed: u64,
}

impl Shapes {
    /// Dunes of all sizes: each carries smaller ones of the same shape, down to
    /// those `least` times as large as the sand mountains. 1 is the height of a
    /// sand mountain. `gap` is the way between the largest.
    fn dunes(&self, (along, across): (f64, f64), gap: f64, least: f64) -> f64 {
        /// Size of the dunes over that of those that carry them, and the way
        /// between them, for dunes as large as the sand mountains.
        const SMALLER: f64 = 0.38;
        const CROWD: f64 = 4300.0;
        let (mut size, mut gap) = (1.0, gap);
        let (mut top, mut room) = (0.0, 1.0);
        for key in 0.. {
            if size < least {
                break;
            }
            let (height, front) = self.sized((along / size, across / size), gap, 186 + key);
            top += room * size * height;
            // The sand slides down the steep fronts and leaves them smooth.
            room *= 1.0 - front;
            size *= SMALLER;
            gap = CROWD;
        }
        top
    }

    /// Dunes of one size: a sharp winding crest with a steep front, and arms that
    /// wind down from the summit. Returns the height, and how much of a front the
    /// place is.
    fn sized(&self, (along, across): (f64, f64), gap: f64, key: u64) -> (f64, f64) {
        /// Fall over way of the front and of the back, for a summit of height 1.
        const FRONT: f64 = 1.0 / 400.0;
        const BACK: f64 = 1.0 / 1700.0;
        /// Direction of each arm in turns, from the main one, and its length.
        const ARMS: [(f64, f64); 4] = [(0.0, 3000.0), (0.5, 2400.0), (0.3, 2000.0), (0.8, 1600.0)];
        let (i, j) = ((along / gap).floor() as i64, (across / gap).floor() as i64);
        let (mut top, mut steep, mut foot) = (0f64, 0.0, 0.0);
        for (i, j) in (i - 1..=i + 1).flat_map(|i| (j - 1..=j + 1).map(move |j| (i, j))) {
            let mut random = Random::new(&[self.seed, key, i as u64, j as u64]);
            let luck: [f64; 6] = std::array::from_fn(|_| random.unit());
            if luck[2] < 0.12 {
                continue;
            }
            let x = along - (i as f64 + 0.1 + 0.8 * luck[0]) * gap;
            let y = across - (j as f64 + 0.1 + 0.8 * luck[1]) * gap;
            let size = 0.4 + 0.65 * luck[3];
            // A broad foot of sand.
            let far = x.hypot(y) / (2200.0 * size);
            foot += 0.22 * size * (-far * far).exp();
            let arms = 2 + (3.0 * luck[4]) as usize;
            for (k, (turn, long)) in ARMS.iter().take(arms).enumerate() {
                // The main crest lies more or less across the wind.
                let turn = 0.25 + 0.3 * (luck[4] - 0.5) + turn + 0.1 * (luck[5] - 0.5) * k as f64;
                let (sin, cos) = (TAU * turn).sin_cos();
                let (out, side) = (x * cos + y * sin, y * cos - x * sin);
                let long = size * long;
                let way = (out / long).clamp(0.0, 1.0);
                // It winds, away from the summit.
                let start = luck[5] + 0.37 * k as f64;
                let wind = |t: f64| (TAU * (0.9 * t + start)).sin();
                let side = side - 0.2 * long * way.sqrt() * (wind(way) - wind(0.0));
                let crest = size * if k < 2 { 1.0 } else { 0.85 } * (1.0 - way).powf(1.1);
                // The front looks down the wind on both sides of the summit.
                let front = (side < 0.0) == (k != 1);
                let fall = side.abs() * if front { FRONT } else { BACK };
                let height = crest - fall - (-out).max(0.0) * BACK;
                if height > top {
                    top = height;
                    steep = if front { ramp(height / 0.06) } else { 0.0 };
                }
            }
        }
        (foot + top, steep)
    }
}

/// Room for sand in a cell, from 0 to 1. Water, ice and rivers keep it away as far
/// as `open`, and the wind sweeps cliffs and steep slopes.
pub(crate) fn room(relief: &Relief, c: usize, open: f64) -> f64 {
    /// Least river that carries the sand away, in m3/s.
    const RIVER: f64 = 0.3;
    let grid = &relief.grid;
    let wet = |c: usize| {
        relief.sea[c] || relief.water[c] > 0.0 || relief.ice[c] > 0.0 || relief.flow[c] > RIVER
    };
    if wet(c) {
        return 0.0;
    }
    let (i, j) = (c / grid.cols, c % grid.cols);
    let wide = (open / grid.h).ceil() as isize;
    let near = (-wide..=wide)
        .flat_map(|y| (-wide..=wide).map(move |x| (y, x)))
        .filter(|&side| grid.near(i, j, side).is_some_and(wet))
        .map(|(y, x)| grid.h * (y as f64).hypot(x as f64))
        .fold(open + grid.h, f64::min);
    let (north, east) = grid.slopes(&relief.z, i, j);
    ramp(near / (open + grid.h)) * ramp((0.16 - north.hypot(east)) / 0.1)
}

/// Lays the dunes of the sand seas on the fine relief.
pub fn raise(life: &Life, relief: &mut Relief) {
    /// Way that a river keeps free of sand.
    const OPEN: f64 = 500.0;
    /// Way from a spring to the full dunes.
    const POND: f64 = 900.0;
    /// Smallest dunes that its cells can hold, over the size of the largest.
    const LEAST_DUNE: f64 = 0.5;
    let sands = &life.sands;
    let grid = relief.grid;
    let lens = Lens::new(&life.grid, grid, life.seed);
    let shapes = Shapes { seed: life.seed };
    let swell = Noise::new(life.seed, 183, 3200.0);
    let depth = each(grid.cells(), |c| {
        let at = lens.at(c);
        let which = sands.which[lens.cell(at)] as usize;
        if which == 0 {
            return 0.0;
        }
        let part = life.grid.between(|k| [sands.part[k]], at)[0];
        if part <= 0.0 {
            return 0.0;
        }
        let (x, y) = grid.place(c);
        let spring = life
            .oases
            .iter()
            .map(|o| ((x - o[0]).hypot(y - o[1]) - o[2]) / POND)
            .fold(1.0, f64::min);
        let hold = room(relief, c, OPEN) * ramp(spring);
        let sea = &sands.seas[which - 1];
        let mut depth = floor(part) * (1.0 + 0.8 * swell.at(x, y));
        let full = ramp((part - EDGE + 0.05) / 0.2);
        if full > 0.0 {
            let gap = if sea.style == MASSIFS { 3500.0 } else { 6500.0 };
            // The crests are thinner than a cell: it holds their mean.
            let times = (grid.h / 80.0).round() as usize;
            let step = |k: usize| grid.h * ((k as f64 + 0.5) / times as f64 - 0.5);
            let sum: f64 = (0..times * times)
                .map(|k| {
                    let (x, y) = (x + step(k % times), y + step(k / times));
                    let along = x * sea.wind[0] + y * sea.wind[1];
                    let across = y * sea.wind[0] - x * sea.wind[1];
                    shapes.dunes((along, across), gap, LEAST_DUNE)
                })
                .sum();
            depth += full * height(part) * sum / (times * times) as f64;
        }
        hold * depth
    });
    crate::grid::add(&mut relief.z, &depth);
    crate::grid::add(&mut relief.sediment, &depth);
    crate::grid::add(&mut relief.sand, &depth);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sand_mountains_stand_apart_with_a_steep_front() {
        let shapes = Shapes { seed: 5 };
        let at = |k: usize| (50.0 * (k % 800) as f64, 50.0 * (k / 800) as f64);
        let one = |(x, y): (f64, f64)| shapes.dunes((x, y), 5000.0, 1.0);
        let heights: Vec<f64> = (0..640_000).map(|k| one(at(k))).collect();
        let top = heights.iter().copied().fold(0.0, f64::max);
        let mean = heights.iter().sum::<f64>() / heights.len() as f64;
        assert!((0.8..1.4).contains(&top) && mean < 0.15, "{top} {mean}");
        // Along the wind, more ground climbs gently than falls steeply.
        let steps = heights.windows(2).map(|v| v[1] - v[0]);
        let (up, down) = steps.filter(|v| v.abs() > 0.01).fold((0, 0), |n, v| {
            if v > 0.0 {
                (n.0 + 1, n.1)
            } else {
                (n.0, n.1 + 1)
            }
        });
        assert!(up as f64 > 1.3 * down as f64, "{up} {down}");
    }

    #[test]
    fn sand_gathers_down_the_wind_of_a_river() {
        let grid = Grid {
            rows: 120,
            cols: 160,
            h: 1000.0,
            pad: 0,
        };
        let n = grid.cells();
        // A plain that falls to the south, with a river down its middle and the
        // sea around it.
        let edge = |i: usize, j: usize| !(4..116).contains(&i) || !(4..156).contains(&j);
        let z = grid.each(|i, j| {
            if edge(i, j) {
                -10.0
            } else {
                100.0 + 0.2 * i as f64 + 0.05 * (j as f64 - 80.0).abs().min(20.0)
            }
        });
        let dry = grid.each(|i, j| !edge(i, j));
        let flow = Flow::balanced(&grid, &z, &vec![0.02; n], |_| 0.0);
        let sands = Sands::new(&Desert {
            seed: 3,
            grid: &grid,
            dry: &dry,
            z: &z,
            flow: &flow,
            sediment: &vec![5.0; n],
            bed: &vec![false; n],
            tables: &vec![0.0; n],
            wind: &vec![[-1.0, 0.0]; n],
        });
        let covered = sands.part.iter().filter(|&&v| v > 0.0).count() as f64
            / dry.iter().filter(|&&v| v).count() as f64;
        assert!((0.1..0.2).contains(&covered), "{covered}");
        let side = |west: bool| {
            (0..n)
                .filter(|&c| (55..105).contains(&(c % 160)) && (c % 160 < 80) == west)
                .map(|c| sands.part[c])
                .sum::<f64>()
        };
        assert!(
            side(true) > 1.5 * side(false),
            "{} {}",
            side(true),
            side(false)
        );
        assert!(
            sands
                .seas
                .iter()
                .all(|s| s.area >= COASTAL && s.wind[0] < -0.99)
        );
    }
}
