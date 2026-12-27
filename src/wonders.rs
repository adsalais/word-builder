//! Natural wonders: features that happen once in the world. Lengths in metres.

use crate::biomes::{LAKES, WHITE_DUNES};
use crate::dunes;
use crate::flood::basins;
use crate::grid::{Grid, add, each, ramp};
use crate::life::Life;
use crate::niches::{Land, wetness};
use crate::noise::Noise;
use crate::relief::{Lens, Relief};
use crate::rivers::Flow;
use crate::world::YEAR;
use crate::zones;

/// Kinds of wonders, as saved in the atlas.
pub const LAGOONS: u8 = 1;
pub const TEPUIS: u8 = 2;
pub const PILLARS: u8 = 3;
pub const RIVER_TOWERS: u8 = 4;
pub const DROWNED_TOWERS: u8 = 5;
/// The highest waterfall.
pub const FALL: u8 = 6;
pub const DRUMS: u8 = 7;
pub const SEA_STACKS: u8 = 8;
pub const BLUE_HOLE: u8 = 9;
pub const PINK_LAKE: u8 = 10;
pub const CRATER: u8 = 11;
pub const RING_LAKE: u8 = 12;
pub const METEOR: u8 = 13;
pub const GRANITE_VALLEY: u8 = 14;
pub const INLAND_DELTA: u8 = 15;

/// Names of the kinds, from 1.
pub const NAMES: [&str; 15] = [
    "lagoon dunes",
    "tepuis",
    "stone pillars",
    "river towers",
    "drowned towers",
    "highest waterfall",
    "rock drums",
    "sea stacks",
    "blue hole",
    "pink lake",
    "giant crater",
    "ring lake",
    "meteor crater",
    "granite valley",
    "inland delta",
];

/// How well the best place for a wonder suits it.
#[derive(Clone)]
pub struct Verdict {
    pub kind: u8,
    /// East and north, for a wonder that has its place.
    pub at: Option<[f64; 2]>,
    /// What it asks of a place, each from 0 to 1.
    pub fits: Vec<(&'static str, f64)>,
}

impl std::fmt::Display for Verdict {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let name = NAMES[self.kind as usize - 1];
        match self.at {
            Some([x, y]) => write!(f, "{name}: {:.0} km east, {:.0} km north", x / 1e3, y / 1e3)?,
            None => write!(f, "{name}: left out, no place suits it")?,
        }
        if self.fits.is_empty() {
            return Ok(());
        }
        let list: Vec<String> = self
            .fits
            .iter()
            .map(|(name, v)| format!("{name} {v:.2}"))
            .collect();
        write!(f, " (best place: {})", list.join(", "))
    }
}

/// The pink lake, after Lake Natron in Tanzania: small life colours a warm and
/// shallow lake without outlet. The other salt lakes are pale.
pub struct PinkLake {
    /// Cells of the simulation. None in a world without such a lake.
    pub cells: Vec<usize>,
    /// In square kilometres.
    pub area: f64,
    pub verdict: Verdict,
}

impl PinkLake {
    /// `salt` marks the salt lakes.
    pub fn new(land: &Land, salt: &[bool]) -> Self {
        /// Least score of a lake.
        const LEAST: f64 = 0.25;
        let grid = land.grid;
        let area = |lake: &[usize]| lake.len() as f64 * grid.h * grid.h / 1e6;
        let fits = |lake: &[usize]| {
            let mean = |f: &dyn Fn(usize) -> f64| {
                lake.iter().map(|&c| f(c)).sum::<f64>() / lake.len() as f64
            };
            let temp = mean(&|c| land.temp[c]);
            let depth = mean(&|c| land.flow.routes.depth[c]);
            let area = area(lake);
            vec![
                ("warmth", ramp((temp - 8.0) / 10.0)),
                (
                    "dry air",
                    ramp((0.65 - wetness(mean(&|c| land.rain[c]), temp)) / 0.25),
                ),
                ("shallow water", ramp((22.0 - depth) / 14.0)),
                (
                    "size",
                    ramp((area - 8.0) / 50.0) * ramp((900.0 - area) / 500.0),
                ),
            ]
        };
        let score = |fits: &[(&str, f64)]| fits.iter().map(|f| f.1).product::<f64>();
        let best = basins(grid, salt)
            .into_iter()
            .map(|lake| (fits(&lake), lake))
            .max_by(|a, b| score(&a.0).total_cmp(&score(&b.0)));
        let (fits, mut cells) = best.unwrap_or_default();
        if score(&fits) < LEAST {
            cells.clear();
        }
        let count = cells.len().max(1) as f64;
        let sum = cells.iter().map(|&c| grid.place(c));
        let (x, y) = sum.fold((0.0, 0.0), |s, p| (s.0 + p.0, s.1 + p.1));
        PinkLake {
            area: area(&cells),
            verdict: Verdict {
                kind: PINK_LAKE,
                at: (!cells.is_empty()).then_some([x / count, y / count]),
                fits,
            },
            cells,
        }
    }
}

/// Dunes with lagoons, in one place of the world: a hot and rainy coast, down the
/// wind of the mouth of a large river that brings the sand.
#[derive(Default)]
pub struct Lagoons {
    /// Centre: east and north.
    pub at: [f64; 2],
    /// In square kilometres. 0 in a world without such a coast.
    pub area: f64,
    /// Where the wind blows to, of length 1.
    pub wind: [f64; 2],
    /// Share of the dunes in each cell, from 0 to 1.
    pub part: Vec<f64>,
}

/// What decides the place of the lagoons.
pub struct Coast<'a> {
    pub seed: u64,
    pub grid: &'a Grid,
    pub z: &'a [f64],
    pub flow: &'a Flow,
    /// Mean temperature at the ground, and rain of the summer and of the winter as
    /// annual rates in metres.
    pub temp: &'a [f64],
    pub rain: &'a [Vec<f64>; 2],
    /// Influence of the sea.
    pub maritime: &'a [f64],
    pub wind: &'a [[f64; 2]],
    /// Lakes, sand seas and tablelands.
    pub taken: &'a [bool],
}

impl Lagoons {
    pub fn new(coast: &Coast) -> Self {
        /// Wished area, in square kilometres.
        const AREA: f64 = 300.0;
        /// Half extent along the coast and way inland that they lean to.
        const LONG: f64 = 17000.0;
        const DEEP: f64 = 11000.0;
        /// Way over which a mouth gives sand, and river that gives much, in m3/s.
        const NEAR: f64 = 45000.0;
        const LARGE: f64 = 150.0;
        let Coast {
            seed,
            grid,
            z,
            flow,
            temp,
            rain,
            maritime,
            wind,
            taken,
        } = *coast;
        let n = grid.cells();
        let sea = &flow.routes.sea;
        let mean = |c: usize| (rain[0][c] + rain[1][c]) / 2.0;
        let fits = each(n, |c| {
            !sea[c] && !taken[c] && z[c] < 60.0 && temp[c] > 20.0 && (0.6..2.6).contains(&mean(c))
        });
        // Way from the sea.
        let inland = |c: usize| -45000.0 * maritime[c].max(1e-6).ln();
        let mouths: Vec<usize> = (0..n)
            .filter(|&c| !sea[c] && flow.q[c] > 15.0 * YEAR && flow.next(c).is_some_and(|k| sea[k]))
            .collect();
        let beach: Vec<usize> = grid
            .core()
            .filter(|&c| fits[c] && c % 3 == 0 && grid.sides(c).any(|(_, k)| sea[k]))
            .collect();
        let wide = (LONG / grid.h) as isize;
        let around = |c: usize| {
            (-wide..=wide)
                .step_by(2)
                .flat_map(move |y| (-wide..=wide).step_by(2).map(move |x| (y, x)))
                .filter(|(y, x)| y * y + x * x <= wide * wide)
                .filter_map(move |side| grid.near(c / grid.cols, c % grid.cols, side))
        };
        let score = each(beach.len(), |b| {
            let c = beach[b];
            let cells = around(c)
                .filter(|&k| fits[k] && inland(k) < 1.5 * DEEP)
                .count();
            let room = (4.0 * cells as f64 * grid.h * grid.h / 1e6 / AREA).min(1.3);
            let (x, y) = grid.place(c);
            // The sand of a river goes along the shore, down the wind.
            let sand = mouths.iter().map(|&m| {
                let (east, north) = grid.place(m);
                let way = (x - east, y - north);
                let far = way.0.hypot(way.1);
                let along = (way.0 * wind[c][0] + way.1 * wind[c][1]) / far.max(1.0);
                let river = (flow.q[m] / YEAR / LARGE).min(1.0).sqrt();
                river * (-far / NEAR).exp() * (0.4 + 0.6 * along.max(0.0))
            });
            // Wind from the land would blow the sand away.
            let blow = around(c).filter(|&k| sea[k]).fold((0.0, 0.0), |s, k| {
                let (east, north) = grid.place(k);
                (s.0 + x - east, s.1 + y - north)
            });
            let long = blow.0.hypot(blow.1).max(1.0);
            let ashore = (blow.0 * wind[c][0] + blow.1 * wind[c][1]) / long;
            // Rain fills the lagoons in one season and the wind blows in the other.
            let seasons = (rain[0][c] - rain[1][c]).abs() / mean(c);
            let sky = zones::bump(mean(c), 1.3, 0.6) * (0.4 + seasons.min(1.0));
            sky * room * room * (0.2 + sand.fold(0.0, f64::max)) * (1.2 + ashore)
        });
        let Some(best) = (0..beach.len()).max_by(|&a, &b| score[a].total_cmp(&score[b])) else {
            return Lagoons {
                part: vec![0.0; n],
                ..Default::default()
            };
        };
        let centre = beach[best];
        let (x, y) = grid.place(centre);
        let patch = grid.noise(seed, 194, 9000.0);
        let cost = each(n, |c| {
            if !fits[c] {
                return f64::INFINITY;
            }
            let (east, north) = grid.place(c);
            let far = (east - x).hypot(north - y) / LONG;
            far.hypot(inland(c) / DEEP) + 0.35 * patch[c]
        });
        let mut ranks: Vec<f64> = cost.iter().copied().filter(|v| *v < 1.6).collect();
        ranks.sort_unstable_by(f64::total_cmp);
        let most = (AREA * 1e6 / grid.h / grid.h) as usize;
        let limit = ranks.get(most).or(ranks.last()).copied().unwrap_or(0.0);
        let mut part = each(n, |c| ((limit - cost[c]) / 0.12).clamp(0.0, 1.0));
        // One piece, without scraps along the coast.
        let mut pieces = basins(grid, &each(n, |c| part[c] > 0.0));
        pieces.sort_by_key(|piece| std::cmp::Reverse(piece.len()));
        for &c in pieces.iter().skip(1).flatten() {
            part[c] = 0.0;
        }
        let inside = pieces.into_iter().next().unwrap_or_default();
        let mean = |f: &dyn Fn(usize) -> f64| {
            inside.iter().map(|&c| f(c)).sum::<f64>() / inside.len().max(1) as f64
        };
        let blow = [mean(&|c| wind[c][0]), mean(&|c| wind[c][1])];
        let long = blow[0].hypot(blow[1]).max(1e-9);
        Lagoons {
            at: [mean(&|c| grid.place(c).0), mean(&|c| grid.place(c).1)],
            area: inside.len() as f64 * grid.h * grid.h / 1e6,
            wind: blow.map(|v| v / long),
            part,
        }
    }

    /// Mean depth of the sand in a cell of the simulation.
    pub fn depth(&self, c: usize) -> f64 {
        0.45 * HEIGHT * self.part[c]
    }
}

/// Height of the dunes.
const HEIGHT: f64 = 26.0;

/// Lays the white dunes and their lagoons on the fine relief.
pub fn raise(life: &Life, relief: &mut Relief) {
    let lagoons = &life.lagoons;
    if lagoons.area == 0.0 {
        return;
    }
    let grid = relief.grid;
    let lens = Lens::new(&life.grid, grid, life.seed);
    let chains = Chains::new(life.seed);
    let [east, north] = lagoons.wind;
    // Sand, and water over it.
    let laid = each(grid.cells(), |c| {
        let at = lens.at(c);
        if lagoons.part[lens.cell(at)] == 0.0 {
            return (0.0, 0.0);
        }
        let part = life.grid.between(|k| [lagoons.part[k]], at)[0];
        let hold = ramp(part) * dunes::room(relief, c, 400.0);
        let (x, y) = grid.place(c);
        let times = (grid.h / 60.0).round() as usize;
        let step = |k: usize| grid.h * ((k as f64 + 0.5) / times as f64 - 0.5);
        let count = (times * times) as f64;
        // Sand, and cover and depth of the water.
        let (sand, wet, deep) = (0..times * times)
            .map(|k| {
                let (x, y) = (x + step(k % times), y + step(k / times));
                chains.at(x * east + y * north, y * east - x * north)
            })
            .fold((0.0, 0.0, 0.0), |(sand, wet, deep), v| {
                let under = v < LEVEL;
                (
                    sand + v / count,
                    wet + if under { 1.0 / count } else { 0.0 },
                    deep + (LEVEL - v).max(0.0),
                )
            });
        let height = HEIGHT * hold;
        // A lagoon that fills half of a cell takes it whole.
        if wet > 0.45 && hold > 0.5 {
            let deep = deep / (wet * count);
            (height * (LEVEL - deep), height * deep)
        } else {
            (height * sand, 0.0)
        }
    });
    let sand = each(laid.len(), |c| laid[c].0);
    add(&mut relief.z, &sand);
    add(&mut relief.sediment, &sand);
    add(&mut relief.sand, &sand);
    add(&mut relief.water, &each(laid.len(), |c| laid[c].1));
}

/// Biome of a cell with `part` of the dunes.
pub fn biome(before: u8, part: f64) -> u8 {
    if part > 0.0 && !LAKES.contains(&before) {
        WHITE_DUNES
    } else {
        before
    }
}

/// White dunes with a lagoon in every hollow, as the Lençóis Maranhenses in
/// Brazil: chains of low dunes that wind across the wind and join.
struct Chains {
    broad: Noise,
    fine: Noise,
    crest: Noise,
    links: Noise,
}

/// Height of the water in the hollows, for dunes of height 1.
const LEVEL: f64 = 0.28;
/// Height of the floor of the lagoons, that are shallow.
const FLOOR: f64 = LEVEL - 0.12;

impl Chains {
    fn new(seed: u64) -> Self {
        let noise = |key, width| Noise::new(seed, key, width);
        Chains {
            broad: noise(190, 2100.0),
            fine: noise(191, 800.0),
            crest: noise(192, 1500.0),
            links: noise(193, 1300.0),
        }
    }

    /// Height of the sand from 0 to about 1, for a place `along` and `across` the
    /// wind.
    fn at(&self, along: f64, across: f64) -> f64 {
        const APART: f64 = 800.0;
        let phase =
            along / APART + 0.8 * self.broad.at(along, across) + 0.32 * self.fine.at(along, across);
        // A gentle back, and a steep front down the wind.
        let t = phase.rem_euclid(1.0);
        let slope = if t < 0.74 {
            ramp(t / 0.74)
        } else {
            ramp((1.0 - t) / 0.26)
        };
        let crest = 0.72 + 0.6 * self.crest.at(along, across);
        // Low saddles part the lagoons of a hollow.
        let link = 1.0 - self.links.at(along * 0.6, across).abs() / 0.3;
        let link = 0.42 * ramp(link);
        let chain = slope * crest.clamp(0.25, 1.1);
        (chain.max(link) + 0.25 * chain.min(link)).max(FLOOR)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lagoons_fill_two_fifths_of_the_dunes() {
        let chains = Chains::new(5);
        let at = |k: usize| chains.at(40.0 * (k % 500) as f64, 40.0 * (k / 500) as f64);
        let wet = (0..250_000).filter(|&k| at(k) < LEVEL).count() as f64 / 250_000.0;
        assert!((0.33..0.47).contains(&wet), "{wet}");
    }

    #[test]
    fn the_lagoons_lie_once_on_the_coast_that_a_river_feeds() {
        let grid = Grid {
            rows: 120,
            cols: 200,
            h: 1000.0,
            pad: 0,
        };
        let n = grid.cells();
        // A plain with the sea in the south, and a valley that ends in its east.
        let z = grid.each(|i, j| {
            if !(30..116).contains(&i) || !(4..196).contains(&j) {
                -20.0
            } else {
                2.0 + 0.1 * (i - 30) as f64 + 0.3 * (j as f64 - 150.0).abs()
            }
        });
        let flow = Flow::balanced(&grid, &z, &vec![0.4; n], |_| 0.0);
        let maritime = each(n, |c| {
            let far = (c / grid.cols).saturating_sub(29) as f64;
            (-far / 45.0).exp()
        });
        let place = |summer: f64| {
            Lagoons::new(&Coast {
                seed: 3,
                grid: &grid,
                z: &z,
                flow: &flow,
                temp: &vec![26.0; n],
                rain: &[vec![summer; n], vec![0.6; n]],
                maritime: &maritime,
                wind: &vec![[-0.8, 0.6]; n],
                taken: &vec![false; n],
            })
        };
        let found = place(1.8);
        let inside = each(n, |c| found.part[c] > 0.0);
        assert_eq!(basins(&grid, &inside).len(), 1);
        assert!((200.0..=310.0).contains(&found.area), "{}", found.area);
        // Down the wind of the river, and near the sea.
        assert!(
            found.at[0] < 150_000.0 && found.at[1] < 50_000.0,
            "{:?}",
            found.at
        );
        // A desert has none.
        assert_eq!(place(0.1).area, 0.0);
    }

    #[test]
    fn one_warm_and_shallow_salt_lake_is_pink() {
        let grid = Grid {
            rows: 40,
            cols: 40,
            h: 1000.0,
            pad: 0,
        };
        // Two bowls of the same size in a plateau: the northern one is deep.
        let z = grid.each(|i, j| {
            if grid.is_edge(i, j) {
                return -50.0;
            }
            let bowl = |y: f64, deep: f64| {
                let far = (i as f64 - y).hypot(j as f64 - 20.0);
                deep * ((7.0 - far) / 2.0).clamp(0.0, 1.0)
            };
            300.0 - bowl(10.0, 8.0) - bowl(28.0, 90.0)
        });
        let n = grid.cells();
        let flow = Flow::balanced(&grid, &z, &vec![0.4; n], |_| 0.5);
        let salt = flow.routes.lake.clone();
        let made = |temp: f64| {
            let land = Land {
                seed: 1,
                grid: &grid,
                kind: &vec![0; n],
                z: &z,
                flow: &flow,
                pool: &salt,
                temp: &vec![temp; n],
                rain: &vec![0.3; n],
                maritime: &vec![0.2; n],
                lava: &vec![0.0; n],
                taken: &vec![false; n],
            };
            PinkLake::new(&land, &salt)
        };
        let lake = made(24.0);
        assert!(lake.area > 50.0);
        assert!(lake.cells.iter().all(|c| c / grid.cols < 20));
        let cold = made(6.0);
        assert!(cold.cells.is_empty() && cold.verdict.at.is_none());
    }
}
