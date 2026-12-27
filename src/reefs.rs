//! Coral reefs, and the old volcanoes in the open sea that carry atolls. A reef
//! grows up from the seaward edge of warm and clear shallows: against the shore
//! where they are narrow, far out in front of a lagoon where they are wide, and in
//! a ring where the island in the middle has sunk. Metres.

use crate::beaches::smooth;
use crate::continent::{Continent, MARGIN};
use crate::flood::{basins, connected};

use crate::grid::{Grid, each, ramp, update};
use crate::life::Life;
use crate::noise::Noise;
use crate::relief::{Lens, Relief};
use crate::rock::LIMESTONE;
use crate::zones;
use std::ops::Range;

/// Annual mean of the water in which reefs begin to grow, and where they thrive.
const COOL: f64 = 20.5;
const WARM: f64 = 23.0;
/// Share of the map, from the south, where corals live.
const SOUTH: f64 = 0.25;
/// Depth of the foot of a reef, where the light ends.
const LIGHT: f64 = 45.0;

/// Way from each cell to the nearest of those in `from`.
pub fn way(grid: &Grid, from: impl Fn(usize) -> bool + Sync + Send) -> Vec<f32> {
    let n = grid.cols;
    let mut far = each(grid.cells(), |c| if from(c) { 0.0 } else { f32::INFINITY });
    let (corner, side) = (grid.reach(0) as f32, grid.reach(1) as f32);
    // From the row that comes before, a whole row at a time, then along the row.
    let across = |row: &mut [f32], before: &[f32]| {
        for (v, near) in row.iter_mut().zip(before) {
            *v = v.min(near + side);
        }
        for (v, near) in row[1..].iter_mut().zip(before) {
            *v = v.min(near + corner);
        }
        for (v, near) in row.iter_mut().zip(&before[1..]) {
            *v = v.min(near + corner);
        }
    };
    for i in 0..grid.rows {
        let (before, rest) = far.split_at_mut(i * n);
        let row = &mut rest[..n];
        if i > 0 {
            across(row, &before[(i - 1) * n..]);
        }
        (1..n).for_each(|j| row[j] = row[j].min(row[j - 1] + side));
    }
    for i in (0..grid.rows).rev() {
        let (first, after) = far.split_at_mut((i + 1) * n);
        let row = &mut first[i * n..];
        if i + 1 < grid.rows {
            across(row, &after[..n]);
        }
        (0..n - 1)
            .rev()
            .for_each(|j| row[j] = row[j].min(row[j + 1] + side));
    }
    far
}

/// One old volcano of the open sea.
#[derive(Clone, Copy)]
struct Peak {
    at: [f64; 2],
    /// Height above the sea. None once it has sunk.
    top: Option<f64>,
    /// Radius of its shore, and of the shallows around it.
    shore: f64,
    bank: f64,
}

impl Peak {
    fn height(&self, far: f64) -> f64 {
        if let Some(top) = self.top
            && far < self.shore
        {
            return top * (1.0 - far / self.shore).powf(1.25);
        }
        if far < self.bank {
            -(0.04 * (far - self.shore).max(0.0)).min(LIGHT - 8.0)
        } else {
            8.0 - LIGHT - 0.19 * (far - self.bank)
        }
    }
}

/// The volcanoes that a hot spot left in a warm sea, from the youngest, still an
/// island, to the oldest, all under water.
const AGES: [(Option<f64>, f64, f64); 5] = [
    (Some(1150.0), 8500.0, 9800.0),
    (Some(1300.0), 6500.0, 9500.0),
    (None, 0.0, 8000.0),
    (None, 0.0, 6200.0),
    (None, 0.0, 4800.0),
];
/// Way along the chain, and from it to other land. The youngest still grows wider.
const ALONG: [f64; 5] = [0.0, 31000.0, 53000.0, 73000.0, 91000.0];
const CLEAR: f64 = 9000.0;

/// The volcanoes of the open sea.
#[derive(Default)]
pub struct Chain {
    /// Thickness of their lava at the start, empty where no sea is warm and wide
    /// enough.
    pub lava: Vec<f64>,
    /// The one that still erupts.
    pub vent: Option<[f64; 2]>,
}

/// Raise the chain from the sea floor of `continent`.
pub fn chain(seed: u64, grid: &Grid, continent: &mut Continent, lat: &[f64]) -> Chain {
    // Chosen on the tuned grid, so that a finer one keeps the same places.
    let times = grid.detail();
    let wide = grid.coarser(times);
    let height = wide.average(times, |c| continent.height[c]);
    let lat = wide.average(times, |c| lat[c]);
    let land = way(&wide, |c| height[c] > -120.0);
    let luck = wide.noise(seed, 240, 60000.0);
    let side = |n: usize| (n - 2 * wide.pad) as f64 * wide.h;
    let (east, north) = (side(wide.cols), side(wide.rows));
    // Room around a peak, negative where it does not fit.
    let room = |[x, y]: [f64; 2], bank: f64| {
        let frame = x.min(y).min(east - x).min(north - y) - MARGIN - bank;
        if frame < 0.0 {
            return -1.0;
        }
        let index = |v: f64| (v / wide.h) as usize + wide.pad;
        let c = index(y) * wide.cols + index(x);
        if zones::sea_level(lat[c], 0.0) < WARM || y + bank > (SOUTH - 0.02) * north {
            return -1.0;
        }
        (land[c] as f64 - bank - CLEAR).min(30000.0)
    };
    let line = |ages: Range<usize>, [x, y]: [f64; 2], turn: usize| -> Vec<Peak> {
        let angle = turn as f64 * std::f64::consts::PI / 8.0;
        let middle = (ALONG[ages.start] + ALONG[ages.end - 1]) / 2.0;
        ages.enumerate()
            .map(|(k, age)| {
                let along = ALONG[age] - middle;
                // Never on a ruled line.
                let across = [2600.0, -3400.0, 3000.0, -1500.0, 3600.0][k];
                let (top, shore, bank) = AGES[age];
                Peak {
                    at: [
                        x + along * angle.cos() - across * angle.sin(),
                        y + along * angle.sin() + across * angle.cos(),
                    ],
                    top,
                    shore,
                    bank,
                }
            })
            .collect()
    };
    // The whole chain, or what is left of it in a narrow sea.
    let found = [0..5, 1..5, 1..4, 2..4, 2..3].into_iter().find_map(|ages| {
        let score = |c: usize| {
            let (x, y) = wide.place(c);
            (0..16)
                .map(|turn| {
                    let peaks = line(ages.clone(), [x, y], turn);
                    let least = peaks.iter().map(|p| room(p.at, p.bank));
                    (least.fold(f64::INFINITY, f64::min), turn)
                })
                .filter(|v| v.0 >= 0.0)
                .max_by(|a, b| a.0.total_cmp(&b.0))
                .map(|(least, turn)| (least + 9000.0 * luck[c], turn, c))
        };
        let step = wide.across(8000.0);
        let places: Vec<usize> = wide
            .core()
            .filter(|c| {
                (c / wide.cols).is_multiple_of(step) && (c % wide.cols).is_multiple_of(step)
            })
            .collect();
        each(places.len(), |k| score(places[k]))
            .into_iter()
            .flatten()
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, turn, c)| line(ages, wide.place(c).into(), turn))
    });
    let Some(peaks) = found else {
        return Chain::default();
    };
    let bend = [(241, 9000.0), (242, 3500.0)].map(|(key, w)| Noise::new(seed, key, w));
    let mut lava = vec![0f64; grid.cells()];
    update(&mut lava, |c, v| {
        let (x, y) = grid.place(c);
        let floor = continent.height[c];
        for peak in &peaks {
            let far = (x - peak.at[0]).hypot(y - peak.at[1]);
            if far > 30000.0 {
                continue;
            }
            let bent = 1.0 + 0.34 * bend[0].at(x, y) + 0.13 * bend[1].at(x, y);
            *v = v.max(peak.height(far * bent) - floor);
        }
    });
    crate::grid::add(&mut continent.height, &lava);
    let vent = peaks[0].top.filter(|v| *v == AGES[0].0.unwrap());
    Chain {
        lava,
        vent: vent.map(|_| peaks[0].at),
    }
}

impl Chain {
    /// How much a cell belongs to the chain.
    fn part(&self, c: usize) -> f64 {
        self.lava.get(c).map_or(0.0, |v| (v / 300.0).min(1.0))
    }

    /// Growth of coral in one epoch, when the sea has risen by `shift`. It keeps up
    /// with the sea, and mends what waves cut while the sea was low. `first` is the
    /// height of the cell at the start, `depth` its depth now.
    pub fn coral(&self, c: usize, shift: f64, first: f64, depth: f64) -> f64 {
        /// Most that waves leave to mend, and growth in an epoch.
        const LOST: f64 = 110.0;
        const FAST: f64 = 12.0;
        let part = self.part(c);
        let wished = 8.0 - LIGHT;
        let bank = part == 1.0 && first >= wished - 1.0 && depth < LOST;
        let mend = if bank {
            (depth + wished).clamp(0.0, FAST)
        } else {
            0.0
        };
        shift * part + mend
    }
}

/// The reefs of the fine relief.
#[derive(Default)]
pub struct Reefs {
    /// 0 without coral, 1 on a reef, 2 on an islet of coral sand.
    pub part: Vec<u8>,
    /// Atolls: east, north and area in km2, lagoon included.
    pub atolls: Vec<[f64; 3]>,
    /// Centre of the blue hole.
    pub hole: Option<[f64; 2]>,
}

/// Depth of a blue hole, and half its width. As deep as the one of Belize and
/// twice as wide, or the cells would not show it.
const DEEP: f64 = 125.0;
const HOLE: f64 = 320.0;

/// Grow the reefs on the fine relief.
pub fn raise(life: &Life, relief: &mut Relief) {
    let grid = relief.grid;
    let n = grid.cells();
    // Without its roughness, or each bump would have its reef.
    let floor = smooth(&grid, |c| relief.z[c].clamp(-160.0, 4.0), 1000.0, 1100.0);
    let noise = |key, width| Noise::new(life.seed, key, width);
    let home = home(life.seed, &grid);
    let [light, bodies, passes, islets, heads] = [
        (243, 7000.0),
        (245, 3000.0),
        (246, 5200.0),
        (247, 1700.0),
        (248, 900.0),
    ]
    .map(|(key, width)| noise(key, width));
    let sea = &relief.sea;
    let deep = each(n, |c| {
        let (x, y) = grid.place(c);
        sea[c] && (floor[c] as f64) < -(LIGHT + 9.0 * light.at(x, y))
    });
    // Hollows inside the shallows have no waves, and reefs need them.
    let deep = connected(&grid, &deep);
    let edge = way(&grid, |c| deep[c]);
    let shore = way(&grid, |c| !sea[c]);
    let mud = mud(relief);
    let lens = Lens::new(&life.grid, grid, life.seed);
    let shallow = each(n, |c| sea[c] && !deep[c]);
    // How well coral grows, from 0 to 1.
    let vigour = each(n, |c| {
        if !sea[c] || edge[c] > 6000.0 && shore[c] > 6000.0 && !shallow[c] {
            return 0f32;
        }
        let [temp] = life.grid.between(|k| [life.sky[k].temp], lens.at(c));
        let warm = warmth(temp);
        let (x, y) = grid.place(c);
        // Whole stretches of coast have none. Far from land the water is clear.
        let far = ramp((shore[c] as f64 - 5000.0) / 5000.0);
        let (luck, south) = home(x, y);
        (warm * south * (1.0 - mud[c] as f64) * (far + (1.0 - far) * luck)) as f32
    });

    // The reef itself, one to three cells wide.
    let crest = each(n, |c| {
        if !shallow[c] || vigour[c] < 0.4 {
            return false;
        }
        let (x, y) = grid.place(c);
        let wide = 420.0 + 260.0 * bodies.at(x, y);
        let open = passes.at(x, y) > 0.62;
        (edge[c] as f64) <= wide.max(grid.h) && !open
    });
    let near = way(&grid, |c| crest[c]);
    let islands = Banks::new(&grid, &shallow, &crest, &shore);
    let grown = each(n, |c| {
        let z = relief.z[c];
        let reach = near[c] as f64;
        if !sea[c] || reach > 9000.0 {
            return (z, 0);
        }
        let (x, y) = grid.place(c);
        if crest[c] {
            let high = islets.at(x, y) + 0.5 * bodies.at(x, y);
            return if high > 0.5 && shore[c] > 2500.0 {
                (1.0 + 2.0 * (high - 0.5).min(1.0), 2)
            } else {
                (z.max(-1.0 - 0.6 * bodies.at(x, y).abs()), 1)
            };
        }
        if deep[c] {
            // The front of the reef falls steeply into the sea, without the bumps of
            // the simulation.
            let clear = shore[c] > 2000.0 && reach < 5000.0;
            let bed = if clear { z.min(floor[c] as f64) } else { z };
            return (bed.max(-(6.0 + 0.3 * reach)), 0);
        }
        // Coral sand slopes from the reef into the lagoon.
        let apron = -(2.0 + 0.014 * (reach - grid.h).max(0.0));
        let ringed = islands.ringed[c];
        // Rain hollowed the middle of a bank whenever the sea was low.
        let bowl = -(3.0 + 0.016 * reach.min(shore[c] as f64)).min(34.0);
        let bed = if ringed {
            z.min(bowl).max(apron.min(bowl))
        } else {
            z.max(apron)
        };
        let head = heads.at(x, y) > 0.95 && vigour[c] > 0.5 && bed < -5.0;
        if head && reach < 5000.0 {
            (-1.5, 1)
        } else {
            (bed, 0)
        }
    });
    relief.reefs.part = grown.iter().map(|v| v.1).collect();
    for (c, &(z, part)) in grown.iter().enumerate() {
        // New ground is limestone and coral sand.
        relief.sediment[c] = (relief.sediment[c] + z - relief.z[c]).max(0.0);
        relief.z[c] = z;
        if part > 0 {
            relief.rock[c] = LIMESTONE;
            relief.sediment[c] = if part == 2 { 2.0 } else { 0.0 };
        }
        if part == 2 {
            relief.sea[c] = false;
        }
    }
    relief.reefs.atolls = islands.atolls;
    relief.reefs.hole = blue_hole(relief, &islands.inside, &near);
}

/// Stretches of coast where coral is more or less at home, and how far they are
/// inside the south of the map. Both from 0 to 1.
fn home(seed: u64, grid: &Grid) -> impl Fn(f64, f64) -> (f64, f64) + Sync {
    let broad = Noise::new(seed, 244, 30000.0);
    let north = (grid.rows - 2 * grid.pad) as f64 * grid.h;
    move |x, y| {
        let luck = broad.at(x, y);
        let edge = SOUTH - 0.02 * ramp(0.5 - luck);
        (ramp(0.55 + 0.9 * luck), ramp((edge - y / north) / 0.03))
    }
}

/// How warm water of this temperature is for corals, from 0 to 1.
pub fn warmth(temp: f64) -> f64 {
    ramp((temp - COOL) / (WARM - COOL))
}

/// How much coral stands before each shore during an epoch, from 0 to 1.
pub fn guard(
    seed: u64,
    grid: &Grid,
    shore: impl Fn(usize) -> bool + Sync + Send,
    temp: &[f64],
) -> Vec<f32> {
    let home = home(seed, grid);
    each(grid.cells(), |c| {
        if !shore(c) || temp[c] <= COOL {
            return 0.0;
        }
        let (x, y) = grid.place(c);
        let (luck, south) = home(x, y);
        (warmth(temp[c]) * luck * south) as f32
    })
}

/// How much mud and fresh water the rivers bring, from 0 to 1.
pub fn mud(relief: &Relief) -> Vec<f32> {
    let grid = &relief.grid;
    let mut mud = vec![0f32; grid.cells()];
    for c in (0..mud.len()).filter(|&c| !relief.sea[c] && relief.flow[c] > 2.0) {
        if !grid.sides(c).any(|(_, k)| relief.sea[k]) {
            continue;
        }
        let far = 1500.0 * (relief.flow[c] / 2.0).powf(0.45);
        let wide = (far / grid.h) as isize;
        for (y, x) in (-wide..=wide).flat_map(|y| (-wide..=wide).map(move |x| (y, x))) {
            if let Some(k) = grid.near(c / grid.cols, c % grid.cols, (y, x)) {
                let way = grid.h * (y as f64).hypot(x as f64) / far;
                mud[k] = mud[k].max((1.6 * (1.0 - way)).clamp(0.0, 1.0) as f32);
            }
        }
    }
    mud
}

/// Shallows that stand alone in the sea with a reef around them.
struct Banks {
    /// Cells of banks far from the mainland, with or without an island.
    ringed: Vec<bool>,
    /// Cells of atolls, which have no island left.
    inside: Vec<u32>,
    atolls: Vec<[f64; 3]>,
}

impl Banks {
    fn new(grid: &Grid, shallow: &[bool], crest: &[bool], shore: &[f32]) -> Self {
        /// Smallest atoll and largest bank, in km2.
        const LEAST: f64 = 12.0;
        const MOST: f64 = 700.0;
        let cell = grid.h * grid.h / 1e6;
        let n = grid.cells();
        let mut banks = Banks {
            ringed: vec![false; n],
            inside: vec![0; n],
            atolls: Vec::new(),
        };
        let ground = each(n, |c| shallow[c] || shore[c] == 0.0);
        for bank in basins(grid, &ground) {
            let area = bank.len() as f64 * cell;
            let reef = bank.iter().filter(|&&c| crest[c]).count();
            if !(LEAST..MOST).contains(&area) || reef == 0 {
                continue;
            }
            bank.iter().for_each(|&c| banks.ringed[c] = true);
            // Most of the way around must be reef.
            let round = 2.0 * (std::f64::consts::PI * area * 1e6).sqrt();
            let island = bank.iter().any(|&c| shore[c] == 0.0);
            if island || (reef as f64) * grid.h < 0.6 * round {
                continue;
            }
            let count = bank.len() as f64;
            let sum = bank.iter().fold((0.0, 0.0), |s, &c| {
                let (x, y) = grid.place(c);
                (s.0 + x, s.1 + y)
            });
            banks.atolls.push([sum.0 / count, sum.1 / count, area]);
            let number = banks.atolls.len() as u32;
            bank.iter().for_each(|&c| banks.inside[c] = number);
        }
        banks
    }
}

/// Open the deep round hole of a cave that fell in, in the widest lagoon of an
/// atoll. Returns its centre.
fn blue_hole(relief: &mut Relief, inside: &[u32], near: &[f32]) -> Option<[f64; 2]> {
    let grid = relief.grid;
    let atolls = &relief.reefs.atolls;
    // The one with the widest lagoon.
    let mut wide = vec![0f32; atolls.len()];
    for (c, &k) in inside.iter().enumerate().filter(|v| *v.1 > 0) {
        let wide = &mut wide[k as usize - 1];
        *wide = wide.max(near[c]);
    }
    let largest = (0..wide.len()).max_by(|&a, &b| wide[a].total_cmp(&wide[b]))?;
    let [east, north, _] = atolls[largest];
    // In the lagoon, near its middle.
    let away = |c: usize| {
        let (x, y) = grid.place(c);
        ((x - east).hypot(y - north) - 1500.0).abs()
    };
    let place = (0..inside.len())
        .filter(|&c| inside[c] == largest as u32 + 1 && near[c] > 1200.0)
        .min_by(|&a, &b| away(a).total_cmp(&away(b)))?;
    let (x, y) = grid.place(place);
    let wide = (900.0 / grid.h).ceil() as isize;
    for side in (-wide..=wide).flat_map(|i| (-wide..=wide).map(move |j| (i, j))) {
        let Some(c) = grid.near(place / grid.cols, place % grid.cols, side) else {
            continue;
        };
        let far = grid.h * (side.0 as f64).hypot(side.1 as f64);
        // Share of the cell that the hole and the ring of coral around it take.
        let share = |radius: f64| ((radius - far) / grid.h + 0.5).clamp(0.0, 1.0);
        let (hole, ring) = (share(HOLE), share(HOLE + 260.0));
        if ring == 0.0 || !relief.sea[c] {
            continue;
        }
        let around = relief.z[c] * (1.0 - ring) - 1.5 * ring;
        relief.z[c] = around * (1.0 - hole) - DEEP * hole;
        relief.rock[c] = LIMESTONE;
        relief.sediment[c] = 0.0;
        relief.reefs.part[c] = (ring > 0.5 && hole < 0.5) as u8;
    }
    Some([x, y])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_volcano_sinks_from_an_island_to_a_bank() {
        let peak = |k: usize| {
            let (top, shore, bank) = AGES[k];
            Peak {
                at: [0.0; 2],
                top,
                shore,
                bank,
            }
        };
        assert_eq!(peak(0).height(0.0), 1150.0);
        // Shallows for a lagoon around the second, and over all of the third.
        assert!(peak(1).height(0.0) > 500.0);
        assert!((-LIGHT..0.0).contains(&peak(1).height(8000.0)));
        assert!((-LIGHT..=0.0).contains(&peak(2).height(0.0)));
        for k in 0..5 {
            assert!(peak(k).height(15000.0) < -800.0);
        }
    }

    #[test]
    fn the_chain_stands_in_warm_and_open_sea() {
        let settings = crate::world::Settings {
            cell: 19,
            ..crate::world::Settings::new(42)
        };
        let world = crate::world::World::new(&settings);
        let grid = &world.grid;
        let chain = &world.chain;
        let peak = (0..grid.cells())
            .max_by(|&a, &b| chain.lava[a].total_cmp(&chain.lava[b]))
            .unwrap();
        assert!(world.z[peak] > 300.0 && chain.vent.is_some());
        assert!(zones::sea_level(world.lat[peak], 0.0) >= WARM - 1.0);
        assert!(grid.place(peak).1 < SOUTH * grid.y(grid.rows - grid.pad));
        // Coral follows the sea there, and nowhere on the mainland.
        assert_eq!(chain.coral(peak, 5.0, 900.0, -900.0), 5.0);
        assert!(chain.coral(peak, 5.0, -37.0, 60.0) > 10.0);
        let elsewhere = (0..grid.cells()).find(|&c| chain.lava[c] == 0.0);
        assert_eq!(chain.coral(elsewhere.unwrap(), 5.0, 200.0, -200.0), 0.0);
    }

    #[test]
    fn the_way_to_a_cell_grows_with_distance() {
        let grid = Grid {
            rows: 20,
            cols: 30,
            h: 250.0,
            pad: 0,
        };
        let far = way(&grid, |c| c == 10 * 30 + 10);
        assert_eq!(far[10 * 30 + 14], 1000.0);
        assert!((far[13 * 30 + 13] - 1060.66).abs() < 0.1);
    }
}
