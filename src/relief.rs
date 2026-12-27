//! Valleys and slopes that the simulation is too coarse to hold, carved over
//! the whole map once its history is over. Heights in metres above the sea.

use crate::flood::{basins, ocean};
use crate::geology;
use crate::grid::{Grid, add, each, ramp, side, update};
use crate::hollows::Marsh;
use crate::landforms::{self, Mark};
use crate::life::Life;
use crate::niches;
use crate::noise::Noise;
use crate::progress;
use crate::reefs::{self, Reefs};
use crate::rivers::{Flow, Routes};
use crate::rock::{self, Column};
use crate::shores;
use crate::slopes::{Slopes, gravity};
use crate::tables::Site;
use crate::world::{World, YEAR, level_bed};
use crate::{beaches, coast, fjords, ranges};

/// Rounds of erosion, and the epochs each one stands for.
const ROUNDS: usize = 8;
const EPOCHS: f64 = 2.0;
/// Smallest basin of the simulation that the fine relief keeps, in m2. Smaller
/// ones come from the roughness of its grid.
const BASIN: f64 = 4.0e6;
/// Smallest lake of the fine relief, in m2.
const POND: f64 = 4.0e5;
/// Side of the regions that keep their mean height, in metres.
const REGION: f64 = 8000.0;
/// Largest shift of the ground sideways, in cells of the simulation. Straight
/// lines of its grid would show otherwise.
const SHIFT: f64 = 0.6;
/// How much the steepness of mountains and hills changes within a kilometre or two.
const UNEVEN: f64 = 0.45;

pub struct Relief {
    pub grid: Grid,
    pub z: Vec<f64>,
    pub sediment: Vec<f64>,
    pub rock: Vec<u8>,
    pub sea: Vec<bool>,
    /// Depth of the lakes.
    pub water: Vec<f64>,
    /// Depth of the ice over the ground.
    pub ice: Vec<f64>,
    /// Whether that ice flows down a valley.
    pub glacier: Vec<bool>,
    /// Depth of the sand of the dunes, part of the sediment. `dunes::raise` lays it.
    pub sand: Vec<f64>,
    /// `reefs::raise` grows them.
    pub reefs: Reefs,
    /// Sand beaches. `beaches::lay` finds them.
    pub beach: Vec<bool>,

    /// Ground of the inland delta. Empty in a world without it.
    pub marsh: Vec<Marsh>,
    /// Water running through each cell, in m3/s.
    pub flow: Vec<f64>,
    /// Waterfalls: east, north, height in metres and flow in m3/s.
    pub falls: Vec<[f64; 4]>,
}

/// Where each fine cell reads the simulation.
pub(crate) struct Lens<'a> {
    from: &'a Grid,
    grid: Grid,
    shift: [Noise; 2],
}

impl<'a> Lens<'a> {
    pub(crate) fn new(from: &'a Grid, grid: Grid, seed: u64) -> Self {
        Lens {
            from,
            grid,
            shift: [170, 171].map(|key| Noise::new(seed, key, 3300.0)),
        }
    }

    fn moved(&self, x: f64, y: f64) -> (f64, f64) {
        let reach = SHIFT * self.from.h;
        (
            x + reach * self.shift[0].at(x, y),
            y + reach * self.shift[1].at(x, y),
        )
    }

    /// Place in the simulation, in its cells from the corner.
    pub(crate) fn at(&self, c: usize) -> (f64, f64) {
        let (x, y) = self.grid.place(c);
        let (x, y) = self.moved(x, y);
        let pad = self.from.pad as f64;
        (x / self.from.h + pad, y / self.from.h + pad)
    }

    /// That place in metres.
    pub(crate) fn metres(&self, c: usize) -> [f64; 2] {
        self.scale(self.at(c))
    }

    fn scale(&self, (x, y): (f64, f64)) -> [f64; 2] {
        [x, y].map(|v| (v - self.from.pad as f64) * self.from.h)
    }

    /// Cell of the simulation around that place.
    pub(crate) fn cell(&self, (x, y): (f64, f64)) -> usize {
        let (i, j) = (y.max(0.0) as usize, x.max(0.0) as usize);
        i.min(self.from.rows - 1) * self.from.cols + j.min(self.from.cols - 1)
    }

    /// The fine cell that reads a place of the simulation.
    pub(crate) fn back(&self, x: f64, y: f64) -> usize {
        let mut at = (x, y);
        for _ in 0..3 {
            let there = self.moved(at.0, at.1);
            at = (at.0 + x - there.0, at.1 + y - there.1);
        }
        let index = |v: f64, n: usize| {
            ((v / self.grid.h + self.grid.pad as f64).max(0.0) as usize).min(n - 1)
        };
        index(at.1, self.grid.rows) * self.grid.cols + index(at.0, self.grid.cols)
    }
}

/// Cubic spline that passes near the values, with no trace of their grid.
fn spline(grid: &Grid, v: &[f64], (x, y): (f64, f64)) -> f64 {
    let split = |v: f64| {
        let (low, t) = ((v - 0.5).floor(), (v - 0.5) - (v - 0.5).floor());
        let s = 1.0 - t;
        let shares = [
            s * s * s / 6.0,
            (4.0 - 6.0 * t * t + 3.0 * t * t * t) / 6.0,
            (4.0 - 6.0 * s * s + 3.0 * s * s * s) / 6.0,
            t * t * t / 6.0,
        ];
        (low as isize - 1, shares)
    };
    let ((j, across), (i, up)) = (split(x), split(y));
    let clamp = |k: isize, n: usize| k.clamp(0, n as isize - 1) as usize;
    let mut sum = 0.0;
    for (a, up) in up.iter().enumerate() {
        let row = clamp(i + a as isize, grid.rows) * grid.cols;
        for (b, across) in across.iter().enumerate() {
            sum += up * across * v[row + clamp(j + b as isize, grid.cols)];
        }
    }
    sum
}

/// Highest bed of the rivers of the simulation. They have carved their valleys
/// for the whole run, so the fine relief keeps their course and their level.
/// Infinite elsewhere.
fn beds(lens: &Lens, z: &[f64], flow: &Flow, still: &[bool]) -> Vec<f64> {
    let from = lens.from;
    let routes = &flow.routes;
    let mut bed = vec![f64::INFINITY; lens.grid.cells()];
    let level = |c: usize| {
        if routes.sea[c] {
            -1.0
        } else {
            z[c] + routes.depth[c]
        }
    };
    let next = |c: usize| flow.next(c).unwrap_or(c);
    let river = |c: usize| !routes.sea[c] && flow.q[c] > YEAR;
    let middle = |a: (f64, f64), b: (f64, f64)| ((a.0 + b.0) / 2.0, (a.1 + b.1) / 2.0);
    let mut fed = vec![false; from.cells()];
    for c in (0..from.cells()).filter(|&c| river(c)) {
        fed[next(c)] = true;
    }
    for c in (0..from.cells()).filter(|&c| river(c)) {
        // Curves join the middles of the steps, and lean on the cells between.
        let (b, d) = (next(c), next(next(c)));
        let mut curves = vec![(c, b, d)];
        if !fed[c] {
            curves.push((c, c, b));
        }
        for (a, b, d) in curves {
            // Still water has no bed. The lake finds its own floor.
            if still[b] && (still[a] || still[d]) {
                continue;
            }
            let (pa, pb, pd) = (from.place(a), from.place(b), from.place(d));
            let (start, end) = (middle(pa, pb), middle(pb, pd));
            let (high, low) = ((level(a) + level(b)) / 2.0, (level(b) + level(d)) / 2.0);
            let steps = 4 * (from.h / lens.grid.h) as usize;
            for k in 0..=steps {
                let t = k as f64 / steps as f64;
                let (one, two) = (
                    (
                        start.0 + (pb.0 - start.0) * t,
                        start.1 + (pb.1 - start.1) * t,
                    ),
                    (pb.0 + (end.0 - pb.0) * t, pb.1 + (end.1 - pb.1) * t),
                );
                let (x, y) = (one.0 + (two.0 - one.0) * t, one.1 + (two.1 - one.1) * t);
                let k = lens.back(x, y);
                bed[k] = bed[k].min(high + (low - high) * t);
            }
        }
    }
    bed
}

impl Relief {
    /// Cells of the level `cell`, as in `Settings`.
    pub fn new(world: &World, cell: u32, life: &Life) -> Self {
        let towers = &life.towers;
        let from = &world.grid;
        let times = (from.h / side(cell)) as usize;
        assert!(
            times > 1 && (15..=17).contains(&cell),
            "fine cells of level 15 to 17, smaller than those of the simulation"
        );
        let grid = from.finer(times);
        let n = grid.cells();
        let seed = world.seed;
        let lens = Lens::new(from, grid, seed);
        let waters = world.waters();
        let still = &waters.flow.routes.lake;
        let above = &waters.z;
        let mut hollow = vec![false; from.cells()];
        let wide = basins(from, &Routes::new(from, above).lake);
        for c in wide
            .into_iter()
            .filter(|b| b.len() as f64 * from.h * from.h >= BASIN)
            .flatten()
        {
            hollow[c] = true;
        }
        let still = each(from.cells(), |c| still[c] && hollow[c]);
        // The arms of the ring lake are narrower than the cells of the simulation.
        for c in (0..from.cells()).filter(|&c| world.hollows.drowns(from, c)) {
            hollow[c] = true;
        }
        let mut bed = beds(&lens, above, &waters.flow, &still);

        // Small relief is as rough as the land around it. Plains stay flat.
        let rough = from.each(|i, j| {
            let c = i * from.cols + j;
            let (low, high) = from
                .sides(c)
                .fold((above[c], above[c]), |(low, high), (_, k)| {
                    (low.min(above[k]), high.max(above[k]))
                });
            // The floor of a lake is smooth.
            let most = if hollow[c] { 0.005 } else { 1.0 };
            ((high - low) / 120.0).max(0.04).min(most)
        });
        let hills = [2200.0, 1100.0, 550.0].map(|w| (w, Noise::new(seed, 172 + w as u64, w)));
        let hollows = &world.hollows;
        let start = each(n, |c| {
            let at = lens.at(c);
            let own = grid.place(c);
            let (x, y) = own;
            let z = spline(from, above, at);
            // The wonders of the simulation have sharper edges than its cells.
            let z = if hollows.list.is_empty() {
                z
            } else {
                let old = z - spline(from, &hollows.change, at);
                hollows.fine(from, at, own, grid.h, old)
            };
            let rough = from.between(|k| [rough[k]], at)[0];
            let small: f64 = hills.iter().map(|(w, g)| 0.042 * w * g.at(x, y)).sum();
            // Hills and hollows do not move the shore.
            let (small, most) = (rough * small, 0.9 * z.abs() + 1e-9);
            let small = if small * z < 0.0 {
                most * (small / most).tanh()
            } else {
                small
            };
            let stock = from.between(|k| [(world.stock[k] + waters.silt[k]).max(0.0)], at)[0];
            (z + small, stock)
        });
        let mut z: Vec<f64> = start.iter().map(|v| v.0).collect();
        let mut stock: Vec<f64> = start.iter().map(|v| v.1).collect();
        drop(start);
        // Bedrock before the glaciers and the fine erosion.
        let mut first = each(n, |c| {
            (z[c] - stock[c] + from.between(|k| [waters.cut[k]], lens.at(c))[0]) as f32
        });
        let place = |c: usize| {
            let (x, y) = grid.place(c);
            lens.moved(x, y)
        };
        let shift = SHIFT * from.h;
        let cut = fjords::carve(&grid, &mut z, &waters.troughs, shift, &place);
        update(&mut stock, |c, v| *v = (*v - cut[c]).max(0.0));
        drop(cut);
        // Cell of the simulation around each fine cell.
        let near = each(n, |c| lens.cell(lens.at(c)) as u32);
        let mut hollow = each(n, |c| {
            let k = near[c] as usize;
            hollow[k] || from.sides(k).any(|(_, k)| hollow[k])
        });
        level_hollows(&grid, &hollow, &mut z, &mut stock, &bed);
        let tables = &world.tables;
        let range: Vec<f32> = {
            let wild = |k: usize| {
                let other =
                    tables.part[k] > 0.02 || hollows.change.get(k).is_some_and(|v| *v != 0.0);
                if other { 0.0 } else { 1.0 }
            };
            // Hills are livelier in one country than in the next.
            let moods = [(562, 70000.0), (563, 26000.0)].map(|(key, w)| Noise::new(seed, key, w));
            let lively = |k: usize| {
                let (x, y) = from.place(k);
                let luck = 1.0 * moods[0].at(x, y) + 0.5 * moods[1].at(x, y);
                geology::hills(world.geology.kind[k]) * (0.9 + luck).clamp(0.25, 1.5)
            };
            let part = ranges::part(from, above, wild, lively);
            each(n, |c| from.between(|k| [part[k]], lens.at(c))[0] as f32)
        };
        // Hard rock stands steeper, and some massifs higher than others.
        let massifs = [(560, 17000.0), (561, 7000.0)].map(|(key, w)| Noise::new(seed, key, w));
        let steps = [(566, 1800.0), (567, 900.0)].map(|(key, w)| Noise::new(seed, key, w));
        let hard: Vec<f32> = each(n, |c| {
            let [ease] = from.between(|k| [world.erodibility[k]], lens.at(c));
            let (x, y) = grid.place(c);
            let luck = 0.45 * massifs[0].at(x, y) + 0.25 * massifs[1].at(x, y);
            let hard = ease.max(0.1).powf(-0.3).clamp(0.8, 1.2) * (0.9 + luck).clamp(0.5, 1.3);
            // On even slopes streams run straight along the rows and columns of cells.
            let uneven: f64 = steps.iter().map(|g| g.at(x, y)).sum();
            (hard * (1.0 + UNEVEN * uneven).clamp(0.4, 1.6)) as f32
        });
        let ranges = |z: &mut Vec<f64>, bed: &[f64], rounds: usize| {
            let still = |c: usize| hollow[c] || bed[c].is_finite();
            ranges::draw(&grid, z, &range, still, &hard, rounds, |z| {
                run_off(world, &lens, &waters.climate, z, &near)
            });
        };
        progress::at(0.05, "mountain ranges");
        ranges(&mut z, &bed, ranges::FIRST);
        let area = {
            let flow = run_off(world, &lens, &waters.climate, &z, &near);
            each(n, |c| flow.area[c] as f32)
        };
        // Lakes keep their banks.
        let dry = each(from.cells(), |k| {
            let wet = still[k] || from.sides(k).any(|(_, k)| still[k]);
            if wet { 0.0 } else { tables.part[k] }
        });
        for (k, table) in tables.list.iter().enumerate() {
            let site = Site {
                seed,
                grid: &grid,
                top: &|c| from.between(|k| [world.table_top(k)], lens.at(c))[0],
                part: &|c| {
                    let at = lens.at(c);
                    let near = lens.cell(at);
                    if tables.which[near] as usize != k + 1 || z[c] <= 0.0 {
                        return 0.0;
                    }
                    from.between(|k| [dry[k]], at)[0]
                },
                z: &z,
                area: &area,
            };
            let carved = site.carve(table);
            // Washes stay open too, or rubble from the cliffs would dam them.
            for &(c, height) in &carved {
                let c = c as usize;
                if area[c] > table.river() {
                    bed[c] = bed[c].min(height);
                }
            }
            stand(&mut z, &mut stock, &mut first, carved);
        }

        drop(area);
        // Badlands: bare ground for the rain to cut.
        let bad = each(n, |c| {
            let [part] = from.between(|k| [life.niches[k].gullies], lens.at(c));
            if z[c] <= 5.0 || hollow[c] || bed[c].is_finite() {
                0f32
            } else {
                part as f32
            }
        });
        update(&mut stock, |c, v| *v *= 1.0 - bad[c] as f64);
        level_hollows(&grid, &hollow, &mut z, &mut stock, &bed);
        let ground = Ground::new(world, &lens, life);
        let wet = each(n, |c| {
            from.between(|k| [world.wetness(k, waters.climate.mean(k))], lens.at(c))[0]
        });
        let region = grid.across(REGION);
        let mut raised = vec![0.0; n];
        let mut ease = Vec::new();
        let slopes = Slopes {
            steep: 1.7,
            creep: 2.0,
        };
        // Bare and dry marl keeps its gullies. Tables and rivers keep their edges.
        let soft = each(n, |c| {
            if bed[c].is_finite() || z[c] <= 2.0 {
                return 0.0;
            }
            let read = |k: usize| {
                let kind = world.geology.kind[k];
                let green = if kind == geology::LOWLAND {
                    ramp(2.0 * world.roots[k])
                } else {
                    1.0
                };
                [geology::rounding(kind) * green * (1.0 - tables.part[k])]
            };
            from.between(read, lens.at(c))[0] as f32 * (1.0 - bad[c]) * (1.0 - range[c])
        });
        for round in 0..ROUNDS {
            let done = 0.18 + 0.49 * round as f64 / ROUNDS as f64;
            progress::at(done, "rivers and slopes of the fine relief");
            sink(&mut z, &mut stock, &bed);
            if round % 2 == 0 {
                ease = ground.ease(&ground.rock(&z, &stock, &first, &raised));
            }
            let before = z.clone();
            let flow = run_off(world, &lens, &waters.climate, &z, &near);
            let cut = each(n, |c| {
                let kind = world.geology.kind[near[c] as usize];
                let flow = flow.q[c] / YEAR;
                ease[c]
                    * geology::streams(kind, flow).max(bad[c] as f64)
                    * niches::gully(bad[c] as f64, flow)
            });
            wear(&grid, &mut z, &mut stock, &flow, &cut, &bed, &hollow);
            // Memory peaks here: nothing stays longer than it is used.
            drop((flow, cut));
            landforms::round(&grid, &mut z, &mut stock, &soft);
            // The plants have already shaped the land of the simulation.
            gravity(
                &grid,
                &mut z,
                &mut stock,
                &ease,
                &wet,
                0.0,
                &slopes,
                |_| 0.5,
                &mut [],
            );
            // The crust rises as it gets lighter, and regions keep their height.
            let wide = grid.coarser(region);
            let lost = wide.average(region, |c| {
                if before[c] > 0.0 {
                    before[c] - z[c]
                } else {
                    0.0
                }
            });
            let lost = grid.refine(region, &lost);
            update(&mut z, |c, v| {
                if *v > 0.0 {
                    *v += lost[c].max(0.0);
                }
            });
            update(&mut raised, |c, v| {
                if z[c] > 0.0 {
                    *v += lost[c].max(0.0);
                }
            });
        }
        drop((ease, wet, soft));
        ranges(&mut z, &bed, ranges::AGAIN);
        // No soil stays on faces.
        update(&mut stock, |c, v| *v *= 1.0 - 0.8 * range[c] as f64);
        progress::at(0.67, "tablelands, towers and canyons");
        level_hollows(&grid, &hollow, &mut z, &mut stock, &bed);
        // Rain sinks into the rock of the towers. It hardly wears them, so they come
        // after the erosion.
        {
            let area = {
                let flow = run_off(world, &lens, &waters.climate, &z, &near);
                each(n, |c| flow.area[c] as f32)
            };
            let tall = towers.raise(seed, from, &lens, &grid, &z, &area);
            let mut tower = vec![false; n];
            for &(c, _) in &tall {
                tower[c as usize] = true;
            }
            stand(&mut z, &mut stock, &mut first, tall);
            let river = |c: usize| bed[c].is_finite();
            let place = |c: usize| lens.metres(c);
            let valley = life.valley.carve(from, &grid, place, &z, &area, river);
            for &(c, _) in &valley {
                tower[c as usize] = true;
            }
            stand(&mut z, &mut stock, &mut first, valley);
            level_hollows(&grid, &hollow, &mut z, &mut stock, &bed);
            let shield = |k: usize| {
                let is = world.geology.kind[k] == geology::SHIELD;
                [is as u8 as f64 * (1.0 - tables.part[k]), world.lat[k]]
            };
            let spot = |c: usize| {
                let [shield, lat] = from.between(shield, lens.at(c));
                landforms::Spot { shield, lat }
            };
            // Small streams may move aside.
            let free = |c: usize| !hollow[c] && !bed[c].is_finite() && !tower[c] && area[c] < 4.0e7;
            let hill = niches::remnants(seed);
            let hills = (0..n).filter(|&c| bad[c] > 0.0 && free(c));
            let hills = hills.map(|c| {
                let (x, y) = grid.place(c);
                // Lower towards the streams, which have washed them away.
                let far = 1.0 - (area[c] as f64 / 4.0e7).sqrt();
                (c as u32, z[c] + bad[c] as f64 * far * hill(x, y))
            });
            let hills = hills.collect();
            stand(&mut z, &mut stock, &mut first, hills);
            for mark in [Mark::Dome, Mark::Hollow] {
                let new = landforms::marks(mark, seed, &grid, &z, spot, free);
                stand(&mut z, &mut stock, &mut first, new);
                if mark == Mark::Dome {
                    level_hollows(&grid, &hollow, &mut z, &mut stock, &bed);
                }
            }
            // Erosion has worn the young craters, and may have cut the banks of the ring lake.
            let new = hollows.renew(&grid, place, &z);
            stand(&mut z, &mut stock, &mut first, new);
            update(&mut hollow, |c, v| *v = *v && !hollows.dry(place(c)));
            level_hollows(&grid, &hollow, &mut z, &mut stock, &bed);
            let new = life.meteor.dig(&grid, &z);
            stand(&mut z, &mut stock, &mut first, new);
        }
        {
            progress::at(0.85, "sea cliffs");
            let sea = ocean(&grid, &z);
            let around = beaches::embrace(&grid, &sea);
            let ease = ground.ease(&ground.rock(&z, &stock, &first, &raised));
            let force = |c: usize| {
                let read = |k: usize| [world.waves[k], reefs::warmth(world.temp[k])];
                let [waves, warm] = from.between(read, lens.at(c));
                waves * beaches::exposure(around[c], 0.6 * warm)
            };
            for (c, floor) in coast::cliffs(&grid, &z, &sea, force, &ease) {
                z[c] = floor;
                stock[c] = 0.0;
            }
        }
        // Mud fills the ponds, or dry basins would be speckled with them. The second
        // time, those that the first left in the deepest spots. Around the meteor crater, all.
        for _ in 0..2 {
            let routes = run_off(world, &lens, &waters.climate, &z, &near).routes;
            for pond in basins(&grid, &routes.lake) {
                let dry = |c: &usize| life.meteor.dry(lens.metres(*c));
                if pond.len() as f64 * grid.h * grid.h < POND || pond.iter().all(dry) {
                    for c in pond {
                        stock[c] += routes.depth[c];
                        z[c] += routes.depth[c];
                    }
                }
            }
        }
        let flow = run_off(world, &lens, &waters.climate, &z, &near);
        for (c, height) in shores::deltas(&grid, &z, &flow) {
            stock[c] += (height - z[c]).max(0.0);
            z[c] = height;
        }
        drop(flow);
        let rock = ground.rock(&z, &stock, &first, &raised);
        let flow = run_off(world, &lens, &waters.climate, &z, &near);
        let falls = falls(&grid, &z, &flow);
        let Routes { sea, depth, .. } = flow.routes;
        let mut ice = fjords::cover(&grid, &z, &sea, &waters.glaciers, shift, &place);
        let tongue: Vec<f32> = each(n, |c| ice[c] as f32);
        // Ice sheets are smooth on top, and fill the valleys under them.
        let sheet = &world.ice.depth;
        let top = each(from.cells(), |k| above[k] + sheet[k]);
        update(&mut ice, |c, v| {
            let at = lens.at(c);
            let [depth] = from.between(|k| [sheet[k]], at);
            if !sea[c] && depth > 1.0 {
                *v = v.max((spline(from, &top, at) - z[c]).clamp(0.0, 1.8 * depth));
            }
        });
        Relief {
            flow: each(n, |c| if sea[c] { 0.0 } else { flow.q[c] / YEAR }),
            sea,
            falls,
            grid,
            z,
            sediment: stock,
            sand: vec![0.0; n],
            reefs: Reefs::default(),
            beach: vec![false; n],
            marsh: Vec::new(),

            rock,
            water: depth,
            glacier: each(n, |c| tongue[c] > 0.0 && tongue[c] >= ice[c] as f32),
            ice,
        }
    }
}

/// Places where a stream falls down a wall.
fn falls(grid: &Grid, z: &[f64], flow: &Flow) -> Vec<[f64; 4]> {
    /// Least flow in m3/s, least fall of a cell, and least height.
    const LEAST: f64 = 0.2;
    const STEEP: f64 = 0.35;
    const HEIGHT: f64 = 80.0;
    /// A wall is no wider than this. Longer descents are rapids between falls.
    const WALL: f64 = 700.0;
    let routes = &flow.routes;
    let next = |c: usize| {
        flow.next(c)
            .filter(|_| !routes.sea[c] && flow.q[c] > LEAST * YEAR)
    };
    let away = |a: usize, b: usize| {
        let (a, b) = (grid.place(a), grid.place(b));
        (a.0 - b.0).hypot(a.1 - b.1)
    };
    // Drop to the next water, where it is steep enough.
    let drop = |c: usize| {
        let to = next(c)?;

        let level = |c: usize| (z[c] + routes.depth[c]).max(0.0);
        let fall = level(c) - level(to);
        (fall > STEEP * away(c, to)).then_some((to, fall))
    };
    let mut inside = vec![false; z.len()];
    let mut list = Vec::new();
    // From the highest water down, so each wall is met by its top.
    for &c in &flow.order {
        let c = c as usize;
        if inside[c] {
            continue;
        }
        let (mut at, mut height) = (c, 0.0);
        while let Some((to, fall)) = drop(at).filter(|v| away(c, v.0) < WALL) {
            height += fall;
            at = to;
            inside[at] = true;
        }
        if height > HEIGHT && !grid.is_padding(c) {
            let (x, y) = grid.place(c);
            list.push([x, y, height, flow.q[c] / YEAR]);
        }
    }
    list
}

/// Gives cells their `new` height. Rock that stands higher carries no old sediment,
/// and the layers laid down during the run are gone.
fn stand(z: &mut [f64], stock: &mut [f64], first: &mut [f32], new: Vec<(u32, f64)>) {
    for (c, height) in new {
        let c = c as usize;
        stock[c] = match height - z[c] {
            more if more > 0.0 => stock[c] * (1.0 - more / 25.0).max(0.0),
            more => (stock[c] + more).clamp(0.0, stock[c]),
        };
        z[c] = height;
        first[c] = f32::INFINITY;
    }
}

/// The small hills and the slides leave hollows that no lake or basin of the
/// simulation explains. Old sediment fills them.
fn level_hollows(grid: &Grid, hollow: &[bool], z: &mut [f64], stock: &mut [f64], bed: &[f64]) {
    sink(z, stock, bed);
    let routes = Routes::new(grid, z);
    let fill = each(z.len(), |c| {
        if routes.depth[c] > 0.0 && !hollow[c] {
            routes.depth[c]
        } else {
            0.0
        }
    });
    add(stock, &fill);
    add(z, &fill);
}

/// Lower the ground to the beds of the big rivers.
fn sink(z: &mut [f64], stock: &mut [f64], bed: &[f64]) {
    update(stock, |c, v| *v = (*v - (z[c] - bed[c]).max(0.0)).max(0.0));
    update(z, |c, v| *v = v.min(bed[c]));
}

/// The rock under the fine relief.
struct Ground<'a> {
    world: &'a World,
    lens: &'a Lens<'a>,
    life: &'a Life,
    /// Column values of the simulation, and the rock laid down during the run.
    columns: Vec<[f64; 7]>,
    laid: Vec<f64>,
}

impl<'a> Ground<'a> {
    fn new(world: &'a World, lens: &'a Lens, life: &'a Life) -> Self {
        let caps = world.beds.caps();
        let cells = world.z.len();
        Ground {
            columns: each(cells, |c| {
                let v = world.column(c, caps[c]);
                [v.before, v.datum, v.folds, v.cap, v.hot, v.base, v.warp]
            }),
            laid: each(cells, |c| world.beds.thickness(c)),
            world,
            lens,
            life,
        }
    }

    /// `first` is the bedrock before the fine erosion, `raised` how much the
    /// crust has risen since.
    fn rock(&self, z: &[f64], stock: &[f64], first: &[f32], raised: &[f64]) -> Vec<u8> {
        let (world, lens) = (self.world, self.lens);
        each(z.len(), |c| {
            let at = lens.at(c);
            let k = lens.cell(at);
            let bed = z[c] - stock[c] - raised[c];
            let life = self.life;
            if let Some(rock) = life.towers.rock(lens.from, k, at, z[c] - stock[c]) {
                return rock;
            }
            if let Some(rock) = world.hollows.rock(lens.from, k, at, z[c] - stock[c]) {
                return rock;
            }
            let [x, y] = lens.scale(at);
            if life.valley.holds(x, y) {
                return rock::GRANITE;
            }
            if let Some(rock) = world.beds.top[k].rock
                && first[c] as f64 - bed < self.laid[k]
            {
                return geology::young(world.geology.kind[k], rock);
            }
            let [before, datum, folds, cap, hot, base, warp] =
                lens.from.between(|k| self.columns[k], at);
            let column = Column {
                before,
                datum,
                folds,
                cap,
                hot,
                base,
                level: world.level,
                kind: world.geology.kind[k],
                warp,

                table: world.tables.style(k).and_then(|style| {
                    let read = |k: usize| [world.tables.part[k], world.table_top(k)];
                    let [part, top] = lens.from.between(read, at);
                    (part > 0.05).then_some((style, top))
                }),
            };
            world.layers.at(lens.grid.place(c), bed, &column)
        })
    }

    /// Ease of wearing.
    fn ease(&self, rock: &[u8]) -> Vec<f64> {
        let (world, lens) = (self.world, self.lens);
        each(rock.len(), |c| {
            let at = lens.at(c);
            let [weathered, broad] = lens
                .from
                .between(|k| [world.weathered[k], world.background[k].0], at);
            rock::ease(rock::physical(rock[c], weathered).0, broad)
        })
    }
}

/// Water over the fine relief.
fn run_off(
    world: &World,
    lens: &Lens,
    sky: &crate::rain::Climate,
    z: &[f64],
    near: &[u32],
) -> Flow {
    let loss = |c: usize| world.lake_loss(near[c] as usize, z[c], sky);
    Flow::fed(&lens.grid, z, |c| world.runoff[near[c] as usize], loss)
}

/// Rivers and gullies cut the ground, and lay down what they carry where they
/// slow. What reaches the sea is lost. So is what reaches the lakes of the
/// simulation, which has filled them already.
fn wear(
    grid: &Grid,
    z: &mut [f64],
    stock: &mut [f64],
    flow: &Flow,
    ease: &[f64],
    bed: &[f64],
    hollow: &[bool],
) {
    let routes = &flow.routes;
    let lake = &routes.lake;
    let power = each(z.len(), |c| {
        EPOCHS * 0.19 * (500.0 / grid.h) * (flow.q[c] / 400000.0).sqrt() * ease[c]
    });
    let mut eroded = flow.incision(grid, z, &power, 60.0);
    drop(power);
    // Big rivers already have their level.
    update(&mut eroded, |c, v| {
        if bed[c].is_finite() {
            *v = v.min((z[c] - bed[c]).max(0.0));
        }
    });
    update(stock, |c, v| *v = (*v - eroded[c]).max(0.0));
    update(z, |c, v| *v -= eroded[c]);
    let room = grid.each(|i, j| {
        let c = i * grid.cols + j;
        if lake[c] && hollow[c] {
            0.0
        } else if lake[c] {
            routes.depth[c].min(14.0)
        } else if bed[c].is_finite() {
            0.0
        } else {
            let (north, east) = grid.slopes(z, i, j);
            4.0 * (-north.hypot(east) / 0.012).exp()
        }
    });
    let mut load = eroded;
    let mut settled = vec![0.0; z.len()];
    for &c in &flow.order {
        let c = c as usize;
        settled[c] = room[c].min(load[c]);
        let passed = load[c] - settled[c];
        let way = flow.split[c];
        load[way.main as usize] += passed * (1.0 - way.share);
        if way.share > 0.0 {
            load[way.side as usize] += passed * way.share;
        }
    }
    // Lakes without outlet keep what the rivers bring.
    for c in (0..z.len()).filter(|&c| lake[c] && flow.next(c).is_none()) {
        settled[c] = load[c];
    }
    for basin in basins(grid, lake) {
        level_bed(&basin, &room, &mut settled);
    }
    update(&mut settled, |c, v| *v = v.min(room[c]));
    add(stock, &settled);
    add(z, &settled);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stream_falls_where_a_wall_crosses_it() {
        let grid = Grid {
            rows: 60,
            cols: 60,
            h: 250.0,
            pad: 0,
        };
        // A valley from a tableland down to a plain, then the sea.
        let z = grid.each(|i, j| {
            let side = 2.0 * (j as f64 - 30.0).abs();
            match i {
                _ if grid.is_edge(i, j) => -10.0,
                0..3 => -10.0,
                3..30 => 5.0 + i as f64 + side,
                _ => 400.0 + i as f64 + side,
            }
        });
        let flow = Flow::balanced(&grid, &z, &vec![1.0; grid.cells()], |_| 0.0);
        let list = falls(&grid, &z, &flow);
        let main = list.iter().max_by(|a, b| a[3].total_cmp(&b[3])).unwrap();
        assert!((main[2] - 396.0).abs() < 5.0, "{main:?}");
        assert_eq!((main[0] / 250.0) as usize, 30);
    }
}
