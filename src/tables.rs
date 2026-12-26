//! Tablelands: provinces of flat beds, hard over soft. Rivers cut them into
//! canyons, then mesas and buttes, as their cliffs move back. Metres.

use crate::continent::Continent;
use crate::flood::spread;
use crate::fourier::blur;
use crate::grid::{AROUND, Grid, add, each, ramp, update};
use crate::noise::Noise;
use crate::random::Random;
use crate::rock::{CLIFF, CONGLOMERATE, GRANITE, LIMESTONE, QUARTZITE, SANDSTONE, SCHIST, SHALE};
use crate::zones;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::f64::consts::PI;

/// Provinces in one world, at most. Each world is played alone, so it holds
/// every style.
const MOST: usize = 7;
/// Uplift of a tableland per epoch, which gives its rivers something to cut.
pub const RISE: f64 = 3.0;
/// Part of the wear that these thick beds resist during the run. Rivers cut them,
/// rain hardly does.
pub const FIRM: f64 = 0.55;
/// Rise of the ground from a river to the foot of the cliffs.
const APRON: f64 = 0.007;

/// Mean height of a province before the run.
const LOW: f64 = 380.0;
const HIGH: f64 = 950.0;

struct Bed {
    rock: u8,
    thick: f64,
}

const fn bed(rock: u8, thick: f64) -> Bed {
    Bed { rock, thick }
}

/// How a province is built, from the top down, and how far its cliffs have gone
/// back.
struct Style {
    beds: &'static [Bed],
    /// Rock below the beds.
    floor: u8,
    /// Height of the beds that stood above the plain of the simulation. Those
    /// below show only where rivers cut deeper.
    above: f64,
    /// Way the highest cliffs have gone back, over ground of mean hardness.
    age: f64,
    /// Area drained by the rivers that open the beds, in m2.
    river: f32,
    /// Share of that way for each cliff below the one above.
    lag: f64,
    /// Space between the big cracks, how much easier the rock wears there, and
    /// the share of them open from the start.
    cracks: (f64, f64, f64),
}

/// Styles of the tablelands. The others belong to wonders.
const COMMON: usize = 3;
pub const TEPUI_STYLE: u8 = 3;
pub const PILLAR_STYLE: u8 = 4;

const STYLES: [Style; 5] = [
    // Buttes and mesas over a wide plain, as in Monument Valley.
    Style {
        beds: &[
            bed(CONGLOMERATE, 25.0),
            bed(CLIFF, 135.0),
            bed(SHALE, 100.0),
            bed(SANDSTONE, 60.0),
            bed(SHALE, 90.0),
            bed(LIMESTONE, 120.0),
        ],
        floor: SCHIST,
        above: 250.0,
        age: 2300.0,
        river: 25e6,
        lag: 0.35,
        cracks: (7500.0, 0.6, 0.2),
    },
    // Stepped canyons, as on the Colorado.
    Style {
        beds: &[
            bed(LIMESTONE, 80.0),
            bed(SHALE, 45.0),
            bed(CLIFF, 95.0),
            bed(SHALE, 80.0),
            bed(LIMESTONE, 130.0),
            bed(SHALE, 100.0),
            bed(CLIFF, 60.0),
        ],
        floor: SCHIST,
        above: 290.0,
        age: 650.0,
        river: 60e6,
        lag: 0.55,
        cracks: (5000.0, 0.5, 0.0),
    },
    // Sandstone towers along sandy corridors, as in Wadi Rum.
    Style {
        beds: &[bed(CLIFF, 280.0), bed(SHALE, 30.0), bed(SANDSTONE, 60.0)],
        floor: GRANITE,
        above: 300.0,
        age: 750.0,
        river: 25e6,
        lag: 0.4,
        cracks: (3400.0, 0.8, 0.75),
    },
    // Huge tables above the rainforest, as Auyan Tepui. Almost all is gone.
    Style {
        beds: &[bed(QUARTZITE, 650.0), bed(SHALE, 200.0)],
        floor: GRANITE,
        above: 850.0,
        age: 1300.0,
        river: 25e6,
        lag: 1.0,
        cracks: (13000.0, 0.7, 0.3),
    },
    // A plateau cut into a crowd of pillars, as Zhangjiajie.
    Style {
        beds: &[bed(CLIFF, 270.0), bed(SHALE, 90.0)],
        floor: SCHIST,
        above: 360.0,
        age: 620.0,
        river: 6e6,
        lag: 1.0,
        cracks: (3300.0, 0.7, 0.6),
    },
];

/// Height of the beds of a style over the plain.
pub fn above(style: u8) -> f64 {
    STYLES[style as usize].above
}

/// Rock at some depth under the top of the beds.
pub fn rock(style: u8, depth: f64) -> u8 {
    let style = &STYLES[style as usize];
    if depth < 0.0 {
        return SHALE;
    }
    let mut low = 0.0;
    for bed in style.beds {
        low += bed.thick;
        if depth < low {
            return bed.rock;
        }
    }
    style.floor
}

/// Beds that stand as one cliff: depth of their top and of their base.
fn cliffs(style: &Style) -> Vec<(f64, f64)> {
    let mut all: Vec<(f64, f64)> = Vec::new();
    let mut low = 0.0;
    for bed in style.beds {
        let top = low;
        low += bed.thick;
        if bed.rock == SHALE {
            continue;
        }
        match all.last_mut() {
            Some(last) if last.1 == top => last.1 = low,
            _ => all.push((top, low)),
        }
    }
    all
}

pub struct Table {
    /// Centre, in metres from the south-west corner.
    pub at: [f64; 2],
    pub radius: f64,
    pub style: u8,
}

impl Table {
    /// Area drained by the rivers and washes that open the beds, in m2.
    pub fn river(&self) -> f32 {
        STYLES[self.style as usize].river
    }
}

pub struct Tables {
    pub list: Vec<Table>,
    /// Province of each cell, from 1. 0 elsewhere.
    pub which: Vec<u8>,
    /// 1 inside a province, falling to 0 at its border.
    pub part: Vec<f64>,
    /// Smooth uplift that carries the provinces.
    pub swell: Vec<f64>,
    /// Top of the beds before the run.
    pub top: Vec<f64>,
}

impl Tables {
    pub fn style(&self, c: usize) -> Option<u8> {
        let k = (self.which[c] as usize).checked_sub(1)?;
        Some(self.list[k].style)
    }

    /// Choose the provinces, and flatten the ground over them.
    pub fn new(seed: u64, grid: &Grid, continent: &mut Continent, lat: &[f64]) -> Self {
        let n = grid.cells();
        let height = &continent.height;
        let wide = blur(height, grid.cols, 26000.0 / grid.h);
        let broad =
            |f: &(dyn Fn(usize) -> f64 + Sync)| blur(&each(n, f), grid.cols, 30000.0 / grid.h);
        let rough = broad(&|c| (height[c] - wide[c]).powi(2));
        let inland = broad(&|c| ramp(height[c] / 50.0));
        // What the ranges will add during the run.
        let mut push = vec![0.0; n];
        for epoch in (5..=50).step_by(5) {
            add(&mut push, &continent.forcing(grid, epoch));
        }
        let push = broad(&|c| 5.0 * push[c]);
        let luck = grid.noise(seed, 200, 60000.0);
        // High and even ground, away from the ranges and the sea, under dry skies.
        let score = each(n, |c| {
            let high = ramp((wide[c] - 60.0) / 400.0) * (1.0 - ramp((wide[c] - 1100.0) / 600.0));
            let calm = 1.0 / (1.0 + (rough[c].sqrt() / 260.0).powi(2) + (push[c] / 350.0).powi(2));
            let dry = zones::bump(lat[c], 22.0, 10.0) + 0.4 * zones::bump(lat[c], 47.0, 7.0);
            ramp((inland[c] - 0.75) / 0.2) * high * calm * dry * (1.0 + 0.4 * luck[c])
        });
        let mut random = Random::new(&[seed, 201]);
        let first = random.choice(&[1.0; COMMON]);
        let mut list: Vec<Table> = Vec::new();
        while list.len() < MOST {
            let radius = random.uniform(42000.0, 78000.0);
            let free = |c: &usize| {
                let (x, y) = grid.place(*c);
                list.iter()
                    .all(|t| (t.at[0] - x).hypot(t.at[1] - y) > 0.9 * (t.radius + radius) + 12000.0)
            };
            let best = grid
                .core()
                .filter(free)
                .max_by(|&a, &b| score[a].total_cmp(&score[b]));
            let Some(c) = best.filter(|&c| score[c] > 0.08) else {
                break;
            };
            let (x, y) = grid.place(c);
            list.push(Table {
                at: [x, y],
                radius,
                style: ((first + list.len()) % COMMON) as u8,
            });
        }
        let edges = [(202, 31000.0), (203, 9000.0)].map(|(key, w)| grid.noise(seed, key, w));
        let near = each(n, |c| {
            let (x, y) = grid.place(c);
            let inside = |t: &Table| 1.0 - (t.at[0] - x).hypot(t.at[1] - y) / t.radius;
            // A gap of low ground parts two provinces that meet.
            let (mut k, mut best, mut second) = (0, f64::NEG_INFINITY, f64::NEG_INFINITY);
            for (other, table) in list.iter().enumerate() {
                let v = inside(table);
                if v > best {
                    (k, best, second) = (other, v, best);
                } else {
                    second = second.max(v);
                }
            }
            let edge = best + 0.42 * edges[0][c] + 0.16 * edges[1][c];
            let edge = edge.min(0.6 * (best - second) - 0.02);
            let land = ramp((continent.height[c] - 20.0) / 120.0);
            let part = ramp(edge / 0.16) * land;
            (if part > 0.0 { k as u8 + 1 } else { 0 }, part)
        });
        let part: Vec<f64> = near.iter().map(|v| v.1).collect();
        // Each province is one rigid block, nearly level.
        let mean: Vec<f64> = (1..=list.len() as u8)
            .map(|k| {
                let (mut sum, mut all) = (0.0, 1e-9);
                for c in (0..n).filter(|&c| near[c].0 == k) {
                    sum += part[c] * continent.height[c];
                    all += part[c];
                }
                (sum / all).clamp(LOW, HIGH)
            })
            .collect();
        let level = each(n, |c| match near[c].0 {
            0 => wide[c],
            k => mean[k as usize - 1] + 0.2 * (wide[c] - mean[k as usize - 1]),
        });
        update(&mut continent.height, |c, v| {
            *v += part[c] * (level[c] + 0.12 * (*v - wide[c]) - *v)
        });
        update(&mut continent.old_folds, |c, v| *v *= 1.0 - part[c]);
        let top = each(n, |c| match near[c].0 {
            0 => level[c],
            k => level[c] + STYLES[list[k as usize - 1].style as usize].above,
        });
        Tables {
            list,
            which: near.iter().map(|v| v.0).collect(),
            swell: blur(&part, grid.cols, 12000.0 / grid.h),
            part,
            top,
        }
    }
}

/// The ground over one province, on a fine grid.
pub struct Site<'a> {
    pub seed: u64,
    pub grid: &'a Grid,
    /// Top of the beds now.
    pub top: &'a (dyn Fn(usize) -> f64 + Sync),
    /// Share of the cell in the province, 0 where nothing may move.
    pub part: &'a (dyn Fn(usize) -> f64 + Sync),
    /// Height of the ground, and the area it drains in m2.
    pub z: &'a [f64],
    pub area: &'a [f32],
}

impl Site<'_> {
    /// New height of the ground where cliffs have moved back, NaN elsewhere.
    pub fn carve(&self, table: &Table) -> Vec<(u32, f64)> {
        let style = &STYLES[table.style as usize];
        let grid = self.grid;
        // A window around the province, one cell wider than what can move.
        let reach = 1.75 * table.radius;
        let side = |v: f64, n: usize| ((v / grid.h + grid.pad as f64).max(1.0) as usize).min(n - 1);
        let (west, east) = (
            side(table.at[0] - reach, grid.cols),
            side(table.at[0] + reach, grid.cols),
        );
        let (south, north) = (
            side(table.at[1] - reach, grid.rows),
            side(table.at[1] + reach, grid.rows),
        );
        let (cols, rows) = (east - west, north - south);
        let whole = |c: usize| (south + c / cols) * grid.cols + west + c % cols;
        let n = rows * cols;
        let part = each(n, |c| (self.part)(whole(c)));
        let top = each(n, |c| (self.top)(whole(c)));
        let z = each(n, |c| self.z[whole(c)]);

        let g = |key, spacing| Noise::new(self.seed, key, spacing);
        let knots = [g(210, 2900.0), g(211, 1100.0)];
        let ages = [g(212, 42000.0), g(213, 15000.0)];
        let bends = [(214, 16000.0), (215, 11000.0), (219, 5000.0), (220, 4000.0)]
            .map(|(key, w)| g(key, w));
        let gaps = [g(216, 5200.0), g(217, 4300.0)];
        let mut random = Random::new(&[self.seed, 218, table.style as u64, table.at[0] as u64]);
        let turn = random.unit() * PI;
        let cross = random.uniform(0.9, 1.45);
        let common = (table.style as usize) < COMMON;
        let (space, weak, split) = style.cracks;
        let broad = (0.2 * space).min(340.0);
        // Metres of ordinary rock that each metre here is worth, and whether a
        // crack is open there.
        let cells = each(n, |c| {
            let (x, y) = grid.place(whole(c));
            let mut effort = (2.4 * knots[0].at(x, y) + 1.2 * knots[1].at(x, y)).exp();
            let mut cracked = false;
            for k in 0..2 {
                // Two families of cracks, each with its own spacing.
                let angle = turn + cross * k as f64;
                let across = x * angle.cos()
                    + y * angle.sin()
                    + 2600.0 * bends[k].at(x, y)
                    + 900.0 * bends[k + 2].at(x, y);
                let space = space * (1.0 + 0.4 * k as f64);
                let far = ((across / space).fract().abs() - 0.5).abs() * space;
                let gap = 0.5 + 1.1 * gaps[k].at(x, y);
                effort *= 1.0 - weak * ramp(weak + gap) * (-(far / broad).powi(2)).exp();
                cracked |= gap < split && far < 0.75 * grid.h;
            }
            // Streams lead the cliffs up their valley.
            let stream = (self.area[whole(c)] as f64 / 3e6).sqrt().min(5.0);
            (effort / (1.0 + stream), cracked)
        });
        let effort: Vec<f64> = cells.iter().map(|v| v.0).collect();
        let age = each(n, |c| {
            let (x, y) = grid.place(whole(c));
            // Wonders end in a few small outliers, not at a line.
            let older = if common {
                1.0
            } else {
                1.0 + 3.0 * (1.0 - part[c])
            };
            older * style.age * (1.1 * ages[0].at(x, y) + 0.9 * ages[1].at(x, y)).exp()
        });

        let cliffs = cliffs(style);
        // Cliffs gone from each cell, and height of the plain in front of the rest.
        let mut left = vec![0usize; n];
        let mut plain = z.clone();
        let mut share = 1.0;
        for (k, &(_, base)) in cliffs.iter().enumerate() {
            let old = base <= style.above;
            // Rivers and the edge of the province open the beds above the plain. So
            // do cracks, but what falls into them must find a way out.
            let out = |c: usize| {
                !old || part[c] < 0.12
                    || self.area[whole(c)] > style.river
                    || z[c] < top[c] - style.above - 150.0
            };
            let open = |c: usize| cells[c].1 || out(c);
            let mut gone = self.retreat(cols, &effort, &z, &open, &|c| top[c] - base, &|c| {
                share * age[c]
            });
            let bare: Vec<bool> = gone.iter().map(|v| v.is_finite()).collect();
            let window = Grid {
                rows,
                cols,
                h: grid.h,
                pad: 0,
            };
            let outlets = (0..n).filter(|&c| bare[c] && out(c)).collect();
            for (v, reached) in gone.iter_mut().zip(spread(&window, &bare, &[outlets])) {
                if reached == 0 {
                    *v = f32::INFINITY;
                }
            }
            for c in 0..n {
                if gone[c].is_finite() && left[c] == k {
                    left[c] = k + 1;
                    if !old {
                        plain[c] = z[c].min(gone[c] as f64);
                    }
                }
            }
            share *= style.lag;
        }
        (0..n)
            .filter(|&c| part[c] > 0.0)
            .map(|c| {
                let bench = cliffs.get(left[c]).map_or(plain[c], |&(depth, _)| {
                    // Old slopes still show, or no stream could cross.
                    let flat = top[c] - depth;
                    flat + (0.12 * (z[c] - flat)).clamp(-9.0, 9.0)
                });
                let next = bench.max(plain[c]);
                // A river keeps the notch that it has cut.
                let next = if self.area[whole(c)] > style.river {
                    next.min(z[c])
                } else {
                    next
                };
                (whole(c) as u32, z[c] + ramp(8.0 * part[c]) * (next - z[c]))
            })
            .collect()
    }

    /// Cliffs move back where the soft rock under them lies bare. Returns the
    /// height of the plain they leave, infinite where they still stand.
    fn retreat(
        &self,
        cols: usize,
        effort: &[f64],
        z: &[f64],
        open: &dyn Fn(usize) -> bool,
        base: &dyn Fn(usize) -> f64,
        age: &dyn Fn(usize) -> f64,
    ) -> Vec<f32> {
        let n = z.len();
        let mut plain = vec![f32::INFINITY; n];
        let mut time = vec![f32::INFINITY; n];
        let mut heap = BinaryHeap::new();
        for c in (0..n).filter(|&c| z[c] < base(c) - 2.0 && open(c)) {
            time[c] = 0.0;
            plain[c] = z[c] as f32;
            heap.push(Reverse((0u32, c as u32)));
        }
        while let Some(Reverse((bits, c))) = heap.pop() {
            let (now, c) = (f32::from_bits(bits), c as usize);
            if now > time[c] {
                continue;
            }
            for (k, (y, x)) in AROUND.into_iter().enumerate() {
                let (i, j) = (
                    (c / cols).wrapping_add_signed(y),
                    (c % cols).wrapping_add_signed(x),
                );
                if i >= n / cols || j >= cols {
                    continue;
                }
                let to = i * cols + j;
                let step = self.grid.reach(k);
                let then = now + (step * 0.5 * (effort[c] + effort[to])) as f32;
                let foot = plain[c] as f64 + APRON * step;
                if then < time[to] && (then as f64) < age(to) && foot < base(to) {
                    time[to] = then;
                    plain[to] = foot as f32;
                    heap.push(Reverse((then.to_bits(), to as u32)));
                }
            }
        }
        plain
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A river crosses a level province from west to east.
    fn carved(style: u8) -> (Grid, Vec<f64>) {
        let grid = Grid {
            rows: 160,
            cols: 160,
            h: 250.0,
            pad: 0,
        };
        let river = |c: usize| c / 160 == 80;
        let z = each(grid.cells(), |c| if river(c) { 490.0 } else { 500.0 });
        let area = each(grid.cells(), |c| if river(c) { 1e9 } else { 0.0 });
        let above = STYLES[style as usize].above;
        let site = Site {
            seed: 3,
            grid: &grid,
            top: &|_| 500.0 + above,
            part: &|_| 1.0,
            z: &z,
            area: &area,
        };
        let table = Table {
            at: [20000.0, 20000.0],
            radius: 12000.0,
            style,
        };
        let mut after = z.clone();
        for (c, v) in site.carve(&table) {
            after[c as usize] = v;
        }
        (grid, after)
    }

    #[test]
    fn cliffs_leave_the_river_free_and_flat_tops_behind() {
        for style in 0..STYLES.len() as u8 {
            let (grid, z) = carved(style);
            let above = STYLES[style as usize].above;
            // The river keeps its bed, and nothing rises over the old top.
            assert!((25..135).all(|j| z[80 * 160 + j] <= 490.0));
            assert!(z.iter().all(|&v| v < 500.0 + above + 10.0));
            let inside: Vec<usize> = (0..grid.cells())
                .filter(|c| (25..135).contains(&(c / 160)) && (25..135).contains(&(c % 160)))
                .collect();
            let share = |low: f64, high: f64| {
                let some = inside.iter().filter(|&&c| (low..high).contains(&z[c]));
                some.count() as f64 / inside.len() as f64
            };
            let (tops, plain) = (share(500.0 + above - 15.0, 1e9), share(0.0, 520.0));
            assert!(tops > 0.05 && plain > 0.05, "{style}: {tops} {plain}");
        }
    }

    #[test]
    fn no_valley_is_closed() {
        for style in 0..STYLES.len() as u8 {
            let (grid, z) = carved(style);
            // Water leaves by the sides of the map.
            let low: Vec<bool> = z.iter().map(|&v| v < 520.0).collect();
            let edge = |c: &usize| grid.is_edge(c / grid.cols, c % grid.cols);
            let sides = (0..z.len()).filter(edge).collect();
            let river = (0..grid.cols).map(|j| 80 * grid.cols + j).collect();
            let joined = spread(&grid, &low, &[sides, river]);
            assert!((0..z.len()).all(|c| !low[c] || joined[c] > 0), "{style}");
        }
    }

    #[test]
    fn beds_follow_each_other_down_to_the_basement() {
        assert_eq!(rock(0, -5.0), SHALE);
        assert_eq!(rock(0, 10.0), CONGLOMERATE);
        assert_eq!(rock(0, 100.0), CLIFF);
        assert_eq!(rock(2, 2000.0), GRANITE);
        // The cap and the sandstone under it stand as one cliff.
        assert_eq!(cliffs(&STYLES[0])[0], (0.0, 160.0));
        for style in &STYLES {
            // Soft rock lies bare at the foot of the lowest old cliff.
            assert!(cliffs(style).iter().any(|c| c.1 <= style.above));
        }
    }
}
