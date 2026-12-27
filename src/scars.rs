//! Two wonders too sharp for the grid of the simulation: a valley that a glacier cut
//! between walls of granite, and the crater of a young meteor. Like the towers, they
//! come after the erosion of the fine relief, which would wear their walls. Metres.

use crate::fourier::blur;
use crate::grid::{Grid, each, ramp};
use crate::noise::Noise;
use crate::random::Random;
use crate::rivers::Flow;
use crate::rock::{GNEISS, GRANITE};
use crate::towers::highest;
use crate::wonders::{GRANITE_VALLEY, METEOR, Verdict};
use crate::world::YEAR;
use std::f64::consts::PI;

/// Length of the valley, half the width of its floor, and slope of the floor.
const LONG: f64 = 17000.0;
const HALF: f64 = 620.0;
const FALL: f64 = 0.0035;
/// Height of the walls, and their slope.
const HIGH: f64 = 880.0;
const STEEP: f64 = 2.7;
/// Way over which the high ground beside the valley goes back to its own height.
const SHOULDER: f64 = 3600.0;

/// Radius of the meteor crater at its rim, its depth under the rim, and the height of
/// the rim over the plain.
const RIM: f64 = 1450.0;
const DEPTH: f64 = 310.0;
const LIP: f64 = 65.0;

/// What decides the places.
pub struct Ground<'a> {
    pub seed: u64,
    pub grid: &'a Grid,
    pub z: &'a [f64],
    pub flow: &'a Flow,
    pub lat: &'a [f64],
    /// Mean temperature at the ground.
    pub temp: &'a [f64],
    pub rock: &'a [u8],
    pub desert: &'a [bool],
    /// Lakes, dunes, tablelands, ice and other wonders.
    pub taken: &'a [bool],
}

/// A round hill of bare granite beside the valley.
struct Dome {
    at: [f64; 2],
    radius: f64,
    high: f64,
}

/// The valley, after Yosemite in California.
pub struct Valley {
    /// Its axis, from the low end up. Empty in a world without such a place.
    path: Vec<[f64; 2]>,
    /// Height of the simulation at the low end.
    foot: f64,
    domes: Vec<Dome>,
    /// Height of the country beside the valley, where its walls end.
    crest: Vec<f64>,
    bend: [Noise; 2],
    pub verdict: Verdict,
    /// In square kilometres.
    pub area: f64,
}

/// The young crater, after Meteor Crater in Arizona, and twice as wide.
pub struct Meteor {
    pub at: Option<[f64; 2]>,
    bend: [Noise; 2],
    pub verdict: Verdict,
    /// In square kilometres.
    pub area: f64,
}

#[derive(Default)]
struct Near {
    /// Way to the axis, and place along it from 0 to 1.
    far: f64,
    along: f64,
}

fn nearest(path: &[[f64; 2]], x: f64, y: f64) -> Near {
    let count = (path.len() - 1) as f64;
    let mut best = Near {
        far: f64::INFINITY,
        along: 0.0,
    };
    for (k, ends) in path.windows(2).enumerate() {
        let [[ax, ay], [bx, by]] = [ends[0], ends[1]];
        let (dx, dy) = (bx - ax, by - ay);
        let long = (dx * dx + dy * dy).max(1e-9);
        let t = (((x - ax) * dx + (y - ay) * dy) / long).clamp(0.0, 1.0);
        let far = (ax + t * dx - x).hypot(ay + t * dy - y);
        if far < best.far {
            best = Near {
                far,
                along: (k as f64 + t) / count,
            };
        }
    }
    best
}

impl Valley {
    pub fn new(ground: &Ground) -> Self {
        /// Least score of a place.
        const LEAST: f64 = 0.3;
        let Ground {
            seed,
            grid,
            z,
            flow,
            lat,
            temp,
            rock,
            taken,
            ..
        } = *ground;
        let n = grid.cells();
        let sea = &flow.routes.sea;
        let is = |v: bool| if v { 1.0 } else { 0.0 };
        let granite = blur(
            &each(n, |c| is(!sea[c] && [GRANITE, GNEISS].contains(&rock[c]))),
            grid.cols,
            7000.0 / grid.h,
        );
        let top = highest(z, grid.cols, (3000.0 / grid.h).ceil() as usize);
        // The largest stream that comes into each cell.
        let mut above = vec![usize::MAX; n];
        for c in 0..n {
            if let Some(to) = flow.next(c).filter(|_| !sea[c]) {
                let best = above[to];
                if best == usize::MAX || flow.area[best] < flow.area[c] {
                    above[to] = c;
                }
            }
        }
        let steps = (LONG / grid.h / 1.15).round().max(2.0) as usize;
        let way = |c: usize| -> Option<Vec<usize>> {
            let mut path = vec![c];
            while path.len() <= steps {
                match above[*path.last()?] {
                    usize::MAX => return None,
                    k => path.push(k),
                }
            }
            Some(path)
        };
        let luck = Noise::new(seed, 360, 70000.0);
        let judge = |c: usize| {
            let path = way(c)?;
            let count = path.len() as f64;
            let mean = |f: &dyn Fn(usize, usize) -> f64| {
                path.iter().enumerate().map(|(k, &c)| f(k, c)).sum::<f64>() / count
            };
            // The walls as they stand, over the floor of the valley to come.
            let walls = mean(&|k, c| top[c] - z[path[0]] - FALL * k as f64 * grid.h);
            let bad = mean(&|_, c| is(taken[c] || flow.routes.lake[c]));
            let head = *path.last()?;
            let ((a, b), (x, y)) = (grid.place(head), grid.place(c));
            let straight = (a - x).hypot(b - y) / (count * grid.h);
            let temp = mean(&|_, c| temp[c]);
            let fits = vec![
                ("granite", ramp(mean(&|_, c| granite[c]) / 0.4)),
                ("high walls", ramp((walls - 450.0) / 800.0)),
                (
                    "cool air",
                    ramp((temp + 1.0) / 4.0)
                        * ramp((18.0 - temp) / 4.0)
                        * ramp((lat[c] - 27.0) / 6.0),
                ),
                ("river", ramp((flow.q[head] / YEAR - 0.3) / 0.7)),
                ("height", ramp((z[c] - 30.0) / 80.0)),
                ("straight valley", ramp((straight - 0.45) / 0.3)),
                ("room", ramp(1.0 - 4.0 * bad)),
            ];
            Some((fits, path))
        };
        let score = |fits: &[(&str, f64)]| fits.iter().map(|v| v.1).product::<f64>();
        let best = grid
            .core()
            .filter(|&c| !sea[c] && !taken[c] && top[c] - z[c] > 300.0 && lat[c] > 27.0)
            .filter(|&c| (1.0..160.0).contains(&(flow.q[c] / YEAR)))
            .filter_map(judge)
            .map(|v| {
                let (x, y) = grid.place(v.1[0]);
                (score(&v.0) * (1.0 + 0.3 * luck.at(x, y)), v)
            })
            .max_by(|a, b| a.0.total_cmp(&b.0));
        let (fits, cells) = best.map(|v| v.1).unwrap_or_default();
        let fit = !cells.is_empty() && score(&fits) > LEAST;
        let mut path: Vec<[f64; 2]> = cells
            .iter()
            .filter(|_| fit)
            .map(|&c| grid.place(c).into())
            .collect();
        // Ice straightens a valley.
        for _ in 0..(5000.0 / grid.h) as usize {
            let before = path.clone();
            for k in 1..path.len().saturating_sub(1) {
                path[k] = [0, 1]
                    .map(|a| 0.5 * before[k][a] + 0.25 * (before[k - 1][a] + before[k + 1][a]));
            }
        }
        let mut random = Random::new(&[seed, 361]);
        let domes = [0.3, 0.5, 0.68, 0.86].into_iter().enumerate();
        let domes = domes
            .filter(|_| fit)
            .map(|(k, t)| {
                let at = (t * (path.len() - 1) as f64) as usize;
                let ([x, y], [a, b]) = (path[at], path[(at + 1).min(path.len() - 1)]);
                let long = (a - x).hypot(b - y).max(1.0);
                let side = if k % 2 == 0 { 1.0 } else { -1.0 };
                let radius = random.uniform(620.0, 980.0);
                // Half of the dome is gone with the wall.
                let away = side * (HALF + HIGH / STEEP + random.uniform(0.35, 0.7) * radius);
                Dome {
                    at: [x - away * (b - y) / long, y + away * (a - x) / long],
                    radius,
                    high: random.uniform(130.0, 230.0),
                }
            })
            .collect();
        let middle = path.get(path.len() / 2).copied();
        Valley {
            foot: cells.first().map_or(0.0, |&c| z[c]),
            domes,
            crest: if fit {
                let top = highest(z, grid.cols, (1500.0 / grid.h).ceil() as usize);
                blur(&top, grid.cols, 1800.0 / grid.h)
            } else {
                Vec::new()
            },
            bend: [(362, 2400.0), (363, 900.0)].map(|(key, w)| Noise::new(seed, key, w)),
            area: LONG * 2.0 * (HALF + SHOULDER / 2.0) / 1e6,
            path,
            verdict: Verdict {
                kind: GRANITE_VALLEY,
                at: middle,
                fits,
            },
        }
    }

    /// Whether a place in metres is part of the wonder.
    pub fn holds(&self, x: f64, y: f64) -> bool {
        self.verdict.at.is_some_and(|[a, b]| {
            (a - x).hypot(b - y) < LONG && nearest(&self.path, x, y).far < SHOULDER
        })
    }

    /// New height of the fine ground. `place` tells where a cell lies in the
    /// simulation, `area` what drains to it, and `river` the beds of its rivers.
    pub(crate) fn carve(
        &self,
        from: &Grid,
        grid: &Grid,
        place: impl Fn(usize) -> [f64; 2],
        z: &[f64],
        area: &[f32],
        river: impl Fn(usize) -> bool,
    ) -> Vec<(u32, f64)> {
        let Some(at) = self.verdict.at else {
            return Vec::new();
        };
        let cells: Vec<(usize, Near, [f64; 2])> = cells(grid, at, 0.5 * LONG + 2.0 * SHOULDER)
            .filter_map(|c| {
                let [x, y] = place(c);
                let near = nearest(&self.path, x, y);
                (near.far < HALF + SHOULDER + 500.0 && z[c] > 0.0).then_some((c, near, [x, y]))
            })
            .collect();
        // The floor starts from the river as it is here.
        let foot = cells
            .iter()
            .filter(|v| v.1.along < 0.04 && v.1.far < 900.0)
            .map(|v| z[v.0])
            .fold(self.foot, f64::min);
        cells
            .into_iter()
            .map(|(c, near, [x, y])| {
                let [wide, small] = [0, 1].map(|k| self.bend[k].at(x, y));
                let (far, along) = (near.far, near.along);
                // The valley opens at its low end.
                let open = ramp(along / 0.2);
                let half = (HALF * (1.0 + 0.3 * wide) + 90.0 * small).max(1.4 * grid.h);
                let floor = foot + 2.0 + FALL * along * LONG;
                if far < half {
                    let ground = floor + 9.0 * (far / half).powi(3);
                    let deep = ramp(along / 0.1);
                    return (c as u32, z[c] + deep * (ground - z[c]).min(0.0));
                }
                // Side valleys hang high over the floor. Their rivers fall into it.
                let drains = area[c] as f64 / 1e6;
                let hang = 230.0 * ramp((drains.max(0.1) / 1.5).ln() / 3.5);
                let away = far - half;
                let high = HIGH * (1.0 + 0.22 * wide + 0.1 * small) - hang;
                let at = [x, y].map(|v| v / from.h + from.pad as f64);
                let [crest] = from.between(|k| [self.crest[k]], (at[0], at[1]));
                // No higher than the country around it.
                let wish = (floor + high).min(crest + 40.0 * small - 0.6 * hang) + 0.04 * away;
                let hold = open * (1.0 - ramp((away - 1000.0) / (SHOULDER - 1300.0)));
                let free = !river(c) && drains < 45.0;
                let mut top = if z[c] < wish && free {
                    z[c] + hold * (wish - z[c])
                } else {
                    z[c]
                };
                if drains < 1.5 {
                    for dome in &self.domes {
                        let far = (dome.at[0] - x).hypot(dome.at[1] - y) / dome.radius;
                        top += dome.high * (1.0 - far * far).max(0.0).sqrt();
                    }
                }
                // Above the walls the slopes are gentler.
                let wall = floor + 9.0 + (STEEP * away).min(high + 0.9 * (away - high / STEEP));
                let new = top.min(wall.max(floor + STEEP.min(1.0) * away));
                (c as u32, z[c] + ramp(along / 0.1) * (new - z[c]))
            })
            .collect()
    }
}

/// Cells of a square around a place.
fn cells(grid: &Grid, [x, y]: [f64; 2], reach: f64) -> impl Iterator<Item = usize> {
    let grid = *grid;
    let index =
        move |v: f64, n: usize| ((v / grid.h + grid.pad as f64).max(0.0) as usize).min(n - 1);
    (index(y - reach, grid.rows)..=index(y + reach, grid.rows)).flat_map(move |i| {
        (index(x - reach, grid.cols)..=index(x + reach, grid.cols)).map(move |j| i * grid.cols + j)
    })
}

impl Meteor {
    pub fn new(ground: &Ground) -> Self {
        /// Least score of a place.
        const LEAST: f64 = 0.4;
        let Ground {
            seed,
            grid,
            z,
            flow,
            desert,
            taken,
            ..
        } = *ground;
        let n = grid.cells();
        let sea = &flow.routes.sea;
        let is = |v: bool| if v { 1.0 } else { 0.0 };
        let share = |f: &(dyn Fn(usize) -> f64 + Sync), wide: f64| {
            blur(&each(n, f), grid.cols, wide / grid.h)
        };
        let dry = share(&|c| is(desert[c]), 4000.0);
        let busy = share(&|c| is(taken[c] || sea[c]), 3000.0);
        let base = share(&|c| z[c], 2500.0);
        let rough = share(&|c| (z[c] - base[c]).powi(2), 2500.0);
        let river = highest(
            &each(n, |c| flow.q[c] / YEAR),
            grid.cols,
            (3000.0 / grid.h).ceil() as usize,
        );
        let fits = |c: usize| {
            [
                ("desert", ramp((dry[c] - 0.5) / 0.4)),
                (
                    "flat ground",
                    1.0 / (1.0 + rough[c].max(0.0) / (22.0f64 * 22.0)),
                ),
                ("no river", ramp((3.0 - river[c]) / 2.5)),
                ("room", ramp(1.0 - 5.0 * busy[c])),
            ]
        };
        // It fell anywhere: among the places that suit, only luck decides.
        let luck = Noise::new(seed, 364, 9000.0);
        let best = grid
            .core()
            .filter(|&c| !sea[c])
            .map(|c| {
                let score = fits(c).iter().map(|v| v.1).product::<f64>();
                let (x, y) = grid.place(c);
                (score.min(0.75) * (1.0 + 0.4 * luck.at(x, y)), score, c)
            })
            .max_by(|a, b| a.0.total_cmp(&b.0));
        let at = best
            .filter(|b| b.1 > LEAST)
            .map(|b| <[f64; 2]>::from(grid.place(b.2)));
        Meteor {
            at,
            bend: [(365, 1500.0), (366, 500.0)].map(|(key, w)| Noise::new(seed, key, w)),
            area: PI * RIM * RIM / 1e6,
            verdict: Verdict {
                kind: METEOR,
                at,
                fits: best.map_or(Vec::new(), |b| fits(b.2).to_vec()),
            },
        }
    }

    /// Height over the plain, at a way from the middle in radii of the rim.
    fn shape(far: f64) -> f64 {
        if far < 1.0 {
            // A flat floor of fallen rubble, then steeper and steeper walls.
            let up = ramp((far - 0.22) / 0.78) * 0.45 + 0.55 * far.powi(2);
            LIP - DEPTH * (1.0 - up)
        } else {
            // What it threw out, thinner and thinner.
            LIP * far.powi(-3) * ramp((3.2 - far) / 1.4)
        }
    }

    /// New height of the fine ground.
    pub(crate) fn dig(&self, grid: &Grid, z: &[f64]) -> Vec<(u32, f64)> {
        let Some(at) = self.at else {
            return Vec::new();
        };
        let all: Vec<usize> = cells(grid, at, 3.3 * RIM).collect();
        let far = |x: f64, y: f64| {
            let bend = 1.0 + 0.07 * self.bend[0].at(x, y) + 0.03 * self.bend[1].at(x, y);
            (x - at[0]).hypot(y - at[1]) / RIM * bend
        };
        let around = all.iter().filter(|&&c| {
            let (x, y) = grid.place(c);
            (0.8..1.6).contains(&far(x, y))
        });
        let (sum, count) = around.fold((0.0, 0.0), |s, &c| (s.0 + z[c], s.1 + 1.0));
        let plain = sum / f64::max(count, 1.0);
        /// Places in each cell, as the rim is thinner than a cell.
        const TIMES: usize = 5;
        all.into_iter()
            .filter_map(|c| {
                let (x, y) = grid.place(c);
                if far(x, y) > 3.2 {
                    return None;
                }
                let step = |k: usize| grid.h * ((k as f64 + 0.5) / TIMES as f64 - 0.5);
                let sum: f64 = (0..TIMES * TIMES)
                    .map(|k| {
                        let far = far(x + step(k % TIMES), y + step(k / TIMES));
                        // Nothing is left of the old ground inside.
                        let keep = ramp((far - 0.85) / 0.7);
                        plain + keep * (z[c] - plain) + Self::shape(far)
                    })
                    .sum();
                Some((c as u32, sum / (TIMES * TIMES) as f64))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GRID: Grid = Grid {
        rows: 80,
        cols: 80,
        h: 1000.0,
        pad: 0,
    };

    fn found(z: &[f64], rock: u8, desert: bool) -> (Valley, Meteor) {
        let n = GRID.cells();
        let flow = Flow::balanced(&GRID, z, &vec![0.8; n], |_| 0.0);
        let ground = Ground {
            seed: 4,
            grid: &GRID,
            z,
            flow: &flow,
            lat: &vec![42.0; n],
            temp: &vec![8.0; n],
            rock: &vec![rock; n],
            desert: &vec![desert; n],
            taken: &vec![false; n],
        };
        (Valley::new(&ground), Meteor::new(&ground))
    }

    #[test]
    fn walls_of_granite_stand_over_a_flat_floor() {
        // A plateau of 1200 m, and a narrow river that crosses it.
        let plateau = GRID.each(|i, j| {
            if GRID.is_edge(i, j) {
                return -20.0;
            }
            let side = (j as f64 - 40.0).abs();
            100.0 + 6.0 * i as f64 + (400.0 * side).min(1100.0 + side)
        });
        let (valley, _) = found(&plateau, GRANITE, false);
        assert!(valley.verdict.at.is_some(), "{}", valley.verdict);
        let fine = GRID.finer(4);
        let lens = |c: usize| <[f64; 2]>::from(fine.place(c));
        let start = fine.refine(4, &plateau);
        let new = valley.carve(&GRID, &fine, lens, &start, &vec![1e6; start.len()], |_| {
            false
        });
        let mut z = start.clone();
        new.iter().for_each(|&(c, height)| z[c as usize] = height);
        // Across the upper part of the valley.
        let [x, y] = valley.path[valley.path.len() * 3 / 4];
        let at = |away: f64| {
            let j = ((x + away) / fine.h) as usize;
            z[(y / fine.h) as usize * fine.cols + j]
        };
        assert!(at(250.0) - at(0.0) < 30.0);
        assert!(at(1500.0) - at(0.0) > 600.0, "{}", at(1500.0) - at(0.0));
        // Nothing stands far above the plateau.
        assert!(z.iter().zip(&start).all(|(a, b)| a - b < 1100.0));
        assert!(z.iter().copied().fold(0.0, f64::max) < 2050.0);
        // Other rocks have no such walls.
        let soft = found(&plateau, crate::rock::MARL, false).0;
        assert!(soft.verdict.at.is_none());
    }

    #[test]
    fn a_meteor_leaves_a_bowl_with_a_rim_in_the_desert() {
        let z = GRID.each(|i, j| if GRID.is_edge(i, j) { -20.0 } else { 300.0 });
        assert!(found(&z, GRANITE, false).1.at.is_none());
        let meteor = found(&z, GRANITE, true).1;
        let at = meteor.at.unwrap();
        let fine = GRID.finer(4);
        let new = meteor.dig(&fine, &vec![300.0; fine.cells()]);
        let low = new.iter().map(|v| v.1).fold(f64::INFINITY, f64::min);
        let high = new.iter().map(|v| v.1).fold(0.0, f64::max);
        assert!((45.0..80.0).contains(&low), "{low}");
        assert!((325.0..370.0).contains(&high), "{high}");
        let (x, y) = fine.place(new.iter().min_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0 as usize);
        assert!((x - at[0]).hypot(y - at[1]) < 700.0);
    }
}
